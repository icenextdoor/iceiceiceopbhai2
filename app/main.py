"""Abyssal - underwater waste detection.

Engines (picked automatically, in this order):
  1. YOLOv6 checkpoint   (models/best_ckpt.pt, needs the YOLOv6 0.2.0 repo on YOLOV6_DIR)
  2. Ultralytics checkpoint (same file name, needs `pip install ultralytics`)
  3. Heuristic demo engine (pure OpenCV, no weights). Finds *candidate* objects only,
     never classifies them, and the UI labels it as a demo.

The API returns raw detections with normalised boxes; the browser does the
confidence/class filtering live, so moving the slider needs no new inference.
"""
from __future__ import annotations

import hmac
import logging
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

log = logging.getLogger("abyssal")

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "app" / "templates" / "index.html"
MODEL_DIR = ROOT / "models"
SAMPLES_DIR = ROOT / "samples"
YOLOV6_DIR = Path(os.getenv("YOLOV6_DIR", "/opt/YOLOv6"))
DEVICE = os.getenv("YOLO_DEVICE", "cpu")
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
ALLOW_UPLOAD = os.getenv("ALLOW_MODEL_UPLOAD", "1") != "0"
MIN_CONF = float(os.getenv("MIN_CONF", "0.10"))  # server floor; the UI filters above it
IOU = float(os.getenv("IOU", "0.45"))
MAX_INFER_SIDE = 1280
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_MODEL_BYTES = 700 * 1024 * 1024
DEFAULT_NAMES = ["animal", "plant", "rov", "trash"]

MODEL_PATH = Path(os.getenv("MODEL_PATH", str(MODEL_DIR / "best_ckpt.pt")))
if not MODEL_PATH.is_absolute():
    MODEL_PATH = ROOT / MODEL_PATH
MODEL_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

Raw = list  # list of (class_id, score, (x1, y1, x2, y2)) in pixel coordinates


# --------------------------------------------------------------------------- engines
class HeuristicEngine:
    """Colour-corrected saliency. Honest stand-in so the UI is usable without weights."""

    kind, label, trained = "heuristic", "Demo engine", False
    classes = ["candidate"]

    def predict(self, bgr: np.ndarray, conf: float) -> Raw:
        h, w = bgr.shape[:2]
        k = min(1.0, 640 / max(h, w))
        small = cv2.resize(bgr, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else bgr
        sh, sw = small.shape[:2]

        f = small.astype(np.float32)  # gray-world: undo the blue/green water cast
        f *= f.reshape(-1, 3).mean() / (f.reshape(-1, 3).mean(0) + 1e-6)
        f = np.clip(f, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)

        # How far is each pixel from its large-scale surroundings (water column / seabed)?
        bg = cv2.GaussianBlur(lab, (0, 0), max(sh, sw) / 9)
        sal = cv2.GaussianBlur(np.linalg.norm(lab - bg, axis=2), (0, 0), 2.0)
        sal = np.clip(sal / max(np.percentile(sal, 99), 14.0), 0, 1)  # 14 = absolute floor so noise isn't amplified

        u8 = (sal * 255).astype(np.uint8)
        thr, mask = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, mask = cv2.threshold(u8, max(thr, 70), 255, cv2.THRESH_BINARY)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern), cv2.MORPH_CLOSE, kern, iterations=2)

        out: Raw = []
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, bw, bh = cv2.boundingRect(c)
            frac = bw * bh / float(sw * sh)
            if not 0.003 <= frac <= 0.40:
                continue
            touching = (x <= 1) + (y <= 1) + (x + bw >= sw - 1) + (y + bh >= sh - 1)
            if touching >= 3:  # background gradients, not objects
                continue
            m = np.zeros((sh, sw), np.uint8)
            cv2.drawContours(m, [c], -1, 255, -1)
            score = float(sal[m > 0].mean())
            if score >= conf:
                out.append((0, min(score, 0.99), (x / k, y / k, (x + bw) / k, (y + bh) / k)))
        out.sort(key=lambda d: -d[1])
        return out[:15]


class UltralyticsEngine:
    kind, label, trained = "ultralytics", "YOLO (Ultralytics)", True

    def __init__(self, path: Path):
        from ultralytics import YOLO  # optional dependency

        self.model = YOLO(str(path))
        names = self.model.names
        self.classes = [str(names[i]) for i in sorted(names)]

    def predict(self, bgr: np.ndarray, conf: float) -> Raw:
        r = self.model.predict(bgr, conf=conf, iou=IOU, imgsz=640, device=DEVICE, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy, sc, cl = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
        return [(int(c), float(s), tuple(map(float, b))) for b, s, c in zip(xyxy, sc, cl)]


class YoloV6Engine:
    kind, label, trained = "yolov6", "YOLOv6", True

    def __init__(self, path: Path):
        if not (YOLOV6_DIR / "yolov6").is_dir():
            raise RuntimeError(f"YOLOv6 source not found at {YOLOV6_DIR} (set YOLOV6_DIR)")
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # torch>=2.6 + trusted ckpt
        sys.path.insert(0, str(YOLOV6_DIR))
        import torch
        from yolov6.data.data_augment import letterbox
        from yolov6.layers.common import DetectBackend
        from yolov6.utils.nms import non_max_suppression

        self.torch, self.letterbox, self.nms = torch, letterbox, non_max_suppression
        self.device = torch.device("cuda:0" if DEVICE != "cpu" and torch.cuda.is_available() else "cpu")
        self.model = DetectBackend(str(path), device=self.device)
        self.stride = int(self.model.stride)
        self.classes = list(DEFAULT_NAMES)

    def predict(self, bgr: np.ndarray, conf: float) -> Raw:
        torch = self.torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        img = self.letterbox(rgb, 640, stride=self.stride)[0]
        t = torch.from_numpy(np.ascontiguousarray(img.transpose((2, 0, 1)))).float().div(255).unsqueeze(0)
        t = t.to(self.device)
        with torch.no_grad():
            det = self.nms(self.model(t), conf, IOU, None, False, max_det=100)[0]
        if det is None or not len(det):
            return []
        ih, iw = t.shape[2:]
        r = min(ih / h, iw / w)
        px, py = (iw - w * r) / 2, (ih - h * r) / 2
        out: Raw = []
        for x1, y1, x2, y2, s, c in det.cpu().tolist():
            box = tuple(np.clip([(x1 - px) / r, (y1 - py) / r, (x2 - px) / r, (y2 - py) / r], 0, [w, h, w, h]))
            out.append((int(c), float(s), tuple(map(float, box))))
        return out


# --------------------------------------------------------------------------- state
class State:
    engine: Any = HeuristicEngine()
    note: str = "No trained checkpoint installed. Running the heuristic demo engine."
    error: str | None = None
    lock = threading.Lock()  # one inference / model swap at a time


ST = State()


def build_engine(path: Path):
    """Return (engine, error). Never raises."""
    if not path.is_file() or path.stat().st_size < 1_000_000:
        return None, "No checkpoint found."
    order = [YoloV6Engine, UltralyticsEngine]
    if not (YOLOV6_DIR / "yolov6").is_dir():
        order.reverse()
    errors = []
    for factory in order:
        try:
            return factory(path), None
        except Exception as exc:  # noqa: BLE001 - report every loader's failure
            errors.append(f"{factory.__name__}: {str(exc)[:300]}")
    return None, " | ".join(errors)


def load_engine() -> None:
    engine, err = build_engine(MODEL_PATH)
    with ST.lock:
        if engine:
            ST.engine, ST.error = engine, None
            ST.note = f"Trained checkpoint loaded ({MODEL_PATH.name})."
        else:
            ST.engine = HeuristicEngine()
            ST.error = err if MODEL_PATH.is_file() else None
            ST.note = "No trained checkpoint installed. Running the heuristic demo engine." if not ST.error \
                else "Checkpoint could not be loaded. Running the heuristic demo engine."
    log.info("engine=%s error=%s", ST.engine.kind, ST.error)


# --------------------------------------------------------------------------- app
app = FastAPI(title="Abyssal - Underwater Waste Detection", version="2.0.0")
app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")


@app.on_event("startup")
def _startup() -> None:
    load_engine()


def _status() -> dict[str, Any]:
    e = ST.engine
    return {
        "ok": True, "engine": e.kind, "label": e.label, "trained": e.trained, "classes": e.classes,
        "device": DEVICE, "model": MODEL_PATH.name if e.trained else None, "note": ST.note,
        "load_error": ST.error, "min_conf": MIN_CONF,
        "upload_enabled": ALLOW_UPLOAD, "needs_token": bool(ADMIN_TOKEN),
    }


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(TEMPLATE)


@app.get("/health")
def health():
    return {"ok": True, "service": "abyssal", "engine": ST.engine.kind}


@app.get("/api/status")
def status():
    return _status()


@app.get("/api/samples")
def samples():
    ok = {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".webm", ".mov"}
    files = sorted(p.name for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in ok)
    return {"samples": [{"name": n, "url": f"/samples/{n}"} for n in files]}


def _decode(content: bytes) -> np.ndarray:
    if not content:
        raise HTTPException(400, "The uploaded image is empty.")
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image is too large (15 MB maximum).")
    img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Unsupported or unreadable image. Use JPG, PNG or WEBP.")
    h, w = img.shape[:2]
    if max(h, w) > MAX_INFER_SIDE:
        s = MAX_INFER_SIDE / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def _detect(file: UploadFile, conf: float | None) -> dict[str, Any]:
    img = _decode(file.file.read(MAX_IMAGE_BYTES + 1))
    h, w = img.shape[:2]
    floor = max(0.01, min(conf if conf is not None else MIN_CONF, 0.95))
    t0 = time.perf_counter()
    try:
        with ST.lock:
            engine = ST.engine
            raw = engine.predict(img, floor)
    except Exception as exc:  # noqa: BLE001
        log.exception("inference failed")
        raise HTTPException(500, f"Inference failed: {str(exc)[:300]}") from exc
    ms = round((time.perf_counter() - t0) * 1000)
    dets = []
    for i, (cid, score, (x1, y1, x2, y2)) in enumerate(sorted(raw, key=lambda d: -d[1])):
        x1, x2 = sorted((max(0.0, x1), min(float(w), x2)))
        y1, y2 = sorted((max(0.0, y1), min(float(h), y2)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        label = engine.classes[cid] if 0 <= cid < len(engine.classes) else f"class_{cid}"
        dets.append({
            "id": i, "label": label, "class_id": cid, "score": round(score, 4),
            "box": [round(x1 / w, 5), round(y1 / h, 5), round(x2 / w, 5), round(y2 / h, 5)],
        })
    return {
        "ok": True, "engine": engine.kind, "trained": engine.trained, "width": w, "height": h,
        "elapsed_ms": ms, "classes": engine.classes, "detections": dets,
    }


@app.post("/api/detect")
def detect(file: UploadFile = File(...), conf: float | None = None):
    try:
        return _detect(file, conf)
    finally:
        file.file.close()


@app.post("/api/detect/image", include_in_schema=False)  # backwards-compatible alias
def detect_image(file: UploadFile = File(...), conf: float | None = None):
    return detect(file, conf)


@app.post("/api/model/upload")
def upload_model(file: UploadFile = File(...), x_admin_token: str | None = Header(default=None)):
    if not ALLOW_UPLOAD:
        raise HTTPException(403, "Checkpoint upload is disabled on this server.")
    if ADMIN_TOKEN and not hmac.compare_digest(x_admin_token or "", ADMIN_TOKEN):
        raise HTTPException(401, "Admin token required to load a checkpoint.")
    if not file.filename or not file.filename.lower().endswith((".pt", ".pth")):
        raise HTTPException(400, "Upload a PyTorch checkpoint (.pt).")
    tmp = MODEL_DIR / f"upload-{uuid.uuid4().hex}.part"
    backup = MODEL_PATH.with_suffix(".bak")
    try:
        size = 0
        with tmp.open("wb") as out:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_MODEL_BYTES:
                    raise HTTPException(413, "Model file exceeds the 700 MB limit.")
                out.write(chunk)
        if size < 1_000_000:
            raise HTTPException(400, "The checkpoint looks too small to be valid.")
        engine, err = build_engine(tmp)  # validate before replacing anything
        if engine is None:
            raise HTTPException(400, f"Could not load this checkpoint. {err}")
        if MODEL_PATH.exists():
            os.replace(MODEL_PATH, backup)
        os.replace(tmp, MODEL_PATH)
        with ST.lock:
            ST.engine, ST.error = engine, None
            ST.note = f"Trained checkpoint loaded ({MODEL_PATH.name})."
        return _status()
    finally:
        tmp.unlink(missing_ok=True)
        file.file.close()
