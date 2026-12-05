# Abyssal — Underwater Waste Detection

Minimal, interactive web app for underwater object detection (`animal`, `plant`, `rov`, `trash`, TrashCan reduced-label classes).
Drop an image or video, or use a live camera. Boxes, class filters and the confidence slider update instantly in the browser.

## Quick start (local, ~1 minute)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python entrypoint.py            # http://localhost:8080
```

The app runs immediately with the **demo engine** (see below). For real detections, load a trained checkpoint.

## Engines

The engine is chosen automatically at startup and shown in the badge (top right; click it for details):

| Engine | When | What it does |
|---|---|---|
| **YOLOv6** | `models/best_ckpt.pt` is a YOLOv6 0.2.0 checkpoint and the YOLOv6 repo is at `YOLOV6_DIR` (included in the Docker image) | Real 4-class detection, in-process |
| **Ultralytics** | same file is a YOLOv8/11 checkpoint and `pip install ultralytics` | Real detection, classes read from the checkpoint |
| **Demo** | no loadable checkpoint | Contrast-based *candidate* finder (OpenCV). **Does not classify.** Clearly labelled in the UI. Lets you try the whole interface without weights |

Nothing is faked: the demo engine computes real regions from the image and is never presented as the trained model.

### Getting a trained checkpoint

* **Easiest:** `pip install ultralytics && python scripts/train_ultralytics.py --data <dataset_dir> --device 0` (GPU; Colab/Kaggle work). It writes `models/best_ckpt.pt`.
* **YOLOv6 path:** `DEVICE=0 EPOCHS=100 ./scripts/train_underwater.sh`.
* Then drop the file into `models/`, or click the engine badge → *Load checkpoint*. A new checkpoint is validated before it replaces the old one; if it fails to load, the previous one stays.

Dataset layout: `images/{train,valid}` + `labels/{train,valid}`, YOLO format, class ids 0=animal 1=plant 2=rov 3=trash.

## Using the UI

* **Drop / paste / choose** an image or video. Analysis starts automatically.
* **Confidence slider and class toggles** filter live (the server returns everything above 10%; no re-inference).
* **Hover** a box or list row to highlight it; **click** to pin.
* **Video:** sampled about once per second (max 60 frames) in your browser, so no big uploads. Scrub the timeline; boxes show for the nearest analysed frame.
* **Live camera:** continuous detection; *Snapshot* freezes a frame. (Needs HTTPS or localhost.)
* **Enhance colours:** display/export only; the model always sees the original pixels.
* **Save image** (annotated PNG) and **Export JSON**.
* Put images or short videos in `samples/` and they appear as one-click thumbnails on the start screen. Good for a reliable demo.

## Docker / Railway

```bash
docker build -t abyssal .
docker run --rm -p 8080:8080 -v "$PWD/models:/app/models" -v "$PWD/samples:/app/samples" abyssal
```

Railway: deploy with the Dockerfile, healthcheck `/health`, mount a volume at `/app/models` to keep the checkpoint across deploys.
CPU inference is fine for images and short clips; use a GPU host (`YOLO_DEVICE=0`) for smooth live camera.

## Configuration (env vars)

| Var | Default | Meaning |
|---|---|---|
| `PORT` | `8080` | Server port |
| `MODEL_PATH` | `models/best_ckpt.pt` | Checkpoint location |
| `YOLOV6_DIR` | `/opt/YOLOv6` | YOLOv6 0.2.0 source checkout |
| `YOLO_DEVICE` | `cpu` | `cpu`, `0`, ... |
| `MIN_CONF` | `0.10` | Server-side confidence floor |
| `ADMIN_TOKEN` | *(unset)* | If set, loading a checkpoint requires this token (UI prompts for it) |
| `ALLOW_MODEL_UPLOAD` | `1` | `0` disables checkpoint upload entirely |

**Security:** PyTorch checkpoints are pickles and can execute code when loaded. On any public deployment set `ADMIN_TOKEN` (or `ALLOW_MODEL_UPLOAD=0`) and only load checkpoints you trust.

## API

* `GET /health`, `GET /api/status`, `GET /api/samples`
* `POST /api/detect` — multipart `file` (image). Returns `{engine, trained, width, height, elapsed_ms, classes, detections:[{label, class_id, score, box:[x1,y1,x2,y2] (0–1)}]}`
* `POST /api/model/upload` — multipart `file` (`.pt`), header `x-admin-token` if configured

## Tests

`pip install pytest httpx && pytest`

## Reference

Class reduction and YOLOv6 fine-tuning follow [LearnOpenCV's YOLOv6 custom dataset tutorial](https://learnopencv.com/yolov6-custom-dataset-training/). Predictions depend on checkpoint quality and water conditions.
