"""Easiest way to get a real checkpoint: fine-tune YOLOv8 on the 4-class TrashCan data.

    pip install ultralytics
    python scripts/train_ultralytics.py --data ../reduced_label_yolov6 --epochs 60 --device 0

--data must contain images/{train,valid} and labels/{train,valid} (same layout as
scripts/train_underwater.sh downloads). Copies the best weights to models/best_ckpt.pt.
"""
import argparse, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--device", default="0")
ap.add_argument("--base", default="yolov8n.pt")
a = ap.parse_args()

from ultralytics import YOLO  # noqa: E402

root = Path(__file__).resolve().parents[1]
data = Path(a.data).resolve()
cfg = root / "data" / "ultralytics_underwater.yaml"
cfg.write_text(f"path: {data}\ntrain: images/train\nval: images/valid\nnames:\n  0: animal\n  1: plant\n  2: rov\n  3: trash\n")
r = YOLO(a.base).train(data=str(cfg), epochs=a.epochs, batch=a.batch, imgsz=640, device=a.device, name="abyssal", exist_ok=True)
best = Path(r.save_dir) / "weights" / "best.pt"
(root / "models").mkdir(exist_ok=True)
shutil.copy(best, root / "models" / "best_ckpt.pt")
print("Copied", best, "->", root / "models" / "best_ckpt.pt")
