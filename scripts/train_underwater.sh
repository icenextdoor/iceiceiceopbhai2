#!/usr/bin/env bash
set -euo pipefail

# Run this on a CUDA GPU machine (Colab/Kaggle/local GPU), not on Railway.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
YOLOV6_DIR="${YOLOV6_DIR:-$ROOT/../YOLOv6}"
DATASET_DIR="${DATASET_DIR:-$ROOT/../reduced_label_yolov6}"
EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-8}"
DEVICE="${DEVICE:-0}"

if [[ ! -d "$YOLOV6_DIR/tools" ]]; then
  git clone --branch 0.2.0 https://github.com/meituan/YOLOv6.git "$YOLOV6_DIR"
  (cd "$YOLOV6_DIR" && python -m pip install -r requirements.txt && python -m pip install torch==2.5.1 torchvision==0.20.1)
fi
if [[ ! -d "$DATASET_DIR/images/train" ]]; then
  mkdir -p "$(dirname "$DATASET_DIR")"
  curl -L 'https://www.dropbox.com/s/lbji5ho8b1m3op1/reduced_label_yolov6.zip?dl=1' -o "$(dirname "$DATASET_DIR")/reduced_label_yolov6.zip"
  unzip -q "$(dirname "$DATASET_DIR")/reduced_label_yolov6.zip" -d "$(dirname "$DATASET_DIR")"
fi
mkdir -p "$YOLOV6_DIR/weights"
if [[ ! -f "$YOLOV6_DIR/weights/yolov6n.pt" ]]; then
  curl -L 'https://github.com/meituan/YOLOv6/releases/download/0.2.0/yolov6n.pt' -o "$YOLOV6_DIR/weights/yolov6n.pt"
fi
# Write absolute paths so training works regardless of where the project folder lives.
cat > "$YOLOV6_DIR/data/underwater_reduced_label.yaml" <<YAML
train: $DATASET_DIR/images/train
val: $DATASET_DIR/images/valid
is_coco: False
nc: 4
names: [animal, plant, rov, trash]
YAML
# The reduced-label dataset has images/{train,valid} and labels/{train,valid}.
python "$YOLOV6_DIR/tools/train.py" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH" \
  --conf-file configs/yolov6n_finetune.py \
  --data-path data/underwater_reduced_label.yaml \
  --device "$DEVICE" \
  --eval-interval 1 \
  --img-size 640 \
  --name abyssal_underwater_4class

mkdir -p "$ROOT/models"
cp "$YOLOV6_DIR/runs/train/abyssal_underwater_4class/weights/best_ckpt.pt" "$ROOT/models/best_ckpt.pt"
echo "Trained checkpoint copied to $ROOT/models/best_ckpt.pt"
