FROM python:3.10-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLOV6_DIR=/opt/YOLOv6 MODEL_PATH=/app/models/best_ckpt.pt YOLO_DEVICE=cpu
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
# CPU PyTorch first (2.5.1: 2.6+ changes torch.load defaults), so YOLOv6's requirements don't pull a CUDA build.
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
WORKDIR /opt/YOLOv6
RUN git clone https://github.com/meituan/YOLOv6.git . && (git checkout 0.2.0 || git checkout v0.2.0) && \
    grep -viE '^[[:space:]]*pytorch[-_]quantization' requirements.txt > /tmp/yolov6-requirements.txt && \
    python -m pip install --no-cache-dir -r /tmp/yolov6-requirements.txt
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p /app/models /app/samples
EXPOSE 8080
CMD ["python", "entrypoint.py"]
