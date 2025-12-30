# Edge AI Object Detection

Real-time object detection system optimized for edge deployment on NVIDIA Jetson Nano, using YOLOv8 with TensorRT acceleration.

## Current Status (Updated: 2025-12-30)

| Component | Status | Details |
|-----------|--------|---------|
| Training | **COMPLETED** | yolov8n_coco128.pt trained |
| ONNX Export | **COMPLETED** | yolov8n_coco128.onnx (12.3 MB) |
| INT8 Compression | **COMPLETED** | yolov8n_object_detection_int8.onnx (3.4 MB) |
| FP16 Compression | **COMPLETED** | yolov8n_object_detection_fp16.onnx (6.2 MB) |
| TensorRT Conversion | **PENDING** | To be done on Jetson Nano |
| Jetson Deployment | **READY** | Scripts available |

### Model Files
```
models/
├── weights/
│   ├── yolov8n.pt (6.3 MB)
│   └── yolov8n_coco128.pt (6.3 MB)
├── onnx/
│   └── yolov8n_coco128.onnx (12.3 MB)
└── tensorrt/ (empty - to be built on Jetson)

# Compressed versions in edge-ai-deployment/models/compressed/
├── fp16/yolov8n_object_detection_fp16.onnx (6.2 MB)
└── int8/yolov8n_object_detection_int8.onnx (3.4 MB)
```

## Features

- **YOLOv8n Detection**: Lightweight YOLO model optimized for edge devices
- **TensorRT Acceleration**: FP16 inference for maximum performance
- **Real-time Streaming**: WebSocket-based video streaming with detection overlays
- **REST API**: Single image and batch detection endpoints
- **Performance Dashboard**: React-based UI with live metrics and FPS charts
- **80 COCO Classes**: Detect people, vehicles, animals, and common objects

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Training Server                          │
│                     (RTX 5090 / CUDA)                       │
├─────────────────────────────────────────────────────────────┤
│  Train (PyTorch) → Export (ONNX) → Transfer to Jetson       │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      Jetson Nano                             │
│                   (JetPack 4.6.6)                            │
├─────────────────────────────────────────────────────────────┤
│  Build TensorRT Engine → Run Inference → Serve via API      │
└─────────────────────────────────────────────────────────────┘
```

## Performance Targets

| Metric | Target | Notes |
|--------|--------|-------|
| FPS | 20-25 | With 416x416 input |
| Latency | <50ms | End-to-end |
| Memory | <2GB | On Jetson Nano |
| Precision | FP16 | TensorRT optimized |

## Quick Start

### Prerequisites

- NVIDIA GPU with CUDA support
- Docker with NVIDIA Container Toolkit
- Python 3.10+
- Node.js 18+ (for frontend development)

### Development Setup

1. **Clone the repository**
```bash
git clone https://github.com/palideu/edge-ai-object-detection.git
cd edge-ai-object-detection
```

2. **Install dependencies**
```bash
# Backend
pip install -e ".[dev]"

# Frontend
cd frontend && npm install
```

3. **Download or train a model**
```bash
# Option 1: Download pretrained YOLOv8n
make download-model

# Option 2: Train on COCO
make train CONFIG=training/configs/yolov8n.yaml
```

4. **Export to ONNX**
```bash
make export MODEL=models/yolov8n.pt
```

5. **Run the server**
```bash
make dev
```

6. **Open the dashboard**
```
http://localhost:5173
```

### Docker Development

```bash
# Start all services
docker-compose -f docker/docker-compose.yml up

# Or just the backend
docker-compose -f docker/docker-compose.yml up detection-server
```

## Project Structure

```
edge-ai-object-detection/
├── src/
│   ├── models/yolo/
│   │   ├── detector.py         # YOLOv8 TensorRT wrapper
│   │   └── postprocess.py      # NMS, box decoding
│   ├── inference/
│   │   └── detection_engine.py # Detection pipeline
│   └── api/
│       ├── main.py             # FastAPI app
│       ├── schemas/            # Pydantic models
│       └── routes/
│           ├── detect.py       # /detect endpoints
│           ├── stream.py       # WebSocket streaming
│           └── metrics.py      # Performance metrics
├── training/
│   ├── configs/
│   │   ├── yolov8n.yaml        # Server training config
│   │   └── yolov8n-jetson.yaml # Jetson optimized config
│   └── scripts/
│       ├── train.py            # Training script
│       ├── export_onnx.py      # ONNX export
│       └── convert_tensorrt.py # TensorRT conversion
├── frontend/
│   └── src/
│       ├── pages/
│       │   ├── LiveStream.tsx  # Real-time detection view
│       │   └── Dashboard.tsx   # Performance dashboard
│       └── stores/
│           └── detectionStore.ts
├── docker/
│   ├── Dockerfile.training     # Training image
│   ├── Dockerfile.jetson       # Jetson inference image
│   └── docker-compose.yml
├── models/                     # Model files (.pt, .onnx, .engine)
└── data/                       # Dataset directory
```

## API Reference

### Detection Endpoints

#### POST /detect
Single image detection

```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@image.jpg" \
  -F "conf_threshold=0.25" \
  -F "iou_threshold=0.45"
```

Response:
```json
{
  "detections": [
    {
      "id": "det_001",
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.92,
      "bbox": {"x1": 100, "y1": 50, "x2": 300, "y2": 400}
    }
  ],
  "metrics": {
    "preprocess_ms": 2.1,
    "inference_ms": 25.3,
    "postprocess_ms": 1.5,
    "total_ms": 28.9
  }
}
```

#### POST /detect/batch
Batch detection (max 10 images)

```bash
curl -X POST http://localhost:8000/detect/batch \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg"
```

#### GET /detect/classes
List available classes

### Streaming Endpoints

#### WebSocket /ws/stream
Real-time video stream with detections

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/stream?source=0&conf=0.25');

ws.onmessage = (event) => {
  if (event.data instanceof Blob) {
    // JPEG frame
    displayFrame(event.data);
  } else {
    // JSON detections
    const data = JSON.parse(event.data);
    updateDetections(data.detections);
  }
};
```

#### GET /stream/mjpeg
MJPEG stream for simple display

```html
<img src="http://localhost:8000/stream/mjpeg" />
```

### Metrics Endpoints

#### GET /metrics
Current performance metrics

#### GET /metrics/system
System information (CPU, GPU, memory)

#### POST /metrics/benchmark
Run inference benchmark

## Training

### Using COCO Dataset

1. **Download COCO**
```bash
make download-coco
```

2. **Train YOLOv8n**
```bash
make train CONFIG=training/configs/yolov8n.yaml
```

3. **Monitor with TensorBoard**
```bash
tensorboard --logdir runs/
```

### Custom Dataset

1. Prepare dataset in YOLO format:
```
data/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

2. Create config file:
```yaml
# training/configs/custom.yaml
path: /workspace/data
train: images/train
val: images/val

names:
  0: class1
  1: class2
```

3. Train:
```bash
python training/scripts/train.py \
  --config training/configs/custom.yaml \
  --epochs 100 \
  --imgsz 640
```

## Deployment to Jetson Nano

### Prerequisites
- Jetson Nano with JetPack 4.6.6
- USB webcam at `/dev/video0`
- Docker installed

### Steps

1. **Transfer ONNX model to Jetson**
```bash
rsync -avz models/yolov8n.onnx jetson@192.168.1.x:/home/jetson/models/
```

2. **Build TensorRT engine on Jetson**
```bash
# SSH into Jetson
ssh jetson@192.168.1.x

# Convert ONNX to TensorRT
/usr/src/tensorrt/bin/trtexec \
  --onnx=/home/jetson/models/yolov8n.onnx \
  --saveEngine=/home/jetson/models/yolov8n.engine \
  --fp16 \
  --workspace=1024
```

3. **Deploy with Docker**
```bash
docker-compose -f docker/docker-compose.jetson.yml up -d
```

4. **Access the dashboard**
```
http://jetson-ip:8000
```

### Power Mode

For best performance, set Jetson to MAXN mode:
```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```

## Benchmarking

### Run benchmark
```bash
# Via API
curl -X POST http://localhost:8000/metrics/benchmark \
  -H "Content-Type: application/json" \
  -d '{"iterations": 100, "warmup": 10}'

# Via CLI
python -c "
from src.models.yolo.detector import YOLOv8Detector
detector = YOLOv8Detector('models/yolov8n.engine')
results = detector.benchmark(iterations=100)
print(f'Avg inference: {results[\"avg_inference_ms\"]:.2f}ms')
print(f'FPS: {results[\"fps\"]:.1f}')
"
```

### Expected Results

| Platform | Input Size | Precision | FPS | Latency |
|----------|------------|-----------|-----|---------|
| RTX 5090 | 640x640 | FP16 | 300+ | ~3ms |
| RTX 5090 | 416x416 | FP16 | 500+ | ~2ms |
| Jetson Nano | 416x416 | FP16 | 20-25 | ~45ms |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `models/yolov8n.engine` | Path to model file |
| `VIDEO_SOURCE` | `0` | Video source (camera index or RTSP URL) |
| `CONF_THRESHOLD` | `0.25` | Detection confidence threshold |
| `IOU_THRESHOLD` | `0.45` | NMS IoU threshold |
| `INPUT_SIZE` | `416` | Model input size |

## Troubleshooting

### TensorRT engine build fails
- Ensure sufficient workspace memory: `--workspace=1024` (MB)
- Try without dynamic batch: `--minShapes=images:1x3x416x416`

### Low FPS on Jetson
- Check power mode: `sudo nvpmodel -q`
- Enable max clocks: `sudo jetson_clocks`
- Reduce input size to 320x320

### WebSocket connection drops
- Check network stability
- Increase client-side reconnection timeout

### Out of memory
- Reduce batch size
- Use smaller input resolution
- Close other GPU-intensive applications

## Tech Stack

- **Backend**: FastAPI, TensorRT, ONNX Runtime, OpenCV
- **Frontend**: React, TypeScript, TailwindCSS, Recharts, Zustand
- **ML**: YOLOv8 (Ultralytics), PyTorch
- **Containerization**: Docker, NVIDIA Container Toolkit

## License

MIT License - See [LICENSE](LICENSE) for details.

## Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt)
- [edge-ai-commons](https://github.com/palideu/edge-ai-commons)
