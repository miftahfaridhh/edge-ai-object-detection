# Edge AI Object Detection - Implementation Plan

## Project Overview

Real-time object detection system using YOLOv8 optimized for NVIDIA Jetson Nano deployment. Training on server with RTX 5090, inference on edge device.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           TRAINING SERVER (RTX 5090)                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐  │
│  │   Dataset   │───▶│   Train     │───▶│   Export    │───▶│   Test      │  │
│  │   (COCO)    │    │  YOLOv8n    │    │   ONNX      │    │  TensorRT   │  │
│  └─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘  │
│                                              │                              │
└──────────────────────────────────────────────┼──────────────────────────────┘
                                               │ rsync model.onnx
                                               ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           JETSON NANO (JetPack 4.6.6)                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐  │
│  │   Build     │───▶│   Load      │───▶│   Capture   │───▶│   Stream    │  │
│  │  TensorRT   │    │   Engine    │    │   Webcam    │    │  WebSocket  │  │
│  └─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘  │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                        FastAPI Backend                               │   │
│  │  - POST /detect (single image)                                       │   │
│  │  - WS /ws/stream (real-time video)                                   │   │
│  │  - GET /metrics (performance stats)                                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                        React Frontend                                │   │
│  │  - Live video stream with detection overlay                          │   │
│  │  - Real-time metrics dashboard                                       │   │
│  │  - Detection history and statistics                                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Repository Structure

```
edge-ai-object-detection/
├── src/
│   ├── models/
│   │   └── yolo/
│   │       ├── __init__.py
│   │       ├── detector.py         # YOLOv8 TensorRT detector
│   │       └── postprocess.py      # NMS, box decoding
│   ├── inference/
│   │   ├── __init__.py
│   │   └── detection_engine.py     # Main detection pipeline
│   └── api/
│       ├── __init__.py
│       ├── main.py                 # FastAPI application
│       ├── routes/
│       │   ├── __init__.py
│       │   ├── detect.py           # Detection endpoints
│       │   ├── stream.py           # WebSocket streaming
│       │   └── metrics.py          # Metrics endpoints
│       └── schemas/
│           ├── __init__.py
│           └── detection.py        # Pydantic models
├── training/
│   ├── configs/
│   │   ├── yolov8n.yaml            # Model config
│   │   ├── yolov8n-416.yaml        # Jetson-optimized config
│   │   └── coco.yaml               # Dataset config
│   ├── scripts/
│   │   ├── train.py                # Training script
│   │   ├── evaluate.py             # Evaluation script
│   │   ├── export_onnx.py          # ONNX export
│   │   └── convert_tensorrt.py     # TensorRT conversion
│   └── notebooks/
│       └── training_analysis.ipynb
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── pages/
│   │   │   ├── LiveStream.tsx      # Main detection view
│   │   │   └── Dashboard.tsx       # Metrics dashboard
│   │   ├── components/
│   │   │   ├── DetectionStats.tsx
│   │   │   └── ClassFilter.tsx
│   │   └── stores/
│   │       └── detectionStore.ts   # Zustand store
│   ├── package.json
│   └── vite.config.ts
├── docker/
│   ├── Dockerfile.training         # Training image
│   ├── Dockerfile.jetson           # Jetson inference image
│   └── docker-compose.yml
├── tests/
│   ├── test_detector.py
│   ├── test_api.py
│   └── conftest.py
├── models/                         # Model artifacts (gitignored)
│   ├── yolov8n.pt
│   ├── yolov8n.onnx
│   └── yolov8n.engine
├── pyproject.toml
├── Makefile
├── plan.md
└── README.md
```

## Implementation Phases

### Phase 1.1: Project Setup
- [x] Create repository structure
- [ ] Setup pyproject.toml with dependencies
- [ ] Create Makefile with common commands
- [ ] Setup Docker configurations

### Phase 1.2: Training Pipeline
- [ ] Create training configuration (yolov8n.yaml)
- [ ] Implement train.py script
- [ ] Implement evaluate.py script
- [ ] Implement export_onnx.py script
- [ ] Implement convert_tensorrt.py script

### Phase 1.3: Inference Engine
- [ ] Implement YOLOv8 TensorRT detector class
- [ ] Implement postprocessing (NMS, box decoding)
- [ ] Implement detection pipeline with metrics
- [ ] Add support for multiple input sources

### Phase 1.4: API Backend
- [ ] Create FastAPI application
- [ ] Implement POST /detect endpoint
- [ ] Implement WebSocket /ws/stream endpoint
- [ ] Implement GET /metrics endpoint
- [ ] Add request validation with Pydantic

### Phase 1.5: React Frontend
- [ ] Setup Vite + React + TailwindCSS
- [ ] Implement LiveStream page
- [ ] Implement Dashboard page
- [ ] Add detection statistics component
- [ ] Add class filter component

### Phase 1.6: Docker & Deployment
- [ ] Create training Dockerfile
- [ ] Create Jetson inference Dockerfile
- [ ] Create docker-compose.yml
- [ ] Test deployment pipeline
- [ ] Write deployment documentation

## Technical Specifications

### Model Configuration

| Parameter | Training | Jetson Deployment |
|-----------|----------|-------------------|
| Model | YOLOv8n | YOLOv8n |
| Input Size | 640x640 | 416x416 |
| Batch Size | 16 | 1 |
| Precision | FP32 | FP16 |
| Framework | PyTorch | TensorRT |

### Performance Targets (Jetson Nano)

| Metric | Target | Acceptable |
|--------|--------|------------|
| FPS | 25+ | 20+ |
| Latency | <40ms | <50ms |
| Memory | <2GB | <2.5GB |
| mAP@0.5 | >0.45 | >0.40 |

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/detect` | Single image detection |
| POST | `/detect/batch` | Batch detection |
| GET | `/detect/classes` | List available classes |
| WS | `/ws/stream` | Real-time video stream |
| GET | `/metrics` | Performance metrics |
| GET | `/health` | Health check |

### WebSocket Message Format

```json
// Frame with detections
{
  "type": "frame",
  "frame_id": 12345,
  "timestamp": 1703500000000,
  "detections": [
    {
      "id": "det_001",
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.92,
      "bbox": {
        "x1": 100, "y1": 50,
        "x2": 300, "y2": 400
      }
    }
  ],
  "metrics": {
    "fps": 24.5,
    "inference_time": 38.2
  }
}
```

## Dependencies

### Python (Backend)
```
edge-ai-commons[inference,api,metrics]
ultralytics>=8.0.0
onnx>=1.14.0
onnxsim>=0.4.0
tensorrt  # System package on Jetson
pycuda
```

### JavaScript (Frontend)
```
react
react-dom
@edge-ai/commons-ui
zustand
react-query
tailwindcss
vite
```

## Dataset

Using COCO 2017 dataset for training:
- Train: 118,287 images
- Val: 5,000 images
- 80 object classes

For Jetson demo, focus on common classes:
- person, car, truck, bus, motorcycle, bicycle
- dog, cat, bird
- chair, table, couch

## File Creation Order

1. **Project Configuration**
   - `pyproject.toml`
   - `Makefile`
   - `.gitignore`

2. **Training Scripts**
   - `training/configs/yolov8n.yaml`
   - `training/configs/coco.yaml`
   - `training/scripts/train.py`
   - `training/scripts/export_onnx.py`
   - `training/scripts/convert_tensorrt.py`

3. **Inference Engine**
   - `src/models/yolo/detector.py`
   - `src/models/yolo/postprocess.py`
   - `src/inference/detection_engine.py`

4. **API Backend**
   - `src/api/schemas/detection.py`
   - `src/api/routes/detect.py`
   - `src/api/routes/stream.py`
   - `src/api/routes/metrics.py`
   - `src/api/main.py`

5. **Frontend**
   - `frontend/package.json`
   - `frontend/src/App.tsx`
   - `frontend/src/pages/LiveStream.tsx`
   - `frontend/src/pages/Dashboard.tsx`

6. **Docker**
   - `docker/Dockerfile.training`
   - `docker/Dockerfile.jetson`
   - `docker/docker-compose.yml`

7. **Documentation**
   - `README.md`

## Commands Reference

```bash
# Training
make train                    # Train YOLOv8n on COCO
make train-resume            # Resume training
make evaluate                # Evaluate model
make export-onnx             # Export to ONNX
make convert-tensorrt        # Convert to TensorRT (on Jetson)

# Development
make dev                     # Run API in development mode
make frontend-dev            # Run frontend dev server
make test                    # Run tests

# Docker
make docker-build-training   # Build training image
make docker-build-jetson     # Build Jetson image
make docker-up               # Start all services

# Deployment
make deploy-jetson           # Deploy to Jetson
make benchmark               # Run performance benchmark
```

## Next Steps

After completing this project:
1. Document training results and benchmark
2. Create demo video/GIF for README
3. Move to Phase 2: edge-ai-attendance (Face Recognition)
