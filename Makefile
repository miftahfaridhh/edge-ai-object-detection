# Edge AI Object Detection Makefile

.PHONY: help install train evaluate export test dev clean docker-build

# Default target
help:
	@echo "Edge AI Object Detection - Available commands:"
	@echo ""
	@echo "Setup:"
	@echo "  make install          Install package in development mode"
	@echo "  make install-training Install with training dependencies"
	@echo ""
	@echo "Training:"
	@echo "  make train            Train YOLOv8n on COCO dataset"
	@echo "  make train-custom     Train on custom dataset (DATA=path/to/data.yaml)"
	@echo "  make train-resume     Resume training from checkpoint"
	@echo "  make evaluate         Evaluate trained model"
	@echo "  make export-onnx      Export model to ONNX format"
	@echo "  make convert-trt      Convert ONNX to TensorRT (run on Jetson)"
	@echo ""
	@echo "Development:"
	@echo "  make dev              Run API server in development mode"
	@echo "  make test             Run tests"
	@echo "  make lint             Run linters"
	@echo "  make format           Format code"
	@echo ""
	@echo "Frontend:"
	@echo "  make frontend-install Install frontend dependencies"
	@echo "  make frontend-dev     Run frontend dev server"
	@echo "  make frontend-build   Build frontend for production"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-training  Build training Docker image"
	@echo "  make docker-jetson    Build Jetson inference image"
	@echo "  make docker-up        Start all services"
	@echo ""
	@echo "Deployment:"
	@echo "  make benchmark        Run inference benchmark"
	@echo "  make demo             Run demo with webcam"

# ============================================
# Setup
# ============================================

install:
	pip install -e .

install-training:
	pip install -e ".[training,dev]"

install-inference:
	pip install -e ".[inference]"

# ============================================
# Training
# ============================================

# Default training parameters
EPOCHS ?= 100
BATCH ?= 16
IMGSZ ?= 640
MODEL ?= yolov8n.pt
DATA ?= coco.yaml
DEVICE ?= 0

train:
	python training/scripts/train.py \
		--model $(MODEL) \
		--data $(DATA) \
		--epochs $(EPOCHS) \
		--batch $(BATCH) \
		--imgsz $(IMGSZ) \
		--device $(DEVICE)

train-custom:
	@if [ -z "$(DATA)" ]; then echo "Usage: make train-custom DATA=path/to/data.yaml"; exit 1; fi
	python training/scripts/train.py \
		--model $(MODEL) \
		--data $(DATA) \
		--epochs $(EPOCHS) \
		--batch $(BATCH) \
		--imgsz $(IMGSZ) \
		--device $(DEVICE)

train-resume:
	python training/scripts/train.py \
		--resume \
		--device $(DEVICE)

evaluate:
	python training/scripts/evaluate.py \
		--model models/yolov8n_best.pt \
		--data $(DATA) \
		--device $(DEVICE)

export-onnx:
	python training/scripts/export_onnx.py \
		--model models/yolov8n_best.pt \
		--output models/yolov8n.onnx \
		--imgsz 416 \
		--simplify

# Run this on Jetson Nano
convert-trt:
	python training/scripts/convert_tensorrt.py \
		--onnx models/yolov8n.onnx \
		--output models/yolov8n.engine \
		--fp16

# Alternative: use trtexec directly
convert-trt-cli:
	trtexec \
		--onnx=models/yolov8n.onnx \
		--saveEngine=models/yolov8n.engine \
		--fp16 \
		--workspace=2048

# ============================================
# Development
# ============================================

dev:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

test:
	pytest tests/ -v --cov=src --cov-report=html

test-fast:
	pytest tests/ -v -x --tb=short

lint:
	ruff check src/ tests/ training/
	mypy src/

format:
	black src/ tests/ training/
	ruff check --fix src/ tests/ training/

clean:
	rm -rf build/ dist/ *.egg-info/
	rm -rf .pytest_cache/ .mypy_cache/ .ruff_cache/
	rm -rf htmlcov/ .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

# ============================================
# Frontend
# ============================================

frontend-install:
	cd frontend && npm install

frontend-dev:
	cd frontend && npm run dev

frontend-build:
	cd frontend && npm run build

# ============================================
# Docker
# ============================================

docker-training:
	docker build -f docker/Dockerfile.training -t edge-ai-detection:training .

docker-jetson:
	docker build -f docker/Dockerfile.jetson -t edge-ai-detection:jetson .

docker-up:
	docker-compose -f docker/docker-compose.yml up -d

docker-down:
	docker-compose -f docker/docker-compose.yml down

docker-logs:
	docker-compose -f docker/docker-compose.yml logs -f

# ============================================
# Deployment & Demo
# ============================================

# Run on Jetson with webcam
demo:
	python -m src.api.main --source 0 --engine models/yolov8n.engine

# Run with video file
demo-video:
	@if [ -z "$(VIDEO)" ]; then echo "Usage: make demo-video VIDEO=path/to/video.mp4"; exit 1; fi
	python -m src.api.main --source $(VIDEO) --engine models/yolov8n.engine

# Benchmark inference performance
benchmark:
	python -c "from src.inference.detection_engine import DetectionEngine; \
		engine = DetectionEngine('models/yolov8n.engine'); \
		engine.benchmark(iterations=100)"

# Transfer model to Jetson
JETSON_HOST ?= jetson.local
JETSON_USER ?= jetson

deploy-model:
	rsync -avz --progress models/yolov8n.onnx $(JETSON_USER)@$(JETSON_HOST):~/edge-ai-object-detection/models/

deploy-code:
	rsync -avz --progress \
		--exclude '__pycache__' \
		--exclude '.git' \
		--exclude 'node_modules' \
		--exclude '*.engine' \
		--exclude '*.pt' \
		. $(JETSON_USER)@$(JETSON_HOST):~/edge-ai-object-detection/
