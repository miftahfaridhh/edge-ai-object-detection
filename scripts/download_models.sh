#!/bin/bash
# =============================================================================
# Download Pretrained Models untuk Edge AI Object Detection
# =============================================================================
# Deskripsi: Script ini akan mendownload pretrained YOLOv8 models
# Penggunaan: ./scripts/download_models.sh [--all|--nano|--small|--medium]
# =============================================================================

set -e

# Warna untuk output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Directory untuk menyimpan models
MODELS_DIR="models/weights"
mkdir -p $MODELS_DIR

# Base URL untuk YOLOv8 models
BASE_URL="https://github.com/ultralytics/assets/releases/download/v8.3.0"

# Function untuk download model
download_model() {
    local model_name=$1
    local url="${BASE_URL}/${model_name}"
    local output_path="${MODELS_DIR}/${model_name}"

    if [ -f "$output_path" ]; then
        echo -e "${YELLOW}Model $model_name already exists, skipping...${NC}"
        return 0
    fi

    echo -e "${YELLOW}Downloading $model_name...${NC}"
    wget -q --show-progress -O "$output_path" "$url"

    if [ $? -eq 0 ]; then
        echo -e "${GREEN}Downloaded $model_name successfully${NC}"
    else
        echo -e "${RED}Failed to download $model_name${NC}"
        return 1
    fi
}

# Parse arguments
MODEL_TYPE=${1:-"--nano"}

echo -e "${GREEN}=== Downloading YOLOv8 Pretrained Models ===${NC}"
echo ""

case $MODEL_TYPE in
    --all)
        echo "Downloading all models (nano, small, medium, large)..."
        download_model "yolov8n.pt"
        download_model "yolov8s.pt"
        download_model "yolov8m.pt"
        download_model "yolov8l.pt"
        ;;
    --nano)
        echo "Downloading YOLOv8 Nano (recommended for Jetson Nano)..."
        download_model "yolov8n.pt"
        ;;
    --small)
        echo "Downloading YOLOv8 Small..."
        download_model "yolov8s.pt"
        ;;
    --medium)
        echo "Downloading YOLOv8 Medium..."
        download_model "yolov8m.pt"
        ;;
    --large)
        echo "Downloading YOLOv8 Large..."
        download_model "yolov8l.pt"
        ;;
    *)
        echo "Usage: $0 [--all|--nano|--small|--medium|--large]"
        echo ""
        echo "Options:"
        echo "  --nano    Download YOLOv8n (6.3MB) - Fastest, untuk Jetson Nano"
        echo "  --small   Download YOLOv8s (22MB) - Balance speed/accuracy"
        echo "  --medium  Download YOLOv8m (52MB) - Higher accuracy"
        echo "  --large   Download YOLOv8l (87MB) - Best accuracy"
        echo "  --all     Download all models"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}=== Download Complete! ===${NC}"
echo ""
echo "Downloaded models:"
ls -lh $MODELS_DIR/*.pt 2>/dev/null || echo "No models found"
echo ""
echo "Next steps:"
echo "  1. Export to ONNX: ./scripts/export_onnx.sh"
echo "  2. Convert to TensorRT (on Jetson): ./scripts/convert_tensorrt.sh"
echo ""
