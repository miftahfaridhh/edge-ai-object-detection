#!/bin/bash
# =============================================================================
# Training Script untuk Edge AI Object Detection
# =============================================================================
# Deskripsi: Script ini untuk fine-tune YOLOv8 pada custom dataset
# Penggunaan: ./scripts/train.sh --data dataset.yaml --epochs 100
# =============================================================================

set -e

# Warna untuk output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Default values
MODEL="yolov8n.pt"           # Base model untuk fine-tuning
DATA="data/datasets/coco.yaml"  # Path ke dataset config
EPOCHS=100                    # Jumlah epochs
BATCH_SIZE=16                 # Batch size (kurangi jika OOM)
IMG_SIZE=640                  # Input image size
DEVICE=""                     # Device (auto-detect)
PROJECT="runs/train"          # Output directory
NAME="exp"                    # Experiment name

# -----------------------------------------------------------------------------
# Parse command line arguments
# -----------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --data)
            DATA="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --imgsz)
            IMG_SIZE="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --project)
            PROJECT="$2"
            shift 2
            ;;
        --name)
            NAME="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --model PATH    Base model (default: yolov8n.pt)"
            echo "  --data PATH     Dataset config file (default: data/datasets/coco.yaml)"
            echo "  --epochs N      Number of epochs (default: 100)"
            echo "  --batch N       Batch size (default: 16)"
            echo "  --imgsz N       Image size (default: 640)"
            echo "  --device DEV    Device: 0, 0,1, cpu (default: auto)"
            echo "  --project DIR   Project directory (default: runs/train)"
            echo "  --name NAME     Experiment name (default: exp)"
            echo ""
            echo "Example:"
            echo "  $0 --data custom.yaml --epochs 50 --batch 8"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# -----------------------------------------------------------------------------
# Validate inputs
# -----------------------------------------------------------------------------
echo -e "${GREEN}=== YOLOv8 Training ===${NC}"
echo ""

# Check if model exists
if [[ ! -f "$MODEL" && ! -f "models/weights/$MODEL" ]]; then
    echo -e "${YELLOW}Model $MODEL not found locally, will download from Ultralytics...${NC}"
fi

# Check if data file exists
if [ ! -f "$DATA" ]; then
    echo -e "${RED}Error: Dataset config not found: $DATA${NC}"
    echo ""
    echo "Please create a dataset YAML file with the following format:"
    echo "---"
    echo "path: /path/to/dataset"
    echo "train: images/train"
    echo "val: images/val"
    echo "names:"
    echo "  0: class1"
    echo "  1: class2"
    echo "---"
    exit 1
fi

# -----------------------------------------------------------------------------
# Print training configuration
# -----------------------------------------------------------------------------
echo "Training Configuration:"
echo "  Model:      $MODEL"
echo "  Data:       $DATA"
echo "  Epochs:     $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Image Size: $IMG_SIZE"
echo "  Device:     ${DEVICE:-auto}"
echo "  Output:     $PROJECT/$NAME"
echo ""

# Ask for confirmation
read -p "Start training? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Training cancelled."
    exit 0
fi

# -----------------------------------------------------------------------------
# Run training
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}Starting training...${NC}"

# Build device argument
DEVICE_ARG=""
if [ -n "$DEVICE" ]; then
    DEVICE_ARG="device=$DEVICE"
fi

# Run training using Python script
python training/scripts/train.py \
    --model "$MODEL" \
    --data "$DATA" \
    --epochs "$EPOCHS" \
    --batch "$BATCH_SIZE" \
    --imgsz "$IMG_SIZE" \
    --project "$PROJECT" \
    --name "$NAME"

# -----------------------------------------------------------------------------
# Post-training
# -----------------------------------------------------------------------------
echo ""
echo -e "${GREEN}=== Training Complete! ===${NC}"
echo ""
echo "Results saved to: $PROJECT/$NAME"
echo ""
echo "Best model: $PROJECT/$NAME/weights/best.pt"
echo "Last model: $PROJECT/$NAME/weights/last.pt"
echo ""
echo "Next steps:"
echo "  1. Evaluate: python training/scripts/evaluate.py --weights $PROJECT/$NAME/weights/best.pt"
echo "  2. Export: ./scripts/export_onnx.sh --weights $PROJECT/$NAME/weights/best.pt"
echo ""
