#!/bin/bash
# =============================================================================
# Run Inference untuk Edge AI Object Detection
# =============================================================================
# Deskripsi: Script ini menjalankan inference menggunakan model yang sudah ditraining
# Penggunaan: ./scripts/run_inference.sh --source 0 --model model.engine
# =============================================================================

set -e

# Warna untuk output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Default values
SOURCE="0"                                    # 0 untuk webcam, atau path ke file
MODEL="models/tensorrt/yolov8n_fp16.engine"  # Path ke model
CONF_THRESHOLD=0.5                            # Confidence threshold
IOU_THRESHOLD=0.45                            # IOU threshold untuk NMS
SHOW=true                                     # Tampilkan hasil
SAVE=false                                    # Simpan hasil
OUTPUT_DIR="outputs"                          # Directory untuk output

# -----------------------------------------------------------------------------
# Parse command line arguments
# -----------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        --source|-s)
            SOURCE="$2"
            shift 2
            ;;
        --model|-m)
            MODEL="$2"
            shift 2
            ;;
        --conf)
            CONF_THRESHOLD="$2"
            shift 2
            ;;
        --iou)
            IOU_THRESHOLD="$2"
            shift 2
            ;;
        --no-show)
            SHOW=false
            shift
            ;;
        --save)
            SAVE=true
            shift
            ;;
        --output|-o)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --source, -s PATH   Input source: 0 (webcam), video path, image path"
            echo "  --model, -m PATH    Model path (.pt, .onnx, or .engine)"
            echo "  --conf FLOAT        Confidence threshold (default: 0.5)"
            echo "  --iou FLOAT         IOU threshold for NMS (default: 0.45)"
            echo "  --no-show           Don't display results"
            echo "  --save              Save results to output directory"
            echo "  --output, -o DIR    Output directory (default: outputs)"
            echo ""
            echo "Examples:"
            echo "  $0 --source 0 --model models/weights/yolov8n.pt"
            echo "  $0 --source video.mp4 --model models/tensorrt/yolov8n_fp16.engine"
            echo "  $0 --source image.jpg --save"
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
echo -e "${GREEN}=== Object Detection Inference ===${NC}"
echo ""

# Check model
if [ ! -f "$MODEL" ]; then
    # Try to find model in common locations
    if [ -f "models/weights/$MODEL" ]; then
        MODEL="models/weights/$MODEL"
    elif [ -f "models/tensorrt/$MODEL" ]; then
        MODEL="models/tensorrt/$MODEL"
    elif [ -f "models/onnx/$MODEL" ]; then
        MODEL="models/onnx/$MODEL"
    else
        echo -e "${RED}Error: Model not found: $MODEL${NC}"
        echo ""
        echo "Available models:"
        echo "  PyTorch:"
        ls models/weights/*.pt 2>/dev/null || echo "    No .pt files"
        echo "  ONNX:"
        ls models/onnx/*.onnx 2>/dev/null || echo "    No .onnx files"
        echo "  TensorRT:"
        ls models/tensorrt/*.engine 2>/dev/null || echo "    No .engine files"
        exit 1
    fi
fi

# Check source (if not webcam)
if [[ "$SOURCE" != "0" && ! -f "$SOURCE" && ! "$SOURCE" =~ ^rtsp:// && ! "$SOURCE" =~ ^http:// ]]; then
    echo -e "${RED}Error: Source not found: $SOURCE${NC}"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# -----------------------------------------------------------------------------
# Print configuration
# -----------------------------------------------------------------------------
echo "Inference Configuration:"
echo "  Source:     $SOURCE"
echo "  Model:      $MODEL"
echo "  Confidence: $CONF_THRESHOLD"
echo "  IOU:        $IOU_THRESHOLD"
echo "  Show:       $SHOW"
echo "  Save:       $SAVE"
echo "  Output:     $OUTPUT_DIR"
echo ""

# -----------------------------------------------------------------------------
# Run inference
# -----------------------------------------------------------------------------
echo -e "${YELLOW}Starting inference...${NC}"
echo -e "${YELLOW}Press 'q' to quit${NC}"
echo ""

# Build arguments
SHOW_ARG=""
if [ "$SHOW" = true ]; then
    SHOW_ARG="--show"
fi

SAVE_ARG=""
if [ "$SAVE" = true ]; then
    SAVE_ARG="--save"
fi

# Run using Python
python -c "
import sys
sys.path.insert(0, 'src')

from ultralytics import YOLO
import cv2

# Load model
print('Loading model...')
model = YOLO('$MODEL')

# Run inference
print('Running inference...')
results = model(
    source='$SOURCE',
    conf=$CONF_THRESHOLD,
    iou=$IOU_THRESHOLD,
    show=$SHOW,
    save=$SAVE,
    project='$OUTPUT_DIR',
    stream=True
)

# Process results
for r in results:
    # Inference sudah diproses oleh YOLO
    pass

print('Inference complete!')
"

echo ""
echo -e "${GREEN}=== Inference Complete! ===${NC}"

if [ "$SAVE" = true ]; then
    echo ""
    echo "Results saved to: $OUTPUT_DIR"
fi
