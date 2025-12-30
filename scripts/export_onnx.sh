#!/bin/bash
# =============================================================================
# Export Model ke ONNX Format
# =============================================================================
# Deskripsi: Script ini mengexport PyTorch model ke ONNX format
# Penggunaan: ./scripts/export_onnx.sh --weights model.pt
# =============================================================================

set -e

# Warna untuk output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Default values
WEIGHTS="models/weights/yolov8n.pt"
OUTPUT_DIR="models/onnx"
IMG_SIZE=640
OPSET=12              # ONNX opset version
SIMPLIFY=true         # Simplify ONNX model
DYNAMIC=false         # Dynamic batch size

# -----------------------------------------------------------------------------
# Parse command line arguments
# -----------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        --weights)
            WEIGHTS="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --imgsz)
            IMG_SIZE="$2"
            shift 2
            ;;
        --opset)
            OPSET="$2"
            shift 2
            ;;
        --no-simplify)
            SIMPLIFY=false
            shift
            ;;
        --dynamic)
            DYNAMIC=true
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --weights PATH    Input PyTorch model (default: models/weights/yolov8n.pt)"
            echo "  --output DIR      Output directory (default: models/onnx)"
            echo "  --imgsz N         Image size (default: 640)"
            echo "  --opset N         ONNX opset version (default: 12)"
            echo "  --no-simplify     Don't simplify ONNX model"
            echo "  --dynamic         Use dynamic batch size"
            echo ""
            echo "Example:"
            echo "  $0 --weights runs/train/exp/weights/best.pt --imgsz 640"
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
echo -e "${GREEN}=== Export to ONNX ===${NC}"
echo ""

# Check if weights exist
if [ ! -f "$WEIGHTS" ]; then
    echo -e "${RED}Error: Model not found: $WEIGHTS${NC}"
    echo ""
    echo "Available models:"
    ls -la models/weights/*.pt 2>/dev/null || echo "No .pt files in models/weights/"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Get output filename
BASENAME=$(basename "$WEIGHTS" .pt)
OUTPUT_PATH="${OUTPUT_DIR}/${BASENAME}.onnx"

# -----------------------------------------------------------------------------
# Print export configuration
# -----------------------------------------------------------------------------
echo "Export Configuration:"
echo "  Input:     $WEIGHTS"
echo "  Output:    $OUTPUT_PATH"
echo "  Image Size: ${IMG_SIZE}x${IMG_SIZE}"
echo "  ONNX Opset: $OPSET"
echo "  Simplify:   $SIMPLIFY"
echo "  Dynamic:    $DYNAMIC"
echo ""

# -----------------------------------------------------------------------------
# Run export
# -----------------------------------------------------------------------------
echo -e "${YELLOW}Exporting to ONNX...${NC}"

# Build arguments
SIMPLIFY_ARG=""
if [ "$SIMPLIFY" = true ]; then
    SIMPLIFY_ARG="--simplify"
fi

DYNAMIC_ARG=""
if [ "$DYNAMIC" = true ]; then
    DYNAMIC_ARG="--dynamic"
fi

# Run export using Python script
python training/scripts/export_onnx.py \
    --weights "$WEIGHTS" \
    --output "$OUTPUT_PATH" \
    --imgsz "$IMG_SIZE" \
    --opset "$OPSET" \
    $SIMPLIFY_ARG \
    $DYNAMIC_ARG

# -----------------------------------------------------------------------------
# Verify export
# -----------------------------------------------------------------------------
if [ -f "$OUTPUT_PATH" ]; then
    echo ""
    echo -e "${GREEN}=== Export Complete! ===${NC}"
    echo ""
    echo "Output file: $OUTPUT_PATH"
    echo "File size: $(ls -lh "$OUTPUT_PATH" | awk '{print $5}')"
    echo ""
    echo "Next steps:"
    echo "  1. Copy to Jetson: scp $OUTPUT_PATH jetson@<ip>:~/models/"
    echo "  2. Convert to TensorRT: ./scripts/convert_tensorrt.sh --onnx $OUTPUT_PATH"
    echo ""
else
    echo -e "${RED}Export failed!${NC}"
    exit 1
fi
