#!/bin/bash
# =============================================================================
# Convert ONNX ke TensorRT Engine
# =============================================================================
# Deskripsi: Script ini mengconvert ONNX model ke TensorRT engine
# Penggunaan: ./scripts/convert_tensorrt.sh --onnx model.onnx
# PENTING: Jalankan script ini di Jetson Nano!
# =============================================================================

set -e

# Warna untuk output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Default values
ONNX_PATH="models/onnx/yolov8n.onnx"
OUTPUT_DIR="models/tensorrt"
PRECISION="fp16"      # fp32, fp16, atau int8
WORKSPACE=1024        # Workspace size in MB
BATCH_SIZE=1          # Batch size untuk inference

# -----------------------------------------------------------------------------
# Parse command line arguments
# -----------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        --onnx)
            ONNX_PATH="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --precision)
            PRECISION="$2"
            shift 2
            ;;
        --workspace)
            WORKSPACE="$2"
            shift 2
            ;;
        --batch)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --onnx PATH       Input ONNX model (default: models/onnx/yolov8n.onnx)"
            echo "  --output DIR      Output directory (default: models/tensorrt)"
            echo "  --precision MODE  Precision: fp32, fp16, int8 (default: fp16)"
            echo "  --workspace N     Workspace size in MB (default: 1024)"
            echo "  --batch N         Batch size (default: 1)"
            echo ""
            echo "Example:"
            echo "  $0 --onnx models/onnx/yolov8n.onnx --precision fp16"
            echo ""
            echo "NOTE: Run this script on Jetson Nano!"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# -----------------------------------------------------------------------------
# Check environment
# -----------------------------------------------------------------------------
echo -e "${GREEN}=== Convert to TensorRT ===${NC}"
echo ""

# Check if running on Jetson
if [ ! -f "/etc/nv_tegra_release" ]; then
    echo -e "${YELLOW}Warning: This doesn't appear to be a Jetson device.${NC}"
    echo -e "${YELLOW}TensorRT conversion should ideally be done on the target device.${NC}"
    echo ""
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 0
    fi
fi

# Check if ONNX file exists
if [ ! -f "$ONNX_PATH" ]; then
    echo -e "${RED}Error: ONNX model not found: $ONNX_PATH${NC}"
    echo ""
    echo "Available ONNX models:"
    ls -la models/onnx/*.onnx 2>/dev/null || echo "No .onnx files in models/onnx/"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Get output filename
BASENAME=$(basename "$ONNX_PATH" .onnx)
OUTPUT_PATH="${OUTPUT_DIR}/${BASENAME}_${PRECISION}.engine"

# -----------------------------------------------------------------------------
# Print conversion configuration
# -----------------------------------------------------------------------------
echo "Conversion Configuration:"
echo "  Input:      $ONNX_PATH"
echo "  Output:     $OUTPUT_PATH"
echo "  Precision:  $PRECISION"
echo "  Workspace:  ${WORKSPACE}MB"
echo "  Batch Size: $BATCH_SIZE"
echo ""

# -----------------------------------------------------------------------------
# Run conversion
# -----------------------------------------------------------------------------
echo -e "${YELLOW}Converting to TensorRT (this may take several minutes)...${NC}"
echo ""

# Run conversion using Python script
python training/scripts/convert_tensorrt.py \
    --onnx "$ONNX_PATH" \
    --output "$OUTPUT_PATH" \
    --precision "$PRECISION" \
    --workspace "$WORKSPACE" \
    --batch "$BATCH_SIZE"

# -----------------------------------------------------------------------------
# Verify conversion
# -----------------------------------------------------------------------------
if [ -f "$OUTPUT_PATH" ]; then
    echo ""
    echo -e "${GREEN}=== Conversion Complete! ===${NC}"
    echo ""
    echo "Output file: $OUTPUT_PATH"
    echo "File size: $(ls -lh "$OUTPUT_PATH" | awk '{print $5}')"
    echo ""
    echo "Next steps:"
    echo "  1. Run inference: ./scripts/run_inference.sh --model $OUTPUT_PATH"
    echo ""
else
    echo -e "${RED}Conversion failed!${NC}"
    exit 1
fi
