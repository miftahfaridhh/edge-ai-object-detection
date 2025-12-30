#!/bin/bash
# =============================================================================
# Setup Script untuk Edge AI Object Detection
# =============================================================================
# Deskripsi: Script ini akan menyiapkan environment untuk project
# Penggunaan: ./scripts/setup.sh
# =============================================================================

set -e  # Exit on error

# Warna untuk output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== Setting up Edge AI Object Detection ===${NC}"

# -----------------------------------------------------------------------------
# 1. Check Python version
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[1/5] Checking Python version...${NC}"
PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
REQUIRED_VERSION="3.8"

if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then
    echo -e "${RED}Error: Python $REQUIRED_VERSION or higher is required (found $PYTHON_VERSION)${NC}"
    exit 1
fi
echo -e "Python version: $PYTHON_VERSION ${GREEN}OK${NC}"

# -----------------------------------------------------------------------------
# 2. Create virtual environment
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[2/5] Creating virtual environment...${NC}"
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "Virtual environment created ${GREEN}OK${NC}"
else
    echo -e "Virtual environment already exists ${GREEN}OK${NC}"
fi

# Activate virtual environment
source venv/bin/activate

# -----------------------------------------------------------------------------
# 3. Upgrade pip and install dependencies
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[3/5] Installing dependencies...${NC}"
pip install --upgrade pip

# Install base dependencies
pip install -e ".[inference]"

echo -e "Dependencies installed ${GREEN}OK${NC}"

# -----------------------------------------------------------------------------
# 4. Create necessary directories
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[4/5] Creating directories...${NC}"
mkdir -p models/weights
mkdir -p models/onnx
mkdir -p models/tensorrt
mkdir -p data/images
mkdir -p data/videos
mkdir -p data/datasets
mkdir -p logs
mkdir -p outputs

echo -e "Directories created ${GREEN}OK${NC}"

# -----------------------------------------------------------------------------
# 5. Verify installation
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[5/5] Verifying installation...${NC}"

# Check if ultralytics is installed
python3 -c "import ultralytics; print(f'Ultralytics version: {ultralytics.__version__}')" 2>/dev/null || {
    echo -e "${YELLOW}Installing ultralytics...${NC}"
    pip install ultralytics
}

# Check if CUDA is available (optional)
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')" 2>/dev/null || {
    echo -e "${YELLOW}Note: PyTorch not found. Install it based on your system.${NC}"
}

echo ""
echo -e "${GREEN}=== Setup Complete! ===${NC}"
echo ""
echo "Next steps:"
echo "  1. Activate environment: source venv/bin/activate"
echo "  2. Download models: ./scripts/download_models.sh"
echo "  3. Run inference: ./scripts/run_inference.sh"
echo ""
