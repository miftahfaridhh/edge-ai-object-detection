#!/usr/bin/env python3
"""
Export YOLOv8 Model to ONNX

Export trained YOLOv8 model to ONNX format for TensorRT conversion.

Usage:
    python export_onnx.py --model models/yolov8n_best.pt --output models/yolov8n.onnx
    python export_onnx.py --model models/yolov8n_best.pt --imgsz 416 --simplify
"""

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def export_onnx(
    model_path: str,
    output_path: str = None,
    imgsz: int = 640,
    batch: int = 1,
    half: bool = False,
    dynamic: bool = False,
    simplify: bool = True,
    opset: int = 17,
):
    """
    Export YOLOv8 model to ONNX format.

    Args:
        model_path: Path to trained model (.pt file)
        output_path: Output ONNX path (default: same as input with .onnx)
        imgsz: Input image size
        batch: Batch size (use 1 for TensorRT)
        half: Export as FP16 (not recommended for ONNX, use TensorRT FP16)
        dynamic: Dynamic input shapes
        simplify: Simplify ONNX model with onnxsim
        opset: ONNX opset version
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if output_path is None:
        output_path = model_path.with_suffix(".onnx")
    else:
        output_path = Path(output_path)

    logger.info("=" * 60)
    logger.info("ONNX Export Configuration")
    logger.info("=" * 60)
    logger.info(f"Input model: {model_path}")
    logger.info(f"Output path: {output_path}")
    logger.info(f"Image size: {imgsz}")
    logger.info(f"Batch size: {batch}")
    logger.info(f"Half precision: {half}")
    logger.info(f"Dynamic shapes: {dynamic}")
    logger.info(f"Simplify: {simplify}")
    logger.info(f"Opset: {opset}")
    logger.info("=" * 60)

    # Load model
    logger.info("Loading model...")
    model = YOLO(str(model_path))

    # Export to ONNX
    logger.info("Exporting to ONNX...")
    exported_path = model.export(
        format="onnx",
        imgsz=imgsz,
        batch=batch,
        half=half,
        dynamic=dynamic,
        simplify=simplify,
        opset=opset,
    )

    # Move to desired output path if different
    exported_path = Path(exported_path)
    if exported_path != output_path:
        import shutil
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(exported_path), str(output_path))
        logger.info(f"Moved to {output_path}")

    # Validate ONNX model
    logger.info("Validating ONNX model...")
    try:
        import onnx
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        logger.info("ONNX model validation passed!")

        # Print model info
        logger.info(f"Model inputs: {[i.name for i in onnx_model.graph.input]}")
        logger.info(f"Model outputs: {[o.name for o in onnx_model.graph.output]}")
    except Exception as e:
        logger.warning(f"ONNX validation warning: {e}")

    # Get file size
    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"Output size: {size_mb:.2f} MB")

    logger.info("=" * 60)
    logger.info("Export completed successfully!")
    logger.info(f"ONNX model saved to: {output_path}")
    logger.info("=" * 60)

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export YOLOv8 to ONNX")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to trained model (.pt)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output ONNX path")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Input image size")
    parser.add_argument("--batch", type=int, default=1,
                        help="Batch size")
    parser.add_argument("--half", action="store_true",
                        help="Export as FP16")
    parser.add_argument("--dynamic", action="store_true",
                        help="Dynamic input shapes")
    parser.add_argument("--simplify", action="store_true", default=True,
                        help="Simplify ONNX model")
    parser.add_argument("--opset", type=int, default=17,
                        help="ONNX opset version")

    args = parser.parse_args()

    export_onnx(
        model_path=args.model,
        output_path=args.output,
        imgsz=args.imgsz,
        batch=args.batch,
        half=args.half,
        dynamic=args.dynamic,
        simplify=args.simplify,
        opset=args.opset,
    )


if __name__ == "__main__":
    main()
