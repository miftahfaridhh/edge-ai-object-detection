#!/usr/bin/env python3
"""
Evaluate YOLOv8 Model

Evaluate trained model on validation dataset and generate metrics.

Usage:
    python evaluate.py --model models/yolov8n_best.pt --data coco.yaml
"""

import argparse
import logging
from pathlib import Path
import sys
import json

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def evaluate(
    model_path: str,
    data: str = "coco.yaml",
    imgsz: int = 640,
    batch: int = 32,
    device: str = "0",
    conf: float = 0.001,
    iou: float = 0.6,
    save_json: bool = True,
    verbose: bool = True,
):
    """
    Evaluate YOLOv8 model on validation set.

    Args:
        model_path: Path to trained model
        data: Dataset YAML path
        imgsz: Input image size
        batch: Batch size
        device: CUDA device
        conf: Confidence threshold
        iou: IoU threshold for NMS
        save_json: Save results to JSON
        verbose: Verbose output
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    logger.info("=" * 60)
    logger.info("Model Evaluation Configuration")
    logger.info("=" * 60)
    logger.info(f"Model: {model_path}")
    logger.info(f"Dataset: {data}")
    logger.info(f"Image size: {imgsz}")
    logger.info(f"Batch size: {batch}")
    logger.info(f"Confidence threshold: {conf}")
    logger.info(f"IoU threshold: {iou}")
    logger.info("=" * 60)

    # Load model
    logger.info("Loading model...")
    model = YOLO(str(model_path))

    # Run validation
    logger.info("Running evaluation...")
    results = model.val(
        data=data,
        imgsz=imgsz,
        batch=batch,
        device=device,
        conf=conf,
        iou=iou,
        verbose=verbose,
    )

    # Extract metrics
    metrics = {
        "mAP50": float(results.box.map50),
        "mAP50-95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
        "fitness": float(results.fitness),
    }

    # Per-class metrics
    if hasattr(results.box, "ap_class_index"):
        class_metrics = {}
        for i, cls_idx in enumerate(results.box.ap_class_index):
            class_name = model.names[int(cls_idx)]
            class_metrics[class_name] = {
                "ap50": float(results.box.ap50[i]),
                "ap": float(results.box.ap[i]),
            }
        metrics["per_class"] = class_metrics

    # Print results
    logger.info("=" * 60)
    logger.info("Evaluation Results")
    logger.info("=" * 60)
    logger.info(f"mAP@0.5: {metrics['mAP50']:.4f}")
    logger.info(f"mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
    logger.info(f"Precision: {metrics['precision']:.4f}")
    logger.info(f"Recall: {metrics['recall']:.4f}")
    logger.info(f"Fitness: {metrics['fitness']:.4f}")
    logger.info("=" * 60)

    # Save results
    if save_json:
        output_dir = PROJECT_ROOT / "outputs"
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / "evaluation_results.json"

        with open(output_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Results saved to {output_path}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 model")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to trained model")
    parser.add_argument("--data", type=str, default="coco.yaml",
                        help="Dataset YAML path")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size")
    parser.add_argument("--batch", type=int, default=32,
                        help="Batch size")
    parser.add_argument("--device", type=str, default="0",
                        help="CUDA device")
    parser.add_argument("--conf", type=float, default=0.001,
                        help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.6,
                        help="IoU threshold")
    parser.add_argument("--no-save", action="store_true",
                        help="Don't save results to JSON")

    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        save_json=not args.no_save,
    )


if __name__ == "__main__":
    main()
