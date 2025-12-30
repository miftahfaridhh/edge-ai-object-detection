#!/usr/bin/env python3
"""
YOLOv8 Training Script

Train YOLOv8 model on COCO or custom dataset.

Usage:
    python train.py --model yolov8n.pt --data coco.yaml --epochs 100
    python train.py --config configs/yolov8n.yaml
    python train.py --resume
"""

import argparse
import logging
from pathlib import Path
import sys
import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load training configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def train(
    model: str = "yolov8n.pt",
    data: str = "coco.yaml",
    epochs: int = 100,
    batch: int = 16,
    imgsz: int = 640,
    device: str = "0",
    project: str = "runs/detect",
    name: str = "train",
    resume: bool = False,
    config: str = None,
    **kwargs
):
    """
    Train YOLOv8 model.

    Args:
        model: Path to model or model name (yolov8n.pt, yolov8s.pt, etc.)
        data: Path to dataset YAML file
        epochs: Number of training epochs
        batch: Batch size
        imgsz: Input image size
        device: CUDA device (0, 1, 2, ...) or 'cpu'
        project: Project directory for saving results
        name: Experiment name
        resume: Resume training from last checkpoint
        config: Path to config YAML file (overrides other args)
        **kwargs: Additional training arguments
    """
    # Load config if provided
    if config:
        logger.info(f"Loading config from {config}")
        cfg = load_config(config)
        model = cfg.get("model", model)
        data = cfg.get("data", data)
        epochs = cfg.get("epochs", epochs)
        batch = cfg.get("batch", batch)
        imgsz = cfg.get("imgsz", imgsz)
        device = cfg.get("device", device)
        project = cfg.get("project", project)
        name = cfg.get("name", name)
        # Merge remaining config
        kwargs.update({k: v for k, v in cfg.items() if k not in [
            "model", "data", "epochs", "batch", "imgsz", "device", "project", "name"
        ]})

    logger.info("=" * 60)
    logger.info("YOLOv8 Training Configuration")
    logger.info("=" * 60)
    logger.info(f"Model: {model}")
    logger.info(f"Dataset: {data}")
    logger.info(f"Epochs: {epochs}")
    logger.info(f"Batch size: {batch}")
    logger.info(f"Image size: {imgsz}")
    logger.info(f"Device: {device}")
    logger.info(f"Output: {project}/{name}")
    logger.info("=" * 60)

    # Initialize model
    if resume:
        # Find last checkpoint
        last_path = Path(project) / name / "weights" / "last.pt"
        if last_path.exists():
            logger.info(f"Resuming from {last_path}")
            yolo = YOLO(str(last_path))
        else:
            logger.error(f"No checkpoint found at {last_path}")
            return None
    else:
        logger.info(f"Loading model: {model}")
        yolo = YOLO(model)

    # Train
    logger.info("Starting training...")
    results = yolo.train(
        data=data,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        project=project,
        name=name,
        exist_ok=True,
        **kwargs
    )

    # Save best model to models directory
    best_path = Path(project) / name / "weights" / "best.pt"
    if best_path.exists():
        output_dir = PROJECT_ROOT / "models"
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / "yolov8n_best.pt"

        import shutil
        shutil.copy(best_path, output_path)
        logger.info(f"Best model saved to {output_path}")

    logger.info("Training completed!")
    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 model")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                        help="Model path or name")
    parser.add_argument("--data", type=str, default="coco.yaml",
                        help="Dataset YAML path")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of epochs")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Input image size")
    parser.add_argument("--device", type=str, default="0",
                        help="CUDA device")
    parser.add_argument("--project", type=str, default="runs/detect",
                        help="Project directory")
    parser.add_argument("--name", type=str, default="train",
                        help="Experiment name")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training")
    parser.add_argument("--config", type=str, default=None,
                        help="Config YAML path")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of data loading workers")
    parser.add_argument("--cache", action="store_true",
                        help="Cache images for faster training")
    parser.add_argument("--amp", action="store_true", default=True,
                        help="Use automatic mixed precision")

    args = parser.parse_args()

    train(
        model=args.model,
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        resume=args.resume,
        config=args.config,
        workers=args.workers,
        cache=args.cache,
        amp=args.amp,
    )


if __name__ == "__main__":
    main()
