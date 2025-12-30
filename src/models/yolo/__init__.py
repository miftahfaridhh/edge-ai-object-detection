"""YOLOv8 detection module."""

from src.models.yolo.detector import YOLOv8Detector
from src.models.yolo.postprocess import (
    decode_yolo_output,
    apply_nms,
    scale_boxes,
    COCO_CLASSES,
)

__all__ = [
    "YOLOv8Detector",
    "decode_yolo_output",
    "apply_nms",
    "scale_boxes",
    "COCO_CLASSES",
]
