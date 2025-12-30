"""
YOLOv8 Postprocessing Functions

Decode YOLOv8 outputs and apply NMS for final detections.
"""

from typing import List, Tuple, Dict, Any
import numpy as np

# COCO class names
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
]


def decode_yolo_output(
    output: np.ndarray,
    conf_threshold: float = 0.25,
    num_classes: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Decode YOLOv8 output tensor.

    YOLOv8 output format: [batch, 84, num_detections]
    - 84 = 4 (bbox: cx, cy, w, h) + 80 (class scores)

    Args:
        output: Raw model output [batch, 84, num_detections]
        conf_threshold: Minimum confidence threshold
        num_classes: Number of classes

    Returns:
        Tuple of (boxes, scores, class_ids)
        - boxes: [N, 4] in format [x1, y1, x2, y2]
        - scores: [N] confidence scores
        - class_ids: [N] class indices
    """
    # Remove batch dimension if present
    if output.ndim == 3:
        output = output[0]  # [84, num_detections]

    # Transpose to [num_detections, 84]
    output = output.T

    # Split into boxes and class scores
    boxes_xywh = output[:, :4]  # [cx, cy, w, h]
    class_scores = output[:, 4:]  # [num_classes]

    # Get best class for each detection
    class_ids = np.argmax(class_scores, axis=1)
    scores = np.max(class_scores, axis=1)

    # Filter by confidence
    mask = scores >= conf_threshold
    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    # Convert from center format (cx, cy, w, h) to corner format (x1, y1, x2, y2)
    boxes = np.zeros_like(boxes_xywh)
    boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2  # x1
    boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2  # y1
    boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2  # x2
    boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2  # y2

    return boxes, scores, class_ids


def apply_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.45,
    max_detections: int = 100,
    class_agnostic: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply Non-Maximum Suppression (NMS).

    Args:
        boxes: [N, 4] boxes in format [x1, y1, x2, y2]
        scores: [N] confidence scores
        class_ids: [N] class indices
        iou_threshold: IoU threshold for NMS
        max_detections: Maximum number of detections to keep
        class_agnostic: If True, apply NMS across all classes

    Returns:
        Tuple of filtered (boxes, scores, class_ids)
    """
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])

    if class_agnostic:
        # Single NMS for all classes
        keep = _nms(boxes, scores, iou_threshold)
    else:
        # Per-class NMS
        keep = []
        unique_classes = np.unique(class_ids)

        for cls_id in unique_classes:
            cls_mask = class_ids == cls_id
            cls_boxes = boxes[cls_mask]
            cls_scores = scores[cls_mask]
            cls_indices = np.where(cls_mask)[0]

            cls_keep = _nms(cls_boxes, cls_scores, iou_threshold)
            keep.extend(cls_indices[cls_keep].tolist())

        keep = np.array(keep, dtype=np.int64)

    # Sort by score and limit detections
    if len(keep) > 0:
        sorted_indices = np.argsort(scores[keep])[::-1]
        keep = keep[sorted_indices[:max_detections]]

    return boxes[keep], scores[keep], class_ids[keep]


def _nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> np.ndarray:
    """
    Standard NMS implementation.

    Args:
        boxes: [N, 4] boxes
        scores: [N] scores
        iou_threshold: IoU threshold

    Returns:
        Array of indices to keep
    """
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)

    # Sort by score
    order = scores.argsort()[::-1]

    keep = []
    while len(order) > 0:
        idx = order[0]
        keep.append(idx)

        if len(order) == 1:
            break

        # Calculate IoU with remaining boxes
        current_box = boxes[idx]
        remaining_boxes = boxes[order[1:]]

        # Intersection
        x1 = np.maximum(current_box[0], remaining_boxes[:, 0])
        y1 = np.maximum(current_box[1], remaining_boxes[:, 1])
        x2 = np.minimum(current_box[2], remaining_boxes[:, 2])
        y2 = np.minimum(current_box[3], remaining_boxes[:, 3])

        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

        # Union
        area_current = (current_box[2] - current_box[0]) * (current_box[3] - current_box[1])
        area_remaining = (remaining_boxes[:, 2] - remaining_boxes[:, 0]) * \
                        (remaining_boxes[:, 3] - remaining_boxes[:, 1])
        union = area_current + area_remaining - intersection

        # IoU
        iou = intersection / (union + 1e-6)

        # Keep boxes with IoU below threshold
        mask = iou < iou_threshold
        order = order[1:][mask]

    return np.array(keep, dtype=np.int64)


def scale_boxes(
    boxes: np.ndarray,
    img_shape: Tuple[int, int],
    original_shape: Tuple[int, int],
    letterbox: bool = True,
) -> np.ndarray:
    """
    Scale boxes from model input size to original image size.

    Args:
        boxes: [N, 4] boxes in model input coordinates
        img_shape: Model input shape (height, width)
        original_shape: Original image shape (height, width)
        letterbox: If True, account for letterbox padding

    Returns:
        Scaled boxes in original image coordinates
    """
    if len(boxes) == 0:
        return boxes

    boxes = boxes.copy().astype(np.float32)

    img_h, img_w = img_shape
    orig_h, orig_w = original_shape

    if letterbox:
        # Calculate scale and padding used in letterbox
        scale = min(img_w / orig_w, img_h / orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        pad_w = (img_w - new_w) / 2
        pad_h = (img_h - new_h) / 2

        # Remove padding and scale back
        boxes[:, [0, 2]] -= pad_w
        boxes[:, [1, 3]] -= pad_h
        boxes[:, :4] /= scale
    else:
        # Simple scaling
        scale_w = orig_w / img_w
        scale_h = orig_h / img_h
        boxes[:, [0, 2]] *= scale_w
        boxes[:, [1, 3]] *= scale_h

    # Clip to image boundaries
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h)

    return boxes


def format_detections(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    class_names: List[str] = None,
) -> List[Dict[str, Any]]:
    """
    Format detections into list of dictionaries.

    Args:
        boxes: [N, 4] boxes
        scores: [N] scores
        class_ids: [N] class indices
        class_names: List of class names

    Returns:
        List of detection dictionaries
    """
    if class_names is None:
        class_names = COCO_CLASSES

    detections = []
    for i, (box, score, class_id) in enumerate(zip(boxes, scores, class_ids)):
        class_id = int(class_id)
        detections.append({
            "id": f"det_{i:04d}",
            "class_id": class_id,
            "class_name": class_names[class_id] if class_id < len(class_names) else f"class_{class_id}",
            "confidence": float(score),
            "bbox": {
                "x1": float(box[0]),
                "y1": float(box[1]),
                "x2": float(box[2]),
                "y2": float(box[3]),
            }
        })

    return detections
