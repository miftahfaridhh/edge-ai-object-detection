"""
Detection Engine

Main detection pipeline combining video capture, inference, and streaming.
"""

import asyncio
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable, AsyncGenerator
import time

import cv2
import numpy as np

from src.models.yolo import YOLOv8Detector, COCO_CLASSES

logger = logging.getLogger(__name__)


class DetectionEngine:
    """
    Real-time object detection engine.

    Combines video capture, YOLOv8 inference, and result streaming.

    Example:
        >>> engine = DetectionEngine("yolov8n.engine")
        >>> engine.start_capture(source=0)
        >>>
        >>> async for result in engine.detect_stream():
        ...     print(f"FPS: {result['metrics']['fps']:.1f}")
        ...     for det in result['detections']:
        ...         print(f"  {det['class_name']}: {det['confidence']:.2f}")
    """

    def __init__(
        self,
        model_path: str,
        input_size: int = 416,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        class_filter: List[str] = None,
    ):
        """
        Initialize detection engine.

        Args:
            model_path: Path to model file (.engine or .onnx)
            input_size: Model input size
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS
            class_filter: List of class names to detect (None = all)
        """
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.class_filter = class_filter

        # Initialize detector
        self.detector = YOLOv8Detector(
            model_path=str(model_path),
            input_size=input_size,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )

        # Video capture
        self.capture = None
        self.is_running = False

        # Metrics
        self.frame_count = 0
        self.fps = 0.0
        self.last_time = time.time()
        self.fps_history = []

        logger.info(f"Detection engine initialized with {model_path}")

    def start_capture(
        self,
        source: int | str = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ):
        """
        Start video capture.

        Args:
            source: Camera index, video file path, or RTSP URL
            width: Capture width
            height: Capture height
            fps: Target FPS
        """
        if self.capture is not None:
            self.stop_capture()

        logger.info(f"Starting capture from source: {source}")

        # Handle different source types
        if isinstance(source, int):
            # USB camera
            self.capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.capture.set(cv2.CAP_PROP_FPS, fps)
        elif source.startswith("rtsp://") or source.startswith("http://"):
            # RTSP/HTTP stream
            self.capture = cv2.VideoCapture(source)
        else:
            # Video file
            self.capture = cv2.VideoCapture(source)

        if not self.capture.isOpened():
            raise RuntimeError(f"Failed to open video source: {source}")

        # Get actual capture properties
        actual_width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.capture.get(cv2.CAP_PROP_FPS)

        logger.info(f"Capture started: {actual_width}x{actual_height} @ {actual_fps:.1f} FPS")
        self.is_running = True

    def stop_capture(self):
        """Stop video capture."""
        self.is_running = False
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        logger.info("Capture stopped")

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Read a frame from the capture.

        Returns:
            Frame image or None if failed
        """
        if self.capture is None or not self.capture.isOpened():
            return None

        ret, frame = self.capture.read()
        if not ret:
            return None

        return frame

    def detect_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Run detection on a single frame.

        Args:
            frame: Input frame (BGR format)

        Returns:
            Detection result dictionary
        """
        # Run detection
        detections = self.detector.detect(frame)

        # Filter by class if specified
        if self.class_filter:
            detections = [
                d for d in detections
                if d["class_name"] in self.class_filter
            ]

        # Update FPS
        self._update_fps()

        # Get timing
        timing = self.detector.get_timing()

        return {
            "frame_id": self.frame_count,
            "timestamp": time.time() * 1000,  # milliseconds
            "detections": detections,
            "metrics": {
                "fps": self.fps,
                "preprocess_ms": timing["preprocess"],
                "inference_ms": timing["inference"],
                "postprocess_ms": timing["postprocess"],
                "total_ms": timing["total"],
            }
        }

    def _update_fps(self):
        """Update FPS calculation."""
        self.frame_count += 1
        current_time = time.time()
        elapsed = current_time - self.last_time

        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.fps_history.append(self.fps)
            if len(self.fps_history) > 60:
                self.fps_history.pop(0)
            self.frame_count = 0
            self.last_time = current_time

    async def detect_stream(
        self,
        max_fps: int = 30,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Async generator for continuous detection.

        Args:
            max_fps: Maximum processing FPS

        Yields:
            Detection results with frame data
        """
        min_interval = 1.0 / max_fps

        while self.is_running:
            start_time = time.time()

            # Read frame
            frame = self.read_frame()
            if frame is None:
                await asyncio.sleep(0.01)
                continue

            # Detect
            result = self.detect_frame(frame)

            # Add frame to result (encoded as JPEG for streaming)
            _, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            result["frame"] = encoded.tobytes()

            yield result

            # Throttle to max FPS
            elapsed = time.time() - start_time
            if elapsed < min_interval:
                await asyncio.sleep(min_interval - elapsed)

    def detect_image(self, image: np.ndarray | str | bytes) -> Dict[str, Any]:
        """
        Detect objects in a single image.

        Args:
            image: Image as numpy array, file path, or bytes

        Returns:
            Detection result dictionary
        """
        # Handle different input types
        if isinstance(image, str):
            frame = cv2.imread(image)
            if frame is None:
                raise ValueError(f"Failed to load image: {image}")
        elif isinstance(image, bytes):
            nparr = np.frombuffer(image, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Failed to decode image bytes")
        else:
            frame = image

        return self.detect_frame(frame)

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        show_labels: bool = True,
        show_conf: bool = True,
        line_width: int = 2,
    ) -> np.ndarray:
        """
        Draw detection boxes on frame.

        Args:
            frame: Input frame
            detections: List of detections
            show_labels: Show class labels
            show_conf: Show confidence scores
            line_width: Box line width

        Returns:
            Frame with drawn detections
        """
        frame = frame.copy()

        # Color palette
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
        ]

        for det in detections:
            bbox = det["bbox"]
            x1, y1 = int(bbox["x1"]), int(bbox["y1"])
            x2, y2 = int(bbox["x2"]), int(bbox["y2"])

            # Get color based on class ID
            color = colors[det["class_id"] % len(colors)]

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, line_width)

            # Draw label
            if show_labels:
                label = det["class_name"]
                if show_conf:
                    label = f"{label} {det['confidence']:.2f}"

                # Label background
                (tw, th), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(
                    frame, (x1, y1 - th - 4), (x1 + tw + 4, y1),
                    color, -1
                )

                # Label text
                cv2.putText(
                    frame, label, (x1 + 2, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
                )

        return frame

    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics."""
        return {
            "model": str(self.model_path),
            "input_size": self.input_size,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "fps": self.fps,
            "fps_history": self.fps_history[-10:],
            "is_running": self.is_running,
            "backend": self.detector.backend,
        }

    def benchmark(self, iterations: int = 100) -> Dict[str, float]:
        """Run inference benchmark."""
        return self.detector.benchmark(iterations)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_capture()
