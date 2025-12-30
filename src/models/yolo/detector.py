"""
YOLOv8 TensorRT Detector

High-performance YOLOv8 detector using TensorRT for Jetson deployment.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
import time

import cv2
import numpy as np

from src.models.yolo.postprocess import (
    decode_yolo_output,
    apply_nms,
    scale_boxes,
    format_detections,
    COCO_CLASSES,
)

logger = logging.getLogger(__name__)


class YOLOv8Detector:
    """
    YOLOv8 object detector with TensorRT backend.

    Supports both TensorRT engine and ONNX runtime for flexibility.

    Example:
        >>> detector = YOLOv8Detector("yolov8n.engine", input_size=416)
        >>> detections = detector.detect(image)
        >>> for det in detections:
        ...     print(f"{det['class_name']}: {det['confidence']:.2f}")
    """

    def __init__(
        self,
        model_path: str,
        input_size: int = 416,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
        class_names: List[str] = None,
        device: int = 0,
    ):
        """
        Initialize YOLOv8 detector.

        Args:
            model_path: Path to TensorRT engine (.engine) or ONNX model (.onnx)
            input_size: Model input size (assumes square input)
            conf_threshold: Confidence threshold for detection
            iou_threshold: IoU threshold for NMS
            max_detections: Maximum number of detections
            class_names: List of class names (default: COCO classes)
            device: CUDA device index
        """
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.class_names = class_names or COCO_CLASSES
        self.device = device

        # Backend type
        self.backend = None
        self.engine = None
        self.context = None
        self.session = None

        # Input/output info
        self.input_name = None
        self.output_name = None
        self.input_shape = None

        # Performance tracking
        self.preprocess_time = 0
        self.inference_time = 0
        self.postprocess_time = 0

        # Initialize backend
        self._initialize_backend()

    def _initialize_backend(self):
        """Initialize inference backend based on model file extension."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        suffix = self.model_path.suffix.lower()

        if suffix == ".engine":
            self._init_tensorrt()
        elif suffix == ".onnx":
            self._init_onnx()
        else:
            raise ValueError(f"Unsupported model format: {suffix}")

    def _init_tensorrt(self):
        """Initialize TensorRT engine."""
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
        except ImportError as e:
            raise ImportError(
                "TensorRT/PyCUDA not installed. Install with: pip install tensorrt pycuda"
            ) from e

        self.backend = "tensorrt"
        logger.info(f"Initializing TensorRT engine from {self.model_path}")

        # Create TensorRT runtime
        trt_logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(trt_logger)

        # Load engine
        with open(self.model_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())

        if self.engine is None:
            raise RuntimeError("Failed to load TensorRT engine")

        self.context = self.engine.create_execution_context()

        # Get input/output info
        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(1)

        input_shape = self.engine.get_tensor_shape(self.input_name)
        self.input_shape = tuple(input_shape)

        logger.info(f"TensorRT engine loaded: input={self.input_shape}")

        # Allocate CUDA buffers
        self._allocate_buffers()

    def _allocate_buffers(self):
        """Allocate CUDA buffers for TensorRT inference."""
        import pycuda.driver as cuda

        self.buffers = {}
        self.bindings = []

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = self.engine.get_tensor_dtype(name)
            shape = self.engine.get_tensor_shape(name)

            # Convert TensorRT dtype to numpy dtype
            if dtype == trt.DataType.FLOAT:
                np_dtype = np.float32
            elif dtype == trt.DataType.HALF:
                np_dtype = np.float16
            elif dtype == trt.DataType.INT32:
                np_dtype = np.int32
            else:
                np_dtype = np.float32

            # Allocate host and device memory
            size = int(np.prod(shape))
            host_mem = cuda.pagelocked_empty(size, np_dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)

            self.buffers[name] = {
                "host": host_mem,
                "device": device_mem,
                "shape": shape,
                "dtype": np_dtype,
            }

            self.bindings.append(int(device_mem))

        # Create CUDA stream
        self.stream = cuda.Stream()

    def _init_onnx(self):
        """Initialize ONNX Runtime session."""
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ImportError(
                "ONNX Runtime not installed. Install with: pip install onnxruntime-gpu"
            ) from e

        self.backend = "onnx"
        logger.info(f"Initializing ONNX Runtime from {self.model_path}")

        # Create session with GPU provider
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=providers
        )

        # Get input/output info
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape

        logger.info(f"ONNX Runtime loaded: input={self.input_shape}")

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for inference.

        Applies letterbox resizing and normalization.

        Args:
            image: Input image (BGR, HWC format)

        Returns:
            Preprocessed image tensor (NCHW format, normalized)
        """
        start = time.perf_counter()

        # Original shape for scaling back
        self.original_shape = image.shape[:2]

        # Letterbox resize
        img, self.ratio, self.pad = self._letterbox(
            image,
            new_shape=(self.input_size, self.input_size),
        )

        # BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # HWC to CHW
        img = img.transpose(2, 0, 1)

        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0

        # Add batch dimension
        img = np.expand_dims(img, axis=0)

        # Ensure contiguous
        img = np.ascontiguousarray(img)

        self.preprocess_time = (time.perf_counter() - start) * 1000
        return img

    def _letterbox(
        self,
        image: np.ndarray,
        new_shape: Tuple[int, int] = (416, 416),
        color: Tuple[int, int, int] = (114, 114, 114),
    ) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        """
        Resize image with letterbox (maintain aspect ratio).

        Args:
            image: Input image
            new_shape: Target shape (height, width)
            color: Padding color

        Returns:
            Tuple of (resized image, ratio, padding)
        """
        shape = image.shape[:2]  # current shape [height, width]

        # Scale ratio
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

        # Compute new unpadded dimensions
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))

        # Compute padding
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        dw /= 2
        dh /= 2

        # Resize
        if shape[::-1] != new_unpad:
            image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

        # Add border
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        image = cv2.copyMakeBorder(
            image, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=color
        )

        return image, r, (dw, dh)

    def infer(self, input_tensor: np.ndarray) -> np.ndarray:
        """
        Run inference on preprocessed input.

        Args:
            input_tensor: Preprocessed input (NCHW format)

        Returns:
            Raw model output
        """
        start = time.perf_counter()

        if self.backend == "tensorrt":
            output = self._infer_tensorrt(input_tensor)
        else:
            output = self._infer_onnx(input_tensor)

        self.inference_time = (time.perf_counter() - start) * 1000
        return output

    def _infer_tensorrt(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run TensorRT inference."""
        import pycuda.driver as cuda

        # Copy input to device
        input_buf = self.buffers[self.input_name]
        np.copyto(input_buf["host"], input_tensor.ravel())
        cuda.memcpy_htod_async(input_buf["device"], input_buf["host"], self.stream)

        # Set tensor addresses
        self.context.set_tensor_address(self.input_name, int(input_buf["device"]))
        output_buf = self.buffers[self.output_name]
        self.context.set_tensor_address(self.output_name, int(output_buf["device"]))

        # Run inference
        self.context.execute_async_v3(stream_handle=self.stream.handle)

        # Copy output to host
        cuda.memcpy_dtoh_async(output_buf["host"], output_buf["device"], self.stream)
        self.stream.synchronize()

        # Reshape output
        output = output_buf["host"].reshape(output_buf["shape"])
        return output

    def _infer_onnx(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run ONNX Runtime inference."""
        outputs = self.session.run(
            [self.output_name],
            {self.input_name: input_tensor}
        )
        return outputs[0]

    def postprocess(
        self,
        output: np.ndarray,
        original_shape: Tuple[int, int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Postprocess model output.

        Args:
            output: Raw model output
            original_shape: Original image shape (height, width)

        Returns:
            List of detection dictionaries
        """
        start = time.perf_counter()

        if original_shape is None:
            original_shape = self.original_shape

        # Decode YOLO output
        boxes, scores, class_ids = decode_yolo_output(
            output,
            conf_threshold=self.conf_threshold,
        )

        # Apply NMS
        boxes, scores, class_ids = apply_nms(
            boxes, scores, class_ids,
            iou_threshold=self.iou_threshold,
            max_detections=self.max_detections,
        )

        # Scale boxes to original image size
        boxes = scale_boxes(
            boxes,
            img_shape=(self.input_size, self.input_size),
            original_shape=original_shape,
        )

        # Format detections
        detections = format_detections(
            boxes, scores, class_ids,
            class_names=self.class_names,
        )

        self.postprocess_time = (time.perf_counter() - start) * 1000
        return detections

    def detect(
        self,
        image: np.ndarray,
        conf_threshold: float = None,
        iou_threshold: float = None,
    ) -> List[Dict[str, Any]]:
        """
        Detect objects in image (full pipeline).

        Args:
            image: Input image (BGR format)
            conf_threshold: Override confidence threshold
            iou_threshold: Override IoU threshold

        Returns:
            List of detection dictionaries
        """
        # Override thresholds if provided
        if conf_threshold is not None:
            self.conf_threshold = conf_threshold
        if iou_threshold is not None:
            self.iou_threshold = iou_threshold

        # Preprocess
        input_tensor = self.preprocess(image)

        # Inference
        output = self.infer(input_tensor)

        # Postprocess
        detections = self.postprocess(output)

        return detections

    def get_timing(self) -> Dict[str, float]:
        """Get timing breakdown in milliseconds."""
        return {
            "preprocess": self.preprocess_time,
            "inference": self.inference_time,
            "postprocess": self.postprocess_time,
            "total": self.preprocess_time + self.inference_time + self.postprocess_time,
        }

    def benchmark(self, iterations: int = 100, warmup: int = 10) -> Dict[str, float]:
        """
        Run inference benchmark.

        Args:
            iterations: Number of iterations
            warmup: Warmup iterations

        Returns:
            Benchmark results
        """
        # Create dummy input
        dummy_image = np.random.randint(
            0, 255,
            (480, 640, 3),
            dtype=np.uint8
        )

        # Warmup
        logger.info(f"Warming up ({warmup} iterations)...")
        for _ in range(warmup):
            self.detect(dummy_image)

        # Benchmark
        logger.info(f"Running benchmark ({iterations} iterations)...")
        times = []
        for _ in range(iterations):
            self.detect(dummy_image)
            times.append(self.get_timing())

        # Calculate statistics
        total_times = [t["total"] for t in times]
        inference_times = [t["inference"] for t in times]

        results = {
            "iterations": iterations,
            "avg_total_ms": np.mean(total_times),
            "avg_inference_ms": np.mean(inference_times),
            "min_total_ms": np.min(total_times),
            "max_total_ms": np.max(total_times),
            "fps": 1000 / np.mean(total_times),
        }

        logger.info("=" * 50)
        logger.info("Benchmark Results")
        logger.info("=" * 50)
        logger.info(f"Average total: {results['avg_total_ms']:.2f} ms")
        logger.info(f"Average inference: {results['avg_inference_ms']:.2f} ms")
        logger.info(f"FPS: {results['fps']:.1f}")
        logger.info("=" * 50)

        return results

    def __del__(self):
        """Cleanup resources."""
        if self.backend == "tensorrt":
            if hasattr(self, "buffers"):
                for buf in self.buffers.values():
                    buf["device"].free()
