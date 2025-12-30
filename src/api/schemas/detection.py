"""
Detection API Schemas

Pydantic models for API request/response validation.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Bounding box coordinates."""
    x1: float = Field(..., description="Left x coordinate")
    y1: float = Field(..., description="Top y coordinate")
    x2: float = Field(..., description="Right x coordinate")
    y2: float = Field(..., description="Bottom y coordinate")


class Detection(BaseModel):
    """Single detection result."""
    id: str = Field(..., description="Detection ID")
    class_id: int = Field(..., description="Class index")
    class_name: str = Field(..., description="Class name")
    confidence: float = Field(..., ge=0, le=1, description="Confidence score")
    bbox: BoundingBox = Field(..., description="Bounding box")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")


class DetectionRequest(BaseModel):
    """Request for single image detection."""
    conf_threshold: Optional[float] = Field(
        default=0.25,
        ge=0, le=1,
        description="Confidence threshold"
    )
    iou_threshold: Optional[float] = Field(
        default=0.45,
        ge=0, le=1,
        description="IoU threshold for NMS"
    )
    classes: Optional[List[str]] = Field(
        default=None,
        description="Filter by class names"
    )
    max_detections: Optional[int] = Field(
        default=100,
        ge=1, le=1000,
        description="Maximum detections"
    )


class DetectionMetrics(BaseModel):
    """Detection timing metrics."""
    fps: float = Field(..., description="Current FPS")
    preprocess_ms: float = Field(..., description="Preprocess time in ms")
    inference_ms: float = Field(..., description="Inference time in ms")
    postprocess_ms: float = Field(..., description="Postprocess time in ms")
    total_ms: float = Field(..., description="Total time in ms")


class DetectionResponse(BaseModel):
    """Detection response."""
    success: bool = Field(default=True)
    frame_id: Optional[int] = Field(default=None, description="Frame ID")
    timestamp: float = Field(..., description="Timestamp in milliseconds")
    detections: List[Detection] = Field(default_factory=list)
    detection_count: int = Field(..., description="Number of detections")
    metrics: Optional[DetectionMetrics] = Field(default=None)

    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "frame_id": 1,
                "timestamp": 1703500000000,
                "detections": [
                    {
                        "id": "det_0001",
                        "class_id": 0,
                        "class_name": "person",
                        "confidence": 0.92,
                        "bbox": {"x1": 100, "y1": 50, "x2": 300, "y2": 400}
                    }
                ],
                "detection_count": 1,
                "metrics": {
                    "fps": 24.5,
                    "preprocess_ms": 5.2,
                    "inference_ms": 35.1,
                    "postprocess_ms": 2.8,
                    "total_ms": 43.1
                }
            }
        }


class StreamConfig(BaseModel):
    """WebSocket stream configuration."""
    source: Optional[str] = Field(
        default="0",
        description="Video source (camera index, file path, or RTSP URL)"
    )
    width: int = Field(default=640, ge=320, le=1920)
    height: int = Field(default=480, ge=240, le=1080)
    fps: int = Field(default=30, ge=1, le=60)
    conf_threshold: float = Field(default=0.25, ge=0, le=1)
    iou_threshold: float = Field(default=0.45, ge=0, le=1)
    classes: Optional[List[str]] = Field(default=None)
    send_frames: bool = Field(default=True, description="Send frame data")
    frame_quality: int = Field(default=80, ge=10, le=100)


class MetricsResponse(BaseModel):
    """Performance metrics response."""
    model: str = Field(..., description="Model path")
    backend: str = Field(..., description="Inference backend")
    input_size: int = Field(..., description="Model input size")
    conf_threshold: float = Field(...)
    iou_threshold: float = Field(...)
    fps: float = Field(..., description="Current FPS")
    fps_history: List[float] = Field(default_factory=list)
    is_running: bool = Field(..., description="Is stream running")


class ClassInfo(BaseModel):
    """Class information."""
    id: int
    name: str


class ClassesResponse(BaseModel):
    """Available classes response."""
    count: int
    classes: List[ClassInfo]
