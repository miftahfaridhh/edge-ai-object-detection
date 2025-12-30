"""API schemas."""

from src.api.schemas.detection import (
    BoundingBox,
    Detection,
    DetectionRequest,
    DetectionResponse,
    StreamConfig,
    MetricsResponse,
)

__all__ = [
    "BoundingBox",
    "Detection",
    "DetectionRequest",
    "DetectionResponse",
    "StreamConfig",
    "MetricsResponse",
]
