"""API routes."""

from src.api.routes.detect import router as detect_router
from src.api.routes.stream import router as stream_router
from src.api.routes.metrics import router as metrics_router

__all__ = ["detect_router", "stream_router", "metrics_router"]
