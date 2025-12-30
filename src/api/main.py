"""
Edge AI Object Detection API

FastAPI application for real-time object detection.
"""

import argparse
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse

from src.api.routes import detect_router, stream_router, metrics_router
from src.inference.detection_engine import DetectionEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global detection engine
detection_engine: Optional[DetectionEngine] = None

# Default model path
DEFAULT_MODEL_PATH = "models/yolov8n.onnx"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global detection_engine

    # Startup
    logger.info("Starting Edge AI Object Detection API...")

    # Initialize detection engine
    model_path = app.state.model_path if hasattr(app.state, "model_path") else DEFAULT_MODEL_PATH
    input_size = app.state.input_size if hasattr(app.state, "input_size") else 416

    if Path(model_path).exists():
        try:
            detection_engine = DetectionEngine(
                model_path=model_path,
                input_size=input_size,
            )
            logger.info(f"Detection engine initialized with {model_path}")
        except Exception as e:
            logger.error(f"Failed to initialize detection engine: {e}")
            detection_engine = None
    else:
        logger.warning(f"Model not found: {model_path}")
        logger.warning("API will start without detection engine")
        detection_engine = None

    yield

    # Shutdown
    logger.info("Shutting down...")
    if detection_engine is not None:
        detection_engine.stop_capture()


def create_app(
    model_path: str = DEFAULT_MODEL_PATH,
    input_size: int = 416,
) -> FastAPI:
    """
    Create FastAPI application.

    Args:
        model_path: Path to detection model
        input_size: Model input size

    Returns:
        FastAPI application instance
    """
    app = FastAPI(
        title="Edge AI Object Detection",
        description="Real-time object detection API using YOLOv8 with TensorRT optimization",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Store config in app state
    app.state.model_path = model_path
    app.state.input_size = input_size

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(detect_router)
    app.include_router(stream_router)
    app.include_router(metrics_router)

    # Static files for frontend
    static_dir = Path(__file__).parent.parent.parent / "frontend" / "dist"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # Root redirect to docs
    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse(url="/docs")

    # Health check
    @app.get("/health", tags=["health"])
    async def health():
        return {
            "status": "healthy",
            "engine_ready": detection_engine is not None,
        }

    return app


# Default app instance
app = create_app()


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    model_path: str = DEFAULT_MODEL_PATH,
    input_size: int = 416,
    source: Optional[str] = None,
    reload: bool = False,
):
    """
    Run the API server.

    Args:
        host: Server host
        port: Server port
        model_path: Path to model
        input_size: Model input size
        source: Video source to start immediately
        reload: Enable auto-reload
    """
    import uvicorn

    # Update app config
    app.state.model_path = model_path
    app.state.input_size = input_size

    logger.info(f"Starting server on {host}:{port}")
    logger.info(f"Model: {model_path}")
    logger.info(f"Input size: {input_size}")

    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=reload,
    )


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Edge AI Object Detection API")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Model path")
    parser.add_argument("--input-size", type=int, default=416, help="Model input size")
    parser.add_argument("--source", type=str, default=None, help="Video source")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")

    args = parser.parse_args()

    run_server(
        host=args.host,
        port=args.port,
        model_path=args.model,
        input_size=args.input_size,
        source=args.source,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
