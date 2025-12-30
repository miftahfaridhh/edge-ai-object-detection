"""
Metrics API Routes

Performance monitoring endpoints.
"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Depends

from src.api.schemas.detection import MetricsResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/metrics", tags=["metrics"])


def get_detection_engine():
    """Get the detection engine."""
    from src.api.main import detection_engine
    return detection_engine


@router.get(
    "",
    response_model=MetricsResponse,
    summary="Get performance metrics",
    description="Get current performance metrics including FPS and timing",
)
async def get_metrics(engine = Depends(get_detection_engine)):
    """Get current performance metrics."""
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Detection engine not initialized"
        )

    stats = engine.get_stats()

    return MetricsResponse(
        model=stats["model"],
        backend=stats["backend"],
        input_size=stats["input_size"],
        conf_threshold=stats["conf_threshold"],
        iou_threshold=stats["iou_threshold"],
        fps=stats["fps"],
        fps_history=stats["fps_history"],
        is_running=stats["is_running"],
    )


@router.post(
    "/benchmark",
    summary="Run benchmark",
    description="Run inference benchmark and return results",
)
async def run_benchmark(
    iterations: int = 100,
    engine = Depends(get_detection_engine),
):
    """
    Run inference benchmark.

    - **iterations**: Number of inference iterations
    """
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Detection engine not initialized"
        )

    results = engine.benchmark(iterations=iterations)

    return {
        "success": True,
        "iterations": results["iterations"],
        "avg_total_ms": results["avg_total_ms"],
        "avg_inference_ms": results["avg_inference_ms"],
        "min_total_ms": results["min_total_ms"],
        "max_total_ms": results["max_total_ms"],
        "fps": results["fps"],
    }


@router.get(
    "/health",
    summary="Health check",
    description="Check if the service is healthy",
)
async def health_check(engine = Depends(get_detection_engine)):
    """Health check endpoint."""
    status = "healthy" if engine is not None else "degraded"

    return {
        "status": status,
        "engine_initialized": engine is not None,
        "capture_running": engine.is_running if engine else False,
    }


@router.get(
    "/system",
    summary="System info",
    description="Get system information including GPU status",
)
async def system_info():
    """Get system information."""
    import platform
    import psutil

    info = {
        "platform": platform.system(),
        "platform_release": platform.release(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_count": psutil.cpu_count(),
        "cpu_percent": psutil.cpu_percent(),
        "memory_total_gb": psutil.virtual_memory().total / (1024**3),
        "memory_used_percent": psutil.virtual_memory().percent,
    }

    # Try to get GPU info
    try:
        import pynvml
        pynvml.nvmlInit()
        gpu_count = pynvml.nvmlDeviceGetCount()
        gpus = []

        for i in range(gpu_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)

            gpus.append({
                "index": i,
                "name": name.decode() if isinstance(name, bytes) else name,
                "memory_total_mb": memory.total / (1024**2),
                "memory_used_mb": memory.used / (1024**2),
                "memory_used_percent": memory.used / memory.total * 100,
                "temperature_c": temp,
                "gpu_utilization": utilization.gpu,
                "memory_utilization": utilization.memory,
            })

        info["gpus"] = gpus
        pynvml.nvmlShutdown()
    except Exception:
        # Try jtop for Jetson
        try:
            from jtop import jtop
            with jtop() as jetson:
                if jetson.ok():
                    info["jetson"] = {
                        "gpu_utilization": jetson.gpu.get("val", 0),
                        "temperature": jetson.temperature,
                        "power": jetson.power,
                    }
        except Exception:
            info["gpus"] = []

    return info
