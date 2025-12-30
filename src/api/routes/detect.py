"""
Detection API Routes

Endpoints for single image and batch detection.
"""

import logging
from typing import List, Optional
import time

from fastapi import APIRouter, File, UploadFile, HTTPException, Depends, Query
import numpy as np
import cv2

from src.api.schemas.detection import (
    Detection,
    DetectionRequest,
    DetectionResponse,
    DetectionMetrics,
    BoundingBox,
    ClassInfo,
    ClassesResponse,
)
from src.models.yolo import COCO_CLASSES

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/detect", tags=["detection"])


def get_detection_engine():
    """Dependency to get the detection engine."""
    from src.api.main import detection_engine
    if detection_engine is None:
        raise HTTPException(
            status_code=503,
            detail="Detection engine not initialized"
        )
    return detection_engine


@router.post(
    "",
    response_model=DetectionResponse,
    summary="Detect objects in image",
    description="Upload an image and get object detections",
)
async def detect_image(
    file: UploadFile = File(..., description="Image file (JPEG, PNG)"),
    conf_threshold: float = Query(0.25, ge=0, le=1, description="Confidence threshold"),
    iou_threshold: float = Query(0.45, ge=0, le=1, description="IoU threshold"),
    classes: Optional[str] = Query(None, description="Comma-separated class names to filter"),
    engine = Depends(get_detection_engine),
):
    """
    Detect objects in uploaded image.

    - **file**: Image file (JPEG, PNG, WebP)
    - **conf_threshold**: Minimum confidence score (0-1)
    - **iou_threshold**: IoU threshold for NMS (0-1)
    - **classes**: Filter by class names (comma-separated)
    """
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}"
        )

    # Read image
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError("Failed to decode image")
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read image: {str(e)}"
        )

    # Parse class filter
    class_filter = None
    if classes:
        class_filter = [c.strip() for c in classes.split(",")]
        engine.class_filter = class_filter

    # Update thresholds
    engine.conf_threshold = conf_threshold
    engine.iou_threshold = iou_threshold
    engine.detector.conf_threshold = conf_threshold
    engine.detector.iou_threshold = iou_threshold

    # Run detection
    try:
        result = engine.detect_frame(image)
    except Exception as e:
        logger.exception("Detection failed")
        raise HTTPException(
            status_code=500,
            detail=f"Detection failed: {str(e)}"
        )

    # Build response
    detections = [
        Detection(
            id=det["id"],
            class_id=det["class_id"],
            class_name=det["class_name"],
            confidence=det["confidence"],
            bbox=BoundingBox(**det["bbox"]),
        )
        for det in result["detections"]
    ]

    return DetectionResponse(
        success=True,
        frame_id=result.get("frame_id"),
        timestamp=result["timestamp"],
        detections=detections,
        detection_count=len(detections),
        metrics=DetectionMetrics(**result["metrics"]),
    )


@router.post(
    "/batch",
    response_model=List[DetectionResponse],
    summary="Batch detect objects",
    description="Upload multiple images for batch detection",
)
async def detect_batch(
    files: List[UploadFile] = File(..., description="Image files"),
    conf_threshold: float = Query(0.25, ge=0, le=1),
    iou_threshold: float = Query(0.45, ge=0, le=1),
    engine = Depends(get_detection_engine),
):
    """
    Detect objects in multiple images.

    - **files**: List of image files
    """
    if len(files) > 10:
        raise HTTPException(
            status_code=400,
            detail="Maximum 10 images per batch"
        )

    # Update thresholds
    engine.detector.conf_threshold = conf_threshold
    engine.detector.iou_threshold = iou_threshold

    responses = []
    for file in files:
        try:
            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if image is None:
                raise ValueError("Failed to decode image")

            result = engine.detect_frame(image)

            detections = [
                Detection(
                    id=det["id"],
                    class_id=det["class_id"],
                    class_name=det["class_name"],
                    confidence=det["confidence"],
                    bbox=BoundingBox(**det["bbox"]),
                )
                for det in result["detections"]
            ]

            responses.append(DetectionResponse(
                success=True,
                frame_id=result.get("frame_id"),
                timestamp=result["timestamp"],
                detections=detections,
                detection_count=len(detections),
                metrics=DetectionMetrics(**result["metrics"]),
            ))
        except Exception as e:
            logger.warning(f"Failed to process {file.filename}: {e}")
            responses.append(DetectionResponse(
                success=False,
                timestamp=time.time() * 1000,
                detections=[],
                detection_count=0,
            ))

    return responses


@router.get(
    "/classes",
    response_model=ClassesResponse,
    summary="Get available classes",
    description="Get list of detectable object classes",
)
async def get_classes():
    """Get list of available detection classes."""
    classes = [
        ClassInfo(id=i, name=name)
        for i, name in enumerate(COCO_CLASSES)
    ]
    return ClassesResponse(count=len(classes), classes=classes)


@router.post(
    "/url",
    response_model=DetectionResponse,
    summary="Detect from URL",
    description="Detect objects in image from URL",
)
async def detect_from_url(
    url: str = Query(..., description="Image URL"),
    conf_threshold: float = Query(0.25, ge=0, le=1),
    iou_threshold: float = Query(0.45, ge=0, le=1),
    engine = Depends(get_detection_engine),
):
    """
    Detect objects in image from URL.

    - **url**: URL of the image
    """
    import httpx

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(url, timeout=10.0)
            response.raise_for_status()

            nparr = np.frombuffer(response.content, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if image is None:
                raise ValueError("Failed to decode image from URL")
    except httpx.HTTPError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to fetch image: {str(e)}"
        )

    # Update thresholds
    engine.detector.conf_threshold = conf_threshold
    engine.detector.iou_threshold = iou_threshold

    # Run detection
    result = engine.detect_frame(image)

    detections = [
        Detection(
            id=det["id"],
            class_id=det["class_id"],
            class_name=det["class_name"],
            confidence=det["confidence"],
            bbox=BoundingBox(**det["bbox"]),
        )
        for det in result["detections"]
    ]

    return DetectionResponse(
        success=True,
        timestamp=result["timestamp"],
        detections=detections,
        detection_count=len(detections),
        metrics=DetectionMetrics(**result["metrics"]),
    )
