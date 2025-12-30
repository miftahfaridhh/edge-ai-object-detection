"""
WebSocket Streaming Routes

Real-time video streaming with detection overlay.
"""

import asyncio
import logging
import json
from typing import Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query
import cv2
import numpy as np

logger = logging.getLogger(__name__)

router = APIRouter(tags=["streaming"])


class ConnectionManager:
    """Manage WebSocket connections."""

    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"Client connected. Total: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        logger.info(f"Client disconnected. Total: {len(self.active_connections)}")

    async def send_json(self, websocket: WebSocket, data: dict):
        await websocket.send_json(data)

    async def send_bytes(self, websocket: WebSocket, data: bytes):
        await websocket.send_bytes(data)

    async def broadcast_json(self, data: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(data)
            except Exception:
                pass

    async def broadcast_bytes(self, data: bytes):
        for connection in self.active_connections:
            try:
                await connection.send_bytes(data)
            except Exception:
                pass


manager = ConnectionManager()


def get_detection_engine():
    """Get the detection engine."""
    from src.api.main import detection_engine
    return detection_engine


@router.websocket("/ws/stream")
async def websocket_stream(
    websocket: WebSocket,
    source: str = Query("0", description="Video source"),
    width: int = Query(640, ge=320, le=1920),
    height: int = Query(480, ge=240, le=1080),
    fps: int = Query(30, ge=1, le=60),
    conf: float = Query(0.25, ge=0, le=1),
    iou: float = Query(0.45, ge=0, le=1),
    send_frames: bool = Query(True),
    quality: int = Query(80, ge=10, le=100),
):
    """
    WebSocket endpoint for real-time video stream with detections.

    Connect to this endpoint to receive:
    - Detection results as JSON messages
    - Frame data as binary messages (if send_frames=true)

    Query Parameters:
    - source: Camera index (0, 1) or video file path
    - width/height: Capture resolution
    - fps: Target FPS
    - conf: Confidence threshold
    - iou: IoU threshold for NMS
    - send_frames: Send frame binary data
    - quality: JPEG quality for frames
    """
    await manager.connect(websocket)

    engine = get_detection_engine()
    if engine is None:
        await websocket.send_json({
            "type": "error",
            "message": "Detection engine not initialized"
        })
        await websocket.close()
        return

    # Parse source
    try:
        source_int = int(source)
    except ValueError:
        source_int = source

    # Start capture if not running
    capture_started = False
    if not engine.is_running:
        try:
            engine.start_capture(
                source=source_int,
                width=width,
                height=height,
                fps=fps,
            )
            capture_started = True
        except Exception as e:
            await websocket.send_json({
                "type": "error",
                "message": f"Failed to start capture: {str(e)}"
            })
            await websocket.close()
            manager.disconnect(websocket)
            return

    # Update thresholds
    engine.conf_threshold = conf
    engine.iou_threshold = iou
    engine.detector.conf_threshold = conf
    engine.detector.iou_threshold = iou

    # Send initial config
    await websocket.send_json({
        "type": "config",
        "data": {
            "source": str(source),
            "width": width,
            "height": height,
            "fps": fps,
            "conf_threshold": conf,
            "iou_threshold": iou,
        }
    })

    try:
        # Stream detections
        async for result in engine.detect_stream(max_fps=fps):
            # Send detection results as JSON
            detection_msg = {
                "type": "detections",
                "frame_id": result["frame_id"],
                "timestamp": result["timestamp"],
                "detections": result["detections"],
                "metrics": result["metrics"],
            }
            await websocket.send_json(detection_msg)

            # Send frame as binary if enabled
            if send_frames and "frame" in result:
                await websocket.send_bytes(result["frame"])

            # Check for client messages (config updates, stop, etc.)
            try:
                # Non-blocking receive
                data = await asyncio.wait_for(
                    websocket.receive_json(),
                    timeout=0.001
                )

                if data.get("type") == "stop":
                    break
                elif data.get("type") == "config":
                    # Update config
                    if "conf_threshold" in data:
                        engine.detector.conf_threshold = data["conf_threshold"]
                    if "iou_threshold" in data:
                        engine.detector.iou_threshold = data["iou_threshold"]
            except asyncio.TimeoutError:
                pass

    except WebSocketDisconnect:
        logger.info("Client disconnected from stream")
    except Exception as e:
        logger.exception(f"Stream error: {e}")
        try:
            await websocket.send_json({
                "type": "error",
                "message": str(e)
            })
        except Exception:
            pass
    finally:
        manager.disconnect(websocket)

        # Stop capture if we started it and no more connections
        if capture_started and len(manager.active_connections) == 0:
            engine.stop_capture()


@router.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket):
    """
    WebSocket endpoint for image-by-image detection.

    Send images as binary data, receive detections as JSON.
    Useful for client-side video processing.
    """
    await manager.connect(websocket)

    engine = get_detection_engine()
    if engine is None:
        await websocket.send_json({
            "type": "error",
            "message": "Detection engine not initialized"
        })
        await websocket.close()
        return

    try:
        while True:
            # Receive image data
            data = await websocket.receive()

            if "bytes" in data:
                # Binary image data
                nparr = np.frombuffer(data["bytes"], np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if image is None:
                    await websocket.send_json({
                        "type": "error",
                        "message": "Failed to decode image"
                    })
                    continue

                # Run detection
                result = engine.detect_frame(image)

                # Send results
                await websocket.send_json({
                    "type": "detections",
                    "frame_id": result["frame_id"],
                    "timestamp": result["timestamp"],
                    "detections": result["detections"],
                    "metrics": result["metrics"],
                })

            elif "text" in data:
                # JSON message
                msg = json.loads(data["text"])
                if msg.get("type") == "config":
                    if "conf_threshold" in msg:
                        engine.detector.conf_threshold = msg["conf_threshold"]
                    if "iou_threshold" in msg:
                        engine.detector.iou_threshold = msg["iou_threshold"]
                    await websocket.send_json({"type": "config_updated"})

    except WebSocketDisconnect:
        logger.info("Client disconnected from detect endpoint")
    except Exception as e:
        logger.exception(f"Detection error: {e}")
    finally:
        manager.disconnect(websocket)


@router.get("/stream/mjpeg")
async def mjpeg_stream(
    source: str = Query("0"),
    width: int = Query(640),
    height: int = Query(480),
    fps: int = Query(15),
    quality: int = Query(70),
):
    """
    MJPEG stream endpoint for simple video display.

    This endpoint streams MJPEG video that can be displayed in an <img> tag.
    """
    from fastapi.responses import StreamingResponse

    engine = get_detection_engine()
    if engine is None:
        return {"error": "Detection engine not initialized"}

    # Parse source
    try:
        source_int = int(source)
    except ValueError:
        source_int = source

    # Start capture if not running
    if not engine.is_running:
        engine.start_capture(source=source_int, width=width, height=height, fps=fps)

    async def generate_frames():
        try:
            async for result in engine.detect_stream(max_fps=fps):
                if "frame" in result:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" +
                        result["frame"] +
                        b"\r\n"
                    )
        finally:
            if len(manager.active_connections) == 0:
                engine.stop_capture()

    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )
