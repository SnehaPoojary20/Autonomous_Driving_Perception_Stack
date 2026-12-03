import base64
import json
import logging
import os
import threading
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from .pipeline.perception import Perception

logger = logging.getLogger("perception")

BASE_DIR = Path(__file__).resolve().parents[1]
BENCHMARK_FILE = BASE_DIR / "results" / "benchmark.json"
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
ORIGINS = [
    o.strip()
    for o in os.getenv(
        "FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if o.strip()
]

app = FastAPI(title="Perception Stack API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_pipeline: Perception | None = None
_pipeline_lock = threading.Lock()


def _weights_path() -> str:
    weights = os.getenv("YOLO_WEIGHTS", "yolov8n.pt")
    candidate = BASE_DIR / weights
    return str(candidate) if not Path(weights).is_absolute() and candidate.exists() else weights


def get_pipeline() -> Perception:
    """Load the models on first use (thread-safe)."""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = Perception(
                    _weights_path(), use_depth=os.getenv("USE_DEPTH", "1") == "1"
                )
    return _pipeline


def encode_jpeg(img) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def decode_image(data: bytes):
    if not data:
        raise ValueError("The file is empty.")
    try:
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:  # OpenCV 5 raises on some corrupt inputs
        raise ValueError("The file is not a valid image.") from exc
    if frame is None:
        raise ValueError("The file is not a valid image.")
    return frame


@app.get("/api/health")
def health():
    """Liveness check. Never loads the models."""
    return {
        "status": "ok",
        "models_loaded": _pipeline is not None,
        "depth_available": bool(_pipeline and _pipeline.depth_available),
    }


@app.post("/api/perceive")
def perceive(
    file: UploadFile = File(...),
    lanes: bool = Form(True),
    depth: bool = Form(True),
    conf: float = Form(0.35),
):
    """Run the perception pipeline on one uploaded image."""
    if not 0.05 <= conf <= 0.95:
        raise HTTPException(status_code=422, detail="conf must be between 0.05 and 0.95.")

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large.")

    try:
        frame = decode_image(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        # A single image is unrelated to earlier ones: start with fresh tracks.
        img, meta = get_pipeline().run(frame, lanes, depth, conf, reset=True)
        return {"image": encode_jpeg(img), **meta}
    except Exception as exc:
        logger.exception("Perception failed")
        raise HTTPException(
            status_code=500, detail="Perception failed. Check the backend logs."
        ) from exc


@app.websocket("/ws/stream")
async def stream(ws: WebSocket):
    """Send JPEG bytes (webcam / CARLA bridge); receive annotated frame + metadata."""
    await ws.accept()
    try:
        pipeline = await run_in_threadpool(get_pipeline)
        await run_in_threadpool(pipeline.reset)  # new stream -> new track IDs

        while True:
            data = await ws.receive_bytes()
            try:
                frame = decode_image(data)
                img, meta = await run_in_threadpool(pipeline.run, frame)
                await ws.send_text(json.dumps({"image": encode_jpeg(img), **meta}))
            except ValueError as exc:
                await ws.send_text(json.dumps({"error": str(exc)}))
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Stream failed")
        await ws.close(code=1011)


@app.get("/api/benchmark")
def benchmark():
    """Results written by scripts/benchmark.py (empty list if it was never run)."""
    if not BENCHMARK_FILE.exists():
        return {"results": []}
    try:
        return json.loads(BENCHMARK_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"results": []}
