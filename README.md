# Autonomous Driving Perception Stack

A perception prototype for driving scenes: **object detection and tracking** (YOLOv8 + ByteTrack),
**lane detection** (classical computer vision), and **monocular distance estimation**
(object-size prior fused with MiDaS depth). A FastAPI backend serves the pipeline and a React
dashboard lets you upload frames or stream a webcam. Scripts cover BDD100K conversion, fine-tuning,
ONNX export, benchmarking, and an optional CARLA + ROS2 demo.

> **Research prototype.** Distances are rough monocular estimates. This software must not be used
> to make driving or safety decisions.

## Features

| Area | What it does |
| --- | --- |
| Detection + tracking | YOLOv8 with ByteTrack; stable track IDs across video frames |
| Lane detection | Canny + Hough transform; left/right lane lines for clear, fairly straight markings |
| Distance | Pinhole prior from typical object heights, averaged with MiDaS relative depth when available |
| API | `POST /api/perceive` (image), `WS /ws/stream` (live frames), `GET /api/benchmark`, `GET /api/health` |
| Dashboard | Upload or drag in a frame, live webcam mode, FPS/latency, nearest object, tracked-object table, model-speed chart |
| Training tools | BDD100K -> YOLO converter, fine-tuning script, ONNX export, PyTorch/ONNX/TensorRT benchmark |
| Simulation (optional) | CARLA camera publisher + ROS2 perception node with a simple "brake" warning |

## Project structure

```
backend/
  app/
    main.py                 FastAPI app (REST + WebSocket)
    pipeline/
      detector.py           YOLO + ByteTrack
      lanes.py              lane detection
      depth.py              MiDaS monocular depth
      distance.py           distance estimation / fusion
      perception.py         combines everything for one frame
  configs/bdd100k.yaml      dataset config for training
  scripts/                  bdd_to_yolo, train_yolo, export_onnx, benchmark, CARLA/ROS2 nodes
  tests/                    pytest suite
  requirements*.txt
frontend/
  src/                      React dashboard (App.jsx, styles.css)
```

## Quick start

Requirements: Python 3.10+ and Node.js 18+. A GPU is optional.

### 1. Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

The models load on the first request. YOLO weights (`yolov8n.pt`) and MiDaS are downloaded
automatically, so the first run needs internet access and takes a while. API docs are at
http://localhost:8000/docs.

If MiDaS cannot be loaded (offline, missing `timm`), the API still works and uses the pinhole
distance estimate only; the dashboard shows a notice. To skip depth entirely (faster on a CPU):
`USE_DEPTH=0 uvicorn app.main:app --port 8000`
(PowerShell: `$env:USE_DEPTH="0"; uvicorn app.main:app --port 8000`).

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. If the backend is elsewhere, copy `.env.example` to `.env` and set
`VITE_API`. The webcam mode needs camera permission and works on `localhost` or HTTPS.

## Configuration (backend environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `YOLO_WEIGHTS` | `yolov8n.pt` | Model weights, e.g. `runs/bdd/weights/best.pt` after training |
| `USE_DEPTH` | `1` | `0` disables MiDaS |
| `FRONTEND_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed browser origins (CORS) |
| `MAX_UPLOAD_MB` | `10` | Upload size limit |

See `backend/.env.example`.

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Liveness; reports whether models are loaded. Never loads them |
| POST | `/api/perceive` | Multipart: `file` (image), optional `lanes`, `depth` (bool), `conf` (0.05-0.95) |
| WS | `/ws/stream` | Send JPEG bytes, receive JSON with annotated frame and metadata |
| GET | `/api/benchmark` | Results written by `scripts/benchmark.py` |

```bash
curl -X POST http://localhost:8000/api/perceive -F "file=@frame.jpg" -F "conf=0.35"
```

Response (values illustrative):

```json
{
  "image": "data:image/jpeg;base64,...",
  "objects": [{"id": 1, "cls": "car", "conf": 0.91, "bbox": [x1, y1, x2, y2], "distance_m": 14.2}],
  "lanes": [[x1, y1, x2, y2], [x1, y1, x2, y2]],
  "latency_ms": 95.4,
  "fps": 10.5,
  "depth_used": false
}
```

`distance_m` is `null` for classes without a known height (traffic lights and signs). Each uploaded
image starts a fresh tracking session; each WebSocket connection does too.

## Training on BDD100K (optional)

1. Download BDD100K (images and detection labels) from https://bdd-data.berkeley.edu/ and check its license.
2. Convert labels, with images in `datasets/bdd100k_yolo/images/{train,val}`:
   ```bash
   cd backend
   python scripts/bdd_to_yolo.py <train_labels.json> datasets/bdd100k_yolo/labels/train
   python scripts/bdd_to_yolo.py <val_labels.json>   datasets/bdd100k_yolo/labels/val
   ```
3. Train: `python scripts/train_yolo.py --epochs 30` (add `--wandb` for Weights & Biases after
   `pip install -r requirements-train.txt` and `wandb login`). Weights are saved to `runs/bdd/weights/best.pt`.
4. Use them: `YOLO_WEIGHTS=runs/bdd/weights/best.pt uvicorn app.main:app --port 8000`.

No trained weights or accuracy results are included. Evaluate on the validation split before
claiming any metric.

## Export and benchmark

```bash
python scripts/export_onnx.py runs/bdd/weights/best.pt
python scripts/benchmark.py runs/bdd/weights/best.pt runs/bdd/weights/best.onnx --image some_frame.jpg
```

Results go to `backend/results/benchmark.json` and appear in the dashboard. Numbers depend on your
hardware. TensorRT export is in `export_onnx.py` (commented out) and needs an NVIDIA GPU with TensorRT.

## CARLA + ROS2 demo (optional)

Ubuntu 22.04, ROS2 Humble and a running CARLA 0.9.15 server. `rclpy` comes from the ROS2
installation, not pip.

```bash
pip install -r requirements-sim.txt
python scripts/carla_camera_node.py      # publishes /camera/image_raw
python scripts/perception_node.py        # publishes /perception/image and /perception/detections
```

The perception node logs a `BRAKE` warning when an object is closer than 8 m. This is a demo
heuristic, not a control system.

## Testing

```bash
cd backend && pytest -v
cd ../frontend && npm run build
```

`tests/test_real_model.py` uses the real YOLOv8n model and is skipped automatically if the weights
cannot be downloaded.

### Verified status

Checked on a Linux machine, CPU only:
- 26 backend tests pass (API validation, lanes, distance maths, real YOLOv8n + ByteTrack on a sample street photo).
- Frontend builds. Image upload, error messages and the live webcam stream were exercised in a real browser against the running backend.
- `bdd_to_yolo.py`, a 1-epoch run of `train_yolo.py` on a tiny synthetic dataset, ONNX export and `benchmark.py` all ran.

Not verified: MiDaS depth (could not be downloaded there; the fusion maths is unit-tested on synthetic depth
maps), the CARLA/ROS2 scripts, TensorRT, GPU use, and training on the real BDD100K dataset.

## Limitations

- Distance relies on assumed object heights and an assumed 90-degree horizontal field of view. Calibrate the camera
  (`hfov_deg` in `Perception`) for meaningful numbers. MiDaS depth is relative and is scaled per frame.
- Lane detection is classical and fails on curves, worn paint, glare and night scenes.
- The pretrained COCO model is not tuned for driving; fine-tune on driving data for better results.
- One pipeline instance is shared and guarded by a lock, so concurrent clients are served one frame at a time.
- No authentication or rate limiting. Do not expose the API publicly as it is.

## Acknowledgements

[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0),
[MiDaS](https://github.com/isl-org/MiDaS), [BDD100K](https://bdd-data.berkeley.edu/),
[CARLA](https://carla.org/), [ROS 2](https://docs.ros.org/). Check each project's license
before redistributing models or data.
