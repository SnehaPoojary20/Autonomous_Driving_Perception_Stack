"""Latency/FPS of PyTorch vs ONNX vs TensorRT models (shown in the frontend).

Usage (from the backend folder):
  python scripts/benchmark.py best.pt best.onnx [best.engine] [--image frame.jpg] [--runs 100]
Without --image a random-noise frame is used: fine for speed, but real frames
give more representative timings (the number of detections affects latency).
Results are written to results/benchmark.json.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

OUT = Path(__file__).resolve().parents[1] / "results" / "benchmark.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--image")
    ap.add_argument("--runs", type=int, default=100)
    args = ap.parse_args()

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Cannot read image: {args.image}")
    else:
        img = (np.random.default_rng(0).random((640, 640, 3)) * 255).astype("uint8")

    results = []
    for weights in args.models:
        model = YOLO(weights, task="detect")
        for _ in range(10):  # warm-up
            model.predict(img, verbose=False)
        times = []
        for _ in range(args.runs):
            start = time.perf_counter()
            model.predict(img, verbose=False)
            times.append((time.perf_counter() - start) * 1000)
        mean = float(np.mean(times))
        results.append({
            "model": Path(weights).name,
            "latency_ms": round(mean, 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2),
            "fps": round(1000 / mean, 1),
        })
        print(results[-1])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print("Saved", OUT)


if __name__ == "__main__":
    main()
