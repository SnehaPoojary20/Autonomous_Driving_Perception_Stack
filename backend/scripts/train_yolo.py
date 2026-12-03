"""Fine-tune YOLOv8n on BDD100K (after running bdd_to_yolo.py).

Usage (from the backend folder):
  python scripts/train_yolo.py                 # no experiment tracking
  python scripts/train_yolo.py --wandb         # needs `pip install wandb` + `wandb login`
Weights end up in runs/bdd/weights/best.pt
"""
import argparse
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO, settings

BACKEND = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    args = ap.parse_args()

    settings.update({"wandb": args.wandb})

    # Ultralytics resolves a relative dataset "path" against its own datasets
    # directory, so write a copy of the config with an absolute path.
    cfg = yaml.safe_load((BACKEND / "configs" / "bdd100k.yaml").read_text())
    cfg["path"] = str((BACKEND / cfg["path"]).resolve())
    if not Path(cfg["path"]).exists():
        raise SystemExit(f"Dataset folder not found: {cfg['path']}\nRun scripts/bdd_to_yolo.py first.")
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
        yaml.safe_dump(cfg, tmp)

    model = YOLO("yolov8n.pt")
    model.train(
        data=tmp.name, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        project=str(BACKEND / "runs"), name="bdd", exist_ok=True, plots=True,
    )
    print(model.val())


if __name__ == "__main__":
    main()
