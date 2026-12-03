"""Convert BDD100K detection JSON -> YOLO txt labels.

Usage:
  python scripts/bdd_to_yolo.py bdd100k_labels_images_train.json datasets/bdd100k_yolo/labels/train
  python scripts/bdd_to_yolo.py bdd100k_labels_images_val.json   datasets/bdd100k_yolo/labels/val

Put the matching JPEGs in datasets/bdd100k_yolo/images/train and .../val
(the folder names must mirror labels/train and labels/val).
"""
import json
import os
import sys

NAMES = ["car", "truck", "bus", "person", "rider", "bike", "motor", "traffic light", "traffic sign"]
W, H = 1280, 720  # BDD100K images are all 1280x720


def convert(labels_json, out_dir):
    with open(labels_json, encoding="utf-8") as f:
        data = json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    count = {n: 0 for n in NAMES}

    for item in data:
        lines = []
        for label in item.get("labels") or []:
            category = label.get("category")
            if category not in NAMES or "box2d" not in label:
                continue
            b = label["box2d"]
            count[category] += 1
            cx, cy = (b["x1"] + b["x2"]) / 2 / W, (b["y1"] + b["y2"]) / 2 / H
            bw, bh = (b["x2"] - b["x1"]) / W, (b["y2"] - b["y1"]) / H
            lines.append(f"{NAMES.index(category)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        stem = item["name"].rsplit(".", 1)[0]
        with open(os.path.join(out_dir, stem + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    print(f"Converted {len(data)} images. Class balance: {count}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    convert(sys.argv[1], sys.argv[2])
