from ultralytics import YOLO


class Detector:
    """YOLO detection + ByteTrack tracking.

    Tracker state lives inside the Ultralytics predictor (``persist=True``), so
    call :meth:`reset` before starting an unrelated image or stream.
    """

    def __init__(self, weights="yolov8n.pt"):
        self.model = YOLO(weights)

    def reset(self):
        """Forget all tracks so IDs start again from 1."""
        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            tracker.reset()

    def track(self, frame, conf=0.35):
        r = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml", conf=conf, verbose=False
        )[0]
        out = []
        if r.boxes is None or len(r.boxes) == 0:
            return out
        ids = (
            r.boxes.id.int().tolist()
            if r.boxes.id is not None
            else [-1] * len(r.boxes)
        )
        for box, track_id in zip(r.boxes, ids):
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            out.append(
                {
                    "id": track_id,
                    "cls": self.model.names[int(box.cls)],
                    "conf": round(float(box.conf), 3),
                    "bbox": [x1, y1, x2, y2],
                }
            )
        return out
