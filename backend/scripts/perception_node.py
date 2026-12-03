"""ROS2 node: /camera/image_raw -> perception -> /perception/image + /perception/detections.

Run from anywhere:  python scripts/perception_node.py
Env: YOLO_WEIGHTS (default yolov8n.pt), USE_DEPTH=0 to skip MiDaS.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `app` importable

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from app.pipeline.perception import Perception

BRAKE_DISTANCE_M = 8.0


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("perception")
        self.p = Perception(
            os.getenv("YOLO_WEIGHTS", "yolov8n.pt"), use_depth=os.getenv("USE_DEPTH", "1") == "1"
        )
        self.create_subscription(Image, "/camera/image_raw", self.cb, 10)
        self.img_pub = self.create_publisher(Image, "/perception/image", 10)
        self.det_pub = self.create_publisher(String, "/perception/detections", 10)

    def cb(self, m):
        if m.encoding != "bgra8":
            self.get_logger().warn(f"Unsupported encoding {m.encoding}; expected bgra8")
            return
        frame = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 4)
        out, meta = self.p.run(cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR))

        o = Image()
        o.header = m.header
        o.height, o.width, o.encoding, o.step = out.shape[0], out.shape[1], "bgr8", out.shape[1] * 3
        o.data = out.tobytes()
        self.img_pub.publish(o)
        self.det_pub.publish(String(data=json.dumps(meta)))

        near = [x for x in meta["objects"] if x["distance_m"] is not None and x["distance_m"] < BRAKE_DISTANCE_M]
        if near:
            nearest = min(near, key=lambda x: x["distance_m"])
            self.get_logger().warn(f"BRAKE: {nearest['cls']} at {nearest['distance_m']} m")


def main():
    rclpy.init()
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
