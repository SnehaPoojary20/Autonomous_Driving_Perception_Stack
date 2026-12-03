import logging

import cv2
import torch

logger = logging.getLogger(__name__)

# The branch is pinned so torch.hub does not need to call the GitHub API.
MIDAS_REPO = "intel-isl/MiDaS:master"


class Depth:
    """MiDaS monocular depth (relative inverse depth, larger = closer)."""

    def __init__(self, name="MiDaS_small"):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = (
            torch.hub.load(MIDAS_REPO, name, trust_repo=True).to(self.dev).eval()
        )
        transforms = torch.hub.load(MIDAS_REPO, "transforms", trust_repo=True)
        self.tf = (
            transforms.small_transform if "small" in name else transforms.dpt_transform
        )

    @torch.inference_mode()
    def __call__(self, frame):
        x = self.tf(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).to(self.dev)
        d = self.model(x).unsqueeze(1)
        d = torch.nn.functional.interpolate(
            d, size=frame.shape[:2], mode="bicubic", align_corners=False
        ).squeeze()
        return d.cpu().numpy()
