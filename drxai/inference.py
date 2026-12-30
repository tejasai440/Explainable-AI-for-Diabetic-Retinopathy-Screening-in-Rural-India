"""AI screening engine: preprocessing -> classification -> Grad-CAM -> referral."""
import cv2
import numpy as np
import torch

from .data import normalize
from .gradcam import GradCAM, overlay_heatmap
from .model import gradcam_layer, load_checkpoint
from .preprocess import preprocess, quality_check
from .referral import recommend


class Screener:
    def __init__(self, checkpoint_path, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.ckpt = load_checkpoint(checkpoint_path, self.device)
        self.size = self.ckpt["img_size"]
        self.cam = GradCAM(self.model, gradcam_layer(self.model))

    def screen(self, img_bgr: np.ndarray) -> dict:
        """Returns the report dict plus the 'processed' and 'heatmap' RGB images."""
        warnings = quality_check(img_bgr)
        rgb = preprocess(img_bgr, self.size)
        x = normalize(rgb).unsqueeze(0).to(self.device)
        cam, probs = self.cam(x)
        report = recommend(probs, warnings)
        report["quality_warnings"] = warnings
        return {"report": report, "processed": rgb, "heatmap": overlay_heatmap(rgb, cam), "cam": cam}


def read_image(path_or_bytes) -> np.ndarray:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(path_or_bytes, np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(path_or_bytes), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read the file as an image.")
    return img
