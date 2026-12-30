"""Grad-CAM (Selvaraju et al., 2017), written out so every step can be explained in a review.

1. Run the image through the network and keep the feature maps A of the last conv block.
2. Take the gradient of the chosen class score with respect to A.
3. Average each gradient map over space -> one importance weight per channel.
4. Weighted sum of the feature maps, ReLU, upscale to the image size.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self._acts = None
        target_layer.register_forward_hook(self._keep)

    def _keep(self, module, inputs, output):
        self._acts = output

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        """x: 1x3xHxW normalised tensor. Returns (cam HxW in [0,1], class probabilities)."""
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)   # keeps the graph alive even if the backbone is frozen
            logits = self.model(x)
            probs = F.softmax(logits, dim=1)[0].detach()
            if class_idx is None:
                class_idx = int(probs.argmax())
            grads = torch.autograd.grad(logits[0, class_idx], self._acts)[0]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._acts.detach()).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), probs.cpu().numpy()


def overlay_heatmap(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend the heatmap over the image. Red = most influential region."""
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    # weight the blend by the CAM itself so unimportant regions stay readable
    a = (alpha * cam)[..., None] + 0.15
    return np.uint8(np.clip(rgb * (1 - a) + heat * a, 0, 255))
