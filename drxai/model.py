"""Transfer-learning classifiers and checkpoint helpers."""
import torch
import torch.nn as nn
from torchvision import models

from .config import GRADES, IMG_SIZE, NUM_CLASSES


def _head(in_features: int, num_classes: int) -> nn.Sequential:
    # global pooling is done by the backbone; this is the dense part + 5-way output
    return nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, 256), nn.ReLU(inplace=True),
                         nn.Dropout(0.3), nn.Linear(256, num_classes))


def build_model(arch: str = "efficientnet_b0", num_classes: int = NUM_CLASSES, pretrained: bool = True):
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = _head(m.classifier[1].in_features, num_classes)
    elif arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = _head(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    m.arch = arch
    return m


def head_parameters(model):
    return (model.classifier if model.arch == "efficientnet_b0" else model.fc).parameters()


def set_backbone_trainable(model, trainable: bool):
    for p in model.parameters():
        p.requires_grad = trainable
    for p in head_parameters(model):
        p.requires_grad = True


def gradcam_layer(model):
    """Last convolutional block: the layer Grad-CAM explains."""
    return model.features[-1] if model.arch == "efficientnet_b0" else model.layer4[-1]


def save_checkpoint(path, model, **extra):
    torch.save({"state_dict": model.state_dict(), "arch": model.arch, "img_size": IMG_SIZE,
                "grades": GRADES, **extra}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], len(ckpt["grades"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
