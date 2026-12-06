from __future__ import annotations

from torchvision import models


def mobilenet_backbone(pretrained: bool = True):
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    return models.mobilenet_v2(weights=weights).features
