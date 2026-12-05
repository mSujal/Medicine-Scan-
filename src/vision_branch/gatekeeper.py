from torch import nn
from torchvision import models


class GatekeeperModel(nn.Module):
    def __init__(self):
        super().__init__()
        mobilenet = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
        )
        self.backbone = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Gatekeeper head (0: front, 1: back, 2:not medicine)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(1280, 3))

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        return self.head(x)
