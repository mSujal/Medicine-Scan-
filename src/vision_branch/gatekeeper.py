from torch import nn

from src.vision_branch.backbone import mobilenet_backbone


class GatekeeperModel(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = mobilenet_backbone(pretrained)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.head = nn.Sequential(nn.Flatten(), nn.Linear(1280, 3))

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        return self.head(x)
