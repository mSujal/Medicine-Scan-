import torch
import torch.nn as nn
import torch.nn.functional as F

from src.vision_branch.backbone import mobilenet_backbone


class SiameseNetwork(nn.Module):
    def __init__(self, embedding_dim: int = 128, pretrained: bool = True) -> None:
        super().__init__()

        self.backbone = mobilenet_backbone(pretrained)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(1280, 512),
            nn.ReLU(),
            nn.Linear(512, embedding_dim),
        )

    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.head(x)
        return F.normalize(x, p=2, dim=1)

    def forward(
        self, img1: torch.Tensor, img2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_one(img1), self.forward_one(img2)
