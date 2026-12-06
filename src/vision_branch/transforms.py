from __future__ import annotations

import torch
from PIL import Image
from torchvision import transforms

INPUT_SIZE: int = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
NORM = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def eval_transform(size: int = INPUT_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        NORM,
    ])

_EVAL_TF = eval_transform()


def prepare_image(img: Image.Image, autocrop: bool = False) -> Image.Image:
    img = img.convert("RGB")
    if autocrop:
        from src.preprocess import autocrop_saliency

        img = autocrop_saliency(img)
    return img


def image_to_tensor(img: Image.Image, autocrop: bool = False) -> torch.Tensor:
    return _EVAL_TF(prepare_image(img, autocrop))
