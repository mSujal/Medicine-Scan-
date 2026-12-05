import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.vision_branch.siamese import SiameseNetwork

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

model = SiameseNetwork().to(device)
try:
    model.load_state_dict(torch.load("results/siamese_model.pth", map_location=device))
    print("Loaded Siamese model.")
except FileNotFoundError:
    print("WARNING: results/siamese_model.pth not found. Vision branch will fail.")
model.eval()


def get_embedding(img: Image.Image) -> np.ndarray:
    img_tensor: torch.Tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        emb: torch.Tensor = model.forward_one(img_tensor)
    emb_np: np.ndarray = emb.cpu().numpy().flatten()
    norm: float = float(np.linalg.norm(emb_np))
    return emb_np / norm if norm > 0 else emb_np
