import torch
from torchvision import transforms
from PIL import Image
from src.vision_branch.gatekeeper import GatekeeperModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = GatekeeperModel().to(device)
try:
    model.load_state_dict(torch.load("results/gatekeeper.pth", map_location=device))
    model.eval()
except FileNotFoundError:
    print("WARNING: results/gatekeeper.pth not found.")

transform = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def classify_image_side(img: Image.Image) -> int:
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(img_tensor)
        prediction = torch.argmax(logits, dim=1).item()
    return prediction