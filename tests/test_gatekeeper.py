import sys
from pathlib import Path

from PIL import Image

from src.vision_branch.gatekeeper_inference import classify_image_side


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.test_gatekeeper <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]

    if not Path(image_path).exists():
        print(f"Error: File not found at {image_path}")
        sys.exit(1)

    print(f"Testing image: {image_path}")

    # 0 = Front (Box), 1 = Back (Foil), 2 = Not Medicine
    labels = {0: "Front (Medicine)", 1: "Back (Medicine)", 2: "Not Medicine (Reject)"}

    try:
        img = Image.open(image_path).convert("RGB")
        prediction = classify_image_side(img)
        result = labels.get(prediction, "Unknown")

        print(f"Prediction: {result} (Class {prediction})")
    except Exception as e:
        print(f"Error processing image: {e}")


if __name__ == "__main__":
    main()
