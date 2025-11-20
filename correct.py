import argparse
import math
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms
from whichway.model import get_model, get_device, DEFAULT_MODEL_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", type=Path, default=DEFAULT_MODEL_PATH, help="path to saved model state dict")
    parser.add_argument("image_path", type=Path, help="path to PNG image to correct")
    args = parser.parse_args()

    image = Image.open(args.image_path).convert("L")
    to_tensor = transforms.ToTensor()
    image_tensor = to_tensor(image)
    image_tensor = image_tensor.unsqueeze(0).to(get_device())

    model = get_model()
    model.load_state_dict(torch.load(args.model))
    model.eval()

    with torch.no_grad():
        output = model(image_tensor)[0]
        predicted_angle = torch.atan2(output[0], output[1]) * 180 / math.pi
        corrective_angle = predicted_angle

    print(f"{corrective_angle=}")
    image.show()
    corrected_image = image.rotate(corrective_angle)
    corrected_image.show()


if __name__ == "__main__":
    main()
