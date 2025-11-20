from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

device_name = "cpu"
if torch.cuda.is_available():
    device_name = "cuda"

TORCH_DEVICE = torch.device(device_name)


DEFAULT_MODEL_PATH = Path(__file__).parent.parent / "orientation_model.pth"


class OrientationCnn(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3)
        self.conv4 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3)
        self.conv5 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.LazyLinear(64)
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5]:
            x = layer(x)
            x = F.relu(x)
            x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x


def get_model() -> nn.Module:
    return OrientationCnn().to(TORCH_DEVICE)


def get_device() -> torch.device:
    return TORCH_DEVICE
