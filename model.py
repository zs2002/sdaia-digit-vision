from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


class DigitCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 10),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def preprocess_image(image: Image.Image, invert: bool = False) -> torch.Tensor:
    image = image.convert("L")
    if invert:
        image = ImageOps.invert(image)

    pixels = np.asarray(image)
    foreground = pixels > 30
    if foreground.any():
        rows, columns = np.where(foreground)
        padding = 2
        left = max(0, int(columns.min()) - padding)
        upper = max(0, int(rows.min()) - padding)
        right = min(image.width, int(columns.max()) + padding + 1)
        lower = min(image.height, int(rows.max()) + padding + 1)
        image = image.crop((left, upper, right, lower))

    image.thumbnail((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), color=0)
    canvas.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = (array - MNIST_MEAN) / MNIST_STD
    return torch.from_numpy(array).unsqueeze(0).unsqueeze(0)


def load_model(path: str | Path) -> DigitCNN:
    model = DigitCNN()
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_digit(model: DigitCNN, inputs: torch.Tensor) -> tuple[int, np.ndarray]:
    with torch.inference_mode():
        probabilities = torch.softmax(model(inputs), dim=1)[0].numpy()
    return int(probabilities.argmax()), probabilities
