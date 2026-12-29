import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import DigitCNN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the MNIST digit classifier.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    return parser.parse_args()


def evaluate(model: DigitCNN, loader: DataLoader, device: torch.device) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    targets = []
    predictions = []
    probabilities = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item()
            batch_probabilities = torch.softmax(logits, dim=1)
            targets.append(labels.cpu().numpy())
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            probabilities.append(batch_probabilities.cpu().numpy())

    target_array = np.concatenate(targets)
    probability_array = np.concatenate(probabilities)
    prediction_array = np.concatenate(predictions)
    return total_loss / len(loader.dataset), target_array, prediction_array, probability_array


def classification_metrics(targets: np.ndarray, predictions: np.ndarray) -> tuple[dict, np.ndarray]:
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (targets, predictions), 1)

    true_positive = np.diag(confusion).astype(np.float64)
    precision_per_class = np.divide(
        true_positive,
        confusion.sum(axis=0),
        out=np.zeros(10, dtype=np.float64),
        where=confusion.sum(axis=0) != 0,
    )
    recall_per_class = np.divide(
        true_positive,
        confusion.sum(axis=1),
        out=np.zeros(10, dtype=np.float64),
        where=confusion.sum(axis=1) != 0,
    )
    f1_per_class = np.divide(
        2 * precision_per_class * recall_per_class,
        precision_per_class + recall_per_class,
        out=np.zeros(10, dtype=np.float64),
        where=(precision_per_class + recall_per_class) != 0,
    )

    metrics = {
        "accuracy": float(true_positive.sum() / len(targets)),
        "macro_precision": float(precision_per_class.mean()),
        "macro_recall": float(recall_per_class.mean()),
        "macro_f1": float(f1_per_class.mean()),
        "precision_per_class": precision_per_class.tolist(),
        "recall_per_class": recall_per_class.tolist(),
        "f1_per_class": f1_per_class.tolist(),
    }
    return metrics, confusion


def save_example(dataset: datasets.MNIST, index: int, path: Path) -> None:
    image = Image.fromarray(dataset.data[index].numpy())
    image.resize((280, 280), Image.Resampling.NEAREST).save(path)


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("epochs must be at least 1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    normalization = transforms.Normalize((0.1307,), (0.3081,))
    train_transform = transforms.Compose(
        [
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            normalization,
        ]
    )
    test_transform = transforms.Compose([transforms.ToTensor(), normalization])
    train_dataset = datasets.MNIST(args.data_dir, train=True, download=True, transform=train_transform)
    test_dataset = datasets.MNIST(args.data_dir, train=False, download=True, transform=test_transform)

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)

    model = DigitCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    history = []

    print(f"Training on {device} for {args.epochs} epochs", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        seen = 0
        for batch_number, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += batch_size
            if batch_number % 100 == 0:
                print(f"Epoch {epoch}: {seen}/{len(train_dataset)} images", flush=True)

        epoch_result = {
            "epoch": epoch,
            "train_loss": running_loss / seen,
            "train_accuracy": correct / seen,
        }
        history.append(epoch_result)
        print(json.dumps(epoch_result), flush=True)

    torch.save(model.state_dict(), args.output_dir / "model.pt")
    test_loss, targets, predictions, probabilities = evaluate(model, test_loader, device)
    metrics, confusion = classification_metrics(targets, predictions)
    confidences = probabilities.max(axis=1)

    correct_indices = np.flatnonzero(predictions == targets)
    incorrect_indices = np.flatnonzero(predictions != targets)
    if len(correct_indices) == 0 or len(incorrect_indices) == 0:
        raise RuntimeError("Both correct and incorrect examples are required for the submission.")

    success_index = int(correct_indices[np.argmax(confidences[correct_indices])])
    failure_index = int(incorrect_indices[np.argmax(confidences[incorrect_indices])])
    examples = {}
    for name, index in (("success", success_index), ("failure", failure_index)):
        save_example(test_dataset, index, args.output_dir / f"{name}.png")
        examples[name] = {
            "test_index": index,
            "actual": int(targets[index]),
            "predicted": int(predictions[index]),
            "confidence": float(confidences[index]),
        }

    result = {
        "dataset": "MNIST",
        "train_images": len(train_dataset),
        "test_images": len(test_dataset),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": str(device),
        "test_loss": test_loss,
        **metrics,
        "training_history": history,
        "examples": examples,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    with (args.output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual"] + [f"predicted_{digit}" for digit in range(10)])
        for digit, row in enumerate(confusion):
            writer.writerow([digit, *row.tolist()])

    print(json.dumps({"test_loss": test_loss, **metrics, "examples": examples}, indent=2), flush=True)
    print(f"Saved model and evaluation artifacts to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
