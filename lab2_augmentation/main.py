
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms


# ==================== НАСТРОЙКИ ====================

DATA_DIR = Path("data")
TRAIN_DIR = DATA_DIR / "seg_train"
TEST_DIR = DATA_DIR / "seg_test"

RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
SEED = 42

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED)


# ==================== АРХИТЕКТУРА CNN ====================

class CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ==================== АУГМЕНТАЦИЯ ====================

def get_transform(augmentation):
    operations = [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
    ]

    if augmentation == "strong":
        operations.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
            ),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.08, 0.08),
                scale=(0.9, 1.1),
            ),
        ])

    elif augmentation == "moderate":
        operations.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(7),
            transforms.ColorJitter(
                brightness=0.08,
                contrast=0.08,
                saturation=0.08,
            ),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.04, 0.04),
                scale=(0.95, 1.05),
            ),
        ])

    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5),
        ),
    ])

    return transforms.Compose(operations)


# ==================== ЗАГРУЗКА ДАННЫХ ====================

def create_loaders(augmentation, classes):
    if augmentation == "none":
        aug_type = None
    else:
        aug_type = augmentation

    train_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=get_transform(aug_type),
    )

    eval_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=get_transform(None),
    )

    test_dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=get_transform(None),
    )

    if (
        train_dataset.classes != classes
        or eval_dataset.classes != classes
        or test_dataset.classes != classes
    ):
        raise ValueError("Классы датасетов не совпадают.")

    val_size = int(0.15 * len(train_dataset))
    train_size = len(train_dataset) - val_size

    split_generator = torch.Generator().manual_seed(SEED)

    train_subset, val_subset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=split_generator,
    )

    val_subset = Subset(
        eval_dataset,
        val_subset.indices,
    )

    loader_generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=loader_generator,
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader, test_loader


# ==================== ОБУЧЕНИЕ ОДНОЙ ЭПОХИ ====================

def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# ==================== ТЕСТИРОВАНИЕ ====================

def evaluate_model(model, loader, classes, name):
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1).cpu()

            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.tolist())

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0,
    )

    report_path = RESULTS_DIR / f"{name}_report.txt"

    report_path.write_text(
        f"Test Accuracy: {accuracy:.4f}\n\n{report}",
        encoding="utf-8",
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=classes,
    ).plot(
        ax=ax,
        xticks_rotation=45,
        colorbar=False,
    )

    ax.set_title(f"Матрица ошибок: {name}")
    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / f"{name}_confusion_matrix.png",
        dpi=150,
    )

    plt.close(fig)

    return accuracy


# ==================== ЭКСПЕРИМЕНТ ====================

def run_experiment(name, augmentation, classes):
    print("\n" + "=" * 60)
    print(f"ЭКСПЕРИМЕНТ: {name}")
    print("=" * 60)

    seed_everything()

    train_loader, val_loader, test_loader = create_loaders(
        augmentation,
        classes,
    )

    model = CNN(len(classes)).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_accuracy = -1.0

    model_path = MODELS_DIR / f"{name}_best.pth"

    for epoch in range(EPOCHS):
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc

            torch.save(
                model.state_dict(),
                model_path,
            )

        print(
            f"Эпоха {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=True,
        )
    )

    test_accuracy = evaluate_model(
        model,
        test_loader,
        classes,
        name,
    )

    np.savez(
        RESULTS_DIR / f"{name}_history.npz",
        **history,
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "image_size": IMAGE_SIZE,
        },
        MODELS_DIR / f"{name}_model.pth",
    )

    print(f"\n{name}: Test Accuracy = {test_accuracy:.4f}")

    return history, test_accuracy


# ==================== СРАВНЕНИЕ РЕЗУЛЬТАТОВ ====================

def create_comparison(histories, scores):
    names = list(histories.keys())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name in names:
        history = histories[name]
        epochs = range(1, EPOCHS + 1)

        axes[0].plot(
            epochs,
            history["val_acc"],
            marker="o",
            label=name,
        )

        axes[1].plot(
            epochs,
            history["val_loss"],
            marker="o",
            label=name,
        )

    axes[0].set_title("Сравнение Validation Accuracy")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Accuracy")

    axes[1].set_title("Сравнение Validation Loss")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Loss")

    for ax in axes:
        ax.grid(True)
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "comparison_curves.png",
        dpi=160,
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        list(scores.keys()),
        list(scores.values()),
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Сравнение точности моделей")

    for bar, value in zip(bars, scores.values()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.01,
            f"{value:.2%}",
            ha="center",
        )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "accuracy_comparison.png",
        dpi=160,
    )

    plt.close(fig)

    baseline = scores["baseline"]

    lines = [
        "СРАВНЕНИЕ РЕЗУЛЬТАТОВ",
        "",
    ]

    for name, score in scores.items():
        difference = (score - baseline) * 100

        lines.append(
            f"{name}: {score:.4f} ({score:.2%})"
        )

        if name != "baseline":
            lines.append(
                f"Разница с baseline: {difference:+.2f} п.п."
            )

        lines.append("")

    (RESULTS_DIR / "comparison.txt").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "\n".join(lines))


# ==================== MAIN ====================

def main():
    seed_everything()

    if not TRAIN_DIR.exists() or not TEST_DIR.exists():
        raise FileNotFoundError(
            "Не найдены папки data/seg_train или data/seg_test."
        )

    train_dataset = datasets.ImageFolder(TRAIN_DIR)
    test_dataset = datasets.ImageFolder(TEST_DIR)

    classes = train_dataset.classes

    if classes != test_dataset.classes:
        raise ValueError("Классы Train и Test не совпадают.")

    print("Устройство:", DEVICE)
    print("Классы:", classes)
    print("Обучающих изображений:", len(train_dataset))
    print("Тестовых изображений:", len(test_dataset))
    print("Эпох:", EPOCHS)

    experiments = {
        "baseline": "none",
        "strong": "strong",
        "moderate": "moderate",
    }

    histories = {}
    scores = {}

    for name, augmentation in experiments.items():
        history, accuracy = run_experiment(
            name,
            augmentation,
            classes,
        )

        histories[name] = history
        scores[name] = accuracy

    create_comparison(histories, scores)

    print("\nВсе эксперименты завершены.")
    print("Результаты находятся в папке results/.")
    print("Модели находятся в папке models/.")


if __name__ == "__main__":
    main()
