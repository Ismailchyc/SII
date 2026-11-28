
import random
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

from dataset import PetSegmentationDataset
from model import UNet


# ============================================================
# НАСТРОЙКИ
# ============================================================

SEED = 42

IMAGE_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 15

LEARNING_RATE = 0.001
NUM_CLASSES = 3

VAL_RATIO = 0.15

DATA_DIR = Path("dataset")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# ============================================================
# ВОСПРОИЗВОДИМОСТЬ
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Устройство:", DEVICE)


# ============================================================
# МЕТРИКИ
# ============================================================

def calculate_metrics(predictions, targets):
    """
    Вычисляет средние IoU и Dice по трем классам.
    """

    ious = []
    dices = []

    for class_id in range(NUM_CLASSES):
        pred_mask = predictions == class_id
        true_mask = targets == class_id

        intersection = (
            pred_mask & true_mask
        ).sum().item()

        union = (
            pred_mask | true_mask
        ).sum().item()

        pred_area = pred_mask.sum().item()
        true_area = true_mask.sum().item()

        iou = (
            intersection / union
            if union > 0 else 1.0
        )

        dice = (
            2 * intersection / (pred_area + true_area)
            if pred_area + true_area > 0 else 1.0
        )

        ious.append(iou)
        dices.append(dice)

    return np.mean(ious), np.mean(dices)


# ============================================================
# ОБУЧЕНИЕ ОДНОЙ ЭПОХИ
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):
    model.train()

    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0

    for images, masks in loader:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, masks)

        loss.backward()

        optimizer.step()

        predictions = outputs.argmax(dim=1)

        iou, dice = calculate_metrics(
            predictions.detach(),
            masks
        )

        total_loss += loss.item()
        total_iou += iou
        total_dice += dice

    count = len(loader)

    return (
        total_loss / count,
        total_iou / count,
        total_dice / count
    )


# ============================================================
# ВАЛИДАЦИЯ
# ============================================================

def validate(
    model,
    loader,
    criterion
):
    model.eval()

    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, masks)

            predictions = outputs.argmax(dim=1)

            iou, dice = calculate_metrics(
                predictions,
                masks
            )

            total_loss += loss.item()
            total_iou += iou
            total_dice += dice

    count = len(loader)

    return (
        total_loss / count,
        total_iou / count,
        total_dice / count
    )


# ============================================================
# ВИЗУАЛИЗАЦИЯ ПРЕДСКАЗАНИЙ
# ============================================================

def save_predictions(model, dataset):
    model.eval()

    indices = [0, 1, 2, 3, 4, 5]

    fig, axes = plt.subplots(
        len(indices),
        3,
        figsize=(10, 18)
    )

    for row, index in enumerate(indices):
        image, mask = dataset[index]

        input_tensor = image.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = model(input_tensor)

            prediction = output.argmax(dim=1)

        prediction = prediction.squeeze(0).cpu().numpy()

        image_np = image.permute(1, 2, 0).numpy()

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        image_np = image_np * std + mean
        image_np = np.clip(image_np, 0, 1)

        axes[row, 0].imshow(image_np)
        axes[row, 0].set_title("Исходное изображение")

        axes[row, 1].imshow(mask.numpy(), cmap="viridis", vmin=0, vmax=2)
        axes[row, 1].set_title("Эталонная маска")

        axes[row, 2].imshow(prediction, cmap="viridis", vmin=0, vmax=2)
        axes[row, 2].set_title("Предсказание U-Net")

        for ax in axes[row]:
            ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "segmentation_examples.png",
        dpi=150
    )

    plt.close()


# ============================================================
# ГРАФИКИ
# ============================================================

def save_training_plots(history):
    epochs = range(1, EPOCHS + 1)

    plt.figure(figsize=(10, 5))

    plt.plot(
        epochs,
        history["train_loss"],
        marker="o",
        label="Train Loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    plt.xlabel("Эпоха")
    plt.ylabel("Loss")
    plt.title("Обучение U-Net")

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "loss.png",
        dpi=150
    )

    plt.close()

    plt.figure(figsize=(10, 5))

    plt.plot(
        epochs,
        history["val_iou"],
        marker="o",
        label="Validation IoU"
    )

    plt.plot(
        epochs,
        history["val_dice"],
        marker="o",
        label="Validation Dice"
    )

    plt.xlabel("Эпоха")
    plt.ylabel("Метрика")
    plt.title("Качество сегментации U-Net")

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "metrics.png",
        dpi=150
    )

    plt.close()


# ============================================================
# ГЛАВНАЯ ФУНКЦИЯ
# ============================================================

def main():

    print("\n========== ЗАГРУЗКА ДАННЫХ ==========")

    full_dataset = PetSegmentationDataset(
        root=str(DATA_DIR),
        split="trainval",
        image_size=IMAGE_SIZE
    )

    indices = list(range(len(full_dataset)))

    random.shuffle(indices)

    val_size = int(len(indices) * VAL_RATIO)

    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_dataset = Subset(
        full_dataset,
        train_indices
    )

    val_dataset = Subset(
        full_dataset,
        val_indices
    )

    print("Обучающая выборка:", len(train_dataset))
    print("Валидационная выборка:", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Отдельная тестовая выборка
    test_dataset = PetSegmentationDataset(
        root=str(DATA_DIR),
        split="test",
        image_size=IMAGE_SIZE
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Тестовая выборка:", len(test_dataset))

    # Создание модели
    model = UNet(
        in_channels=3,
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    print(
        "Параметров модели:",
        sum(p.numel() for p in model.parameters())
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_iou": [],
        "val_iou": [],
        "train_dice": [],
        "val_dice": []
    }

    best_val_loss = float("inf")

    print("\n========== ОБУЧЕНИЕ ==========")

    for epoch in range(EPOCHS):

        train_loss, train_iou, train_dice = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_iou, val_dice = validate(
            model,
            val_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        history["train_iou"].append(train_iou)
        history["val_iou"].append(val_iou)

        history["train_dice"].append(train_dice)
        history["val_dice"].append(val_dice)

        print(
            f"Эпоха {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val IoU: {val_iou:.4f} | "
            f"Val Dice: {val_dice:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_model.pth"
            )

            print("  -> Сохранена лучшая модель")

    # Сохранение истории
    with open(
        RESULTS_DIR / "training_history.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            history,
            file,
            ensure_ascii=False,
            indent=2
        )

    # Загружаем лучшую модель
    model.load_state_dict(
        torch.load(
            MODEL_DIR / "best_model.pth",
            map_location=DEVICE
        )
    )

    print("\n========== ТЕСТИРОВАНИЕ ==========")

    test_loss, test_iou, test_dice = validate(
        model,
        test_loader,
        criterion
    )

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test IoU: {test_iou:.4f}")
    print(f"Test Dice: {test_dice:.4f}")

    # Сохранение тестовых метрик
    test_results = {
        "test_loss": test_loss,
        "test_iou": test_iou,
        "test_dice": test_dice
    }

    with open(
        RESULTS_DIR / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            test_results,
            file,
            indent=2
        )

    # Графики
    save_training_plots(history)

    # Визуализация на тестовой выборке
    save_predictions(model, test_dataset)

    print("\nВсе эксперименты завершены.")
    print("Модель:", MODEL_DIR / "best_model.pth")
    print("Результаты:", RESULTS_DIR)


if __name__ == "__main__":
    main()
