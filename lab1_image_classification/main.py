import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


# -------------------- Настройки --------------------

DATA_DIR = Path("data")
TRAIN_DIR = DATA_DIR / "seg_train"
TEST_DIR = DATA_DIR / "seg_test"
OUTPUT_DIR = Path("outputs")

IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Apple Silicon использует MPS; на других компьютерах доступны CUDA или CPU.
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Устройство: {DEVICE}")


# -------------------- Проверка данных --------------------

if not TRAIN_DIR.exists() or not TEST_DIR.exists():
    raise FileNotFoundError(
        "Не найдены папки с датасетом. Ожидаются data/seg_train и data/seg_test. "
        "Проверьте расположение распакованных файлов."
    )

# Для обучения используем небольшие случайные изменения изображений.
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# Один и тот же набор файлов загружается с разными преобразованиями
# для обучения и проверки.
all_train_aug = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
all_train_eval = datasets.ImageFolder(TRAIN_DIR, transform=eval_transform)
test_dataset = datasets.ImageFolder(TEST_DIR, transform=eval_transform)

class_names = all_train_aug.classes

if all_train_aug.classes != test_dataset.classes:
    raise ValueError(
        "Набор классов в seg_train и seg_test отличается. "
        "Проверьте названия папок классов."
    )

# Выделяем 15% обучающей выборки под валидацию.
val_size = max(1, int(0.15 * len(all_train_aug)))
train_size = len(all_train_aug) - val_size

split_generator = torch.Generator().manual_seed(SEED)
train_subset, val_subset = random_split(
    all_train_aug, [train_size, val_size], generator=split_generator
)

# Для валидации применяем преобразования без случайного отражения.
val_indices = val_subset.indices
val_subset = torch.utils.data.Subset(all_train_eval, val_indices)

train_loader = DataLoader(
    train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
val_loader = DataLoader(
    val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

print(f"Классы: {class_names}")
print(f"Обучающих изображений: {len(train_subset)}")
print(f"Валидационных изображений: {len(val_subset)}")
print(f"Тестовых изображений: {len(test_dataset)}")


# -------------------- Модель CNN --------------------

class CNN(nn.Module):
    def __init__(self, number_of_classes):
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
            nn.Linear(128, number_of_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


model = CNN(len(class_names)).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


# -------------------- Обучение и проверка --------------------

def run_epoch(loader, training):
    model.train() if training else model.eval()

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


history = {
    "train_loss": [],
    "val_loss": [],
    "train_acc": [],
    "val_acc": [],
}

best_val_acc = 0.0
best_model_path = OUTPUT_DIR / "best_model.pth"

for epoch in range(EPOCHS):
    train_loss, train_acc = run_epoch(train_loader, training=True)
    val_loss, val_acc = run_epoch(val_loader, training=False)

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), best_model_path)

    print(
        f"Эпоха {epoch + 1:02d}/{EPOCHS} | "
        f"loss train: {train_loss:.4f} | acc train: {train_acc:.3f} | "
        f"loss val: {val_loss:.4f} | acc val: {val_acc:.3f}"
    )

# Загружаем веса лучшей эпохи перед тестированием.
model.load_state_dict(torch.load(best_model_path, map_location=DEVICE, weights_only=True))


# -------------------- Графики обучения --------------------

epochs_range = range(1, EPOCHS + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_acc"], marker="o", label="Обучающая выборка")
plt.plot(epochs_range, history["val_acc"], marker="o", label="Валидационная выборка")
plt.xlabel("Эпоха")
plt.ylabel("Точность")
plt.title("Точность модели во время обучения")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "accuracy.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_loss"], marker="o", label="Обучающая выборка")
plt.plot(epochs_range, history["val_loss"], marker="o", label="Валидационная выборка")
plt.xlabel("Эпоха")
plt.ylabel("Потери")
plt.title("Функция потерь во время обучения")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "loss.png", dpi=150)
plt.close()


# -------------------- Тестирование модели --------------------

model.eval()
all_labels = []
all_predictions = []
all_probabilities = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)
        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.numpy().tolist())
        all_predictions.extend(predictions.cpu().numpy().tolist())
        all_probabilities.extend(probabilities.cpu().numpy().tolist())

test_accuracy = np.mean(np.array(all_labels) == np.array(all_predictions))
print(f"\nТочность на тестовой выборке: {test_accuracy:.4f}")

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0,
)
print("\nОтчёт классификации:")
print(report)

with open(OUTPUT_DIR / "classification_report.txt", "w", encoding="utf-8") as file:
    file.write(f"Точность на тестовой выборке: {test_accuracy:.4f}\n\n")
    file.write(report)

matrix = confusion_matrix(
    all_labels, all_predictions, labels=list(range(len(class_names)))
)
display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=class_names)
fig, ax = plt.subplots(figsize=(9, 8))
display.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
plt.title("Матрица ошибок классификации")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
plt.close()


# -------------------- Визуализация примеров --------------------

# Показываем до 12 тестовых изображений, включая правильные и ошибочные ответы.
count = min(12, len(test_dataset))
indices = random.sample(range(len(test_dataset)), count)
columns = 4
rows = (count + columns - 1) // columns

fig, axes = plt.subplots(rows, columns, figsize=(14, 3.6 * rows))
axes = np.array(axes).reshape(-1)

for ax in axes:
    ax.axis("off")

for ax, index in zip(axes, indices):
    image_tensor, true_label = test_dataset[index]

    with torch.no_grad():
        logits = model(image_tensor.unsqueeze(0).to(DEVICE))
        probabilities = torch.softmax(logits, dim=1)[0]
        predicted_label = int(probabilities.argmax().item())
        confidence = float(probabilities[predicted_label].item())

    # Возвращаем нормализованный тензор к диапазону [0, 1].
    image = image_tensor.permute(1, 2, 0).numpy()
    image = np.clip(image * 0.5 + 0.5, 0, 1)

    ax.imshow(image)
    correct = predicted_label == true_label
    result = "Верно" if correct else "Ошибка"
    ax.set_title(
        f"Истина: {class_names[true_label]}\n"
        f"Ответ: {class_names[predicted_label]}\n"
        f"Уверенность: {confidence:.1%} — {result}",
        fontsize=9,
    )
    ax.axis("off")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "prediction_examples.png", dpi=150)
plt.close()

# Сохраняем историю обучения для дальнейшего анализа.
np.savez(OUTPUT_DIR / "training_history.npz", **history)

print("\nРабота завершена. Результаты сохранены в папке outputs/:")
for path in sorted(OUTPUT_DIR.iterdir()):
    print(f" - {path}")
