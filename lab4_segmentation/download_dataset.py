
from pathlib import Path

from torchvision.datasets import OxfordIIITPet


DATA_DIR = Path("dataset")

DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Загрузка обучающей выборки...")

train_dataset = OxfordIIITPet(
    root=str(DATA_DIR),
    split="trainval",
    target_types="segmentation",
    download=True
)

print("Загрузка тестовой выборки...")

test_dataset = OxfordIIITPet(
    root=str(DATA_DIR),
    split="test",
    target_types="segmentation",
    download=True
)

print("\n========== РЕЗУЛЬТАТЫ ==========")
print("Обучающая выборка:", len(train_dataset))
print("Тестовая выборка:", len(test_dataset))

image, mask = train_dataset[0]

print("Размер изображения:", image.size)
print("Размер маски:", mask.size)
print("Режим изображения:", image.mode)
print("Режим маски:", mask.mode)

print("\nДатасет успешно загружен!")
