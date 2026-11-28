
import torch

from torch.utils.data import DataLoader

from dataset import PetSegmentationDataset
from model import UNet


device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Устройство:", device)

dataset = PetSegmentationDataset()

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False
)

images, masks = next(iter(loader))

print("Размер изображений:", images.shape)
print("Размер масок:", masks.shape)
print("Классы масок:", torch.unique(masks))

model = UNet(
    in_channels=3,
    num_classes=3
).to(device)

images = images.to(device)

with torch.no_grad():
    output = model(images)

print("Размер выхода модели:", output.shape)

print(
    "Количество параметров:",
    sum(p.numel() for p in model.parameters())
)

print("\nПроверка модели завершена!")
