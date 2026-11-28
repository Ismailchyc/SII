
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from torchvision.datasets import OxfordIIITPet


dataset = OxfordIIITPet(
    root="dataset",
    split="trainval",
    target_types="segmentation",
    download=False
)

fig, axes = plt.subplots(3, 3, figsize=(12, 12))

for i in range(3):
    image, mask = dataset[i]

    image = np.array(image)
    mask = np.array(mask)

    print(f"\nИзображение {i + 1}")
    print("Размер:", image.shape)
    print("Уникальные значения маски:", np.unique(mask))

    axes[i, 0].imshow(image)
    axes[i, 0].set_title("Исходное изображение")

    axes[i, 1].imshow(mask, cmap="gray")
    axes[i, 1].set_title("Маска сегментации")

    axes[i, 2].imshow(image)
    axes[i, 2].imshow(mask, cmap="jet", alpha=0.5)
    axes[i, 2].set_title("Наложение маски")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()

Path("results").mkdir(exist_ok=True)

plt.savefig("results/dataset_examples.png", dpi=150)
plt.show()

print("\nПримеры сохранены в results/dataset_examples.png")
