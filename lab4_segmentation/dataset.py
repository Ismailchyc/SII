
import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


class PetSegmentationDataset(Dataset):
    def __init__(
        self,
        root="dataset",
        split="trainval",
        image_size=128,
        indices=None
    ):
        self.dataset = OxfordIIITPet(
            root=root,
            split=split,
            target_types="segmentation",
            download=False
        )

        self.indices = (
            list(range(len(self.dataset)))
            if indices is None
            else list(indices)
        )

        self.image_size = image_size

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, mask = self.dataset[
            self.indices[index]
        ]

        image = TF.resize(
            image,
            [self.image_size, self.image_size],
            interpolation=InterpolationMode.BILINEAR
        )

        mask = TF.resize(
            mask,
            [self.image_size, self.image_size],
            interpolation=InterpolationMode.NEAREST
        )

        image = TF.to_tensor(image)

        image = TF.normalize(
            image,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        mask = np.array(mask, dtype=np.uint8)

        # Исходные значения:
        # 1 - животное
        # 2 - граница
        # 3 - фон
        #
        # Новые индексы:
        # 0 - животное
        # 1 - граница
        # 2 - фон

        mask = mask.astype(np.int64) - 1

        mask = torch.from_numpy(mask)

        return image, mask
