"""Загрузка CIFAR-10 и то же стратифицированное разбиение, что в EDA."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR_CLASSES = (
    'Самолёт', 'Автомобиль', 'Птица', 'Кошка', 'Олень',
    'Собака', 'Лягушка', 'Лошадь', 'Корабль', 'Грузовик',
)


def split_indices(labels, seed=42):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    val = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(labels == cls), 500, replace=False)
        for cls in range(10)
    ]))
    train = np.setdiff1d(np.arange(len(labels)), val)
    return train, val


def make_loaders(root, batch_size, seed=42, workers=0, limit=None):
    # Отдельные объекты: случайное отражение не попадёт в validation.
    normalize = [transforms.ToTensor(), transforms.Normalize((.5,) * 3, (.5,) * 3)]
    train_data = datasets.CIFAR10(root, train=True, download=True, transform=
        transforms.Compose([transforms.RandomHorizontalFlip()] + normalize))
    val_data = datasets.CIFAR10(root, train=True, download=False,
        transform=transforms.Compose(normalize))
    train_idx, val_idx = split_indices(train_data.targets, seed)
    if limit is not None:
        if limit < 1:
            raise ValueError('limit должен быть положительным')
        # Только для smoke-теста, не для сравнения качества.
        train_idx = np.random.default_rng(seed).permutation(train_idx)[:limit]
        val_idx = np.random.default_rng(seed).permutation(val_idx)[:limit]
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(Subset(train_data, train_idx), batch_size=batch_size,
        shuffle=True, num_workers=workers, generator=generator)
    val = DataLoader(Subset(val_data, val_idx), batch_size=batch_size,
        shuffle=False, num_workers=workers)
    return train, val, train_idx, val_idx
