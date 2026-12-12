"""Загрузка CIFAR-10 и то же стратифицированное разбиение, что в EDA."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR_CLASSES = (
    'Самолёт', 'Автомобиль', 'Птица', 'Кошка', 'Олень',
    'Собака', 'Лягушка', 'Лошадь', 'Корабль', 'Грузовик',
)


def validate_class_ids(class_ids):
    if (not isinstance(class_ids, (list, tuple)) or not class_ids
            or any(type(value) is not int or not 0 <= value < 10 for value in class_ids)
            or len(set(class_ids)) != len(class_ids)):
        raise ValueError('class_ids должны быть непустым списком различных CIFAR-ID от 0 до 9')
    return list(class_ids)


def conditional_class_ids(config):
    """CIFAR-ID в порядке внутренних меток embedding (0..num_classes-1)."""
    count = config.get('num_classes')
    if count is None:
        if config.get('class_ids') is not None:
            raise ValueError('Для class_ids нужно указать num_classes')
        return None
    if type(count) is not int or not 1 <= count <= 10:
        raise ValueError('num_classes должно быть целым числом от 1 до 10')
    if count != 10 and config.get('class_ids') is None:
        raise ValueError('Для подмножества классов явно укажи class_ids')
    ids = validate_class_ids(config.get('class_ids', list(range(10))))
    if len(ids) != count:
        raise ValueError('Число class_ids должно совпадать с num_classes')
    return ids


def split_indices(labels, seed=42):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    val = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(labels == cls), 500, replace=False)
        for cls in range(10)
    ]))
    train = np.setdiff1d(np.arange(len(labels)), val)
    return train, val


def make_loaders(root, batch_size, seed=42, workers=0, limit=None, class_ids=None):
    if class_ids is not None:
        class_ids = validate_class_ids(class_ids)
    # Отдельные объекты: случайное отражение не попадёт в validation.
    normalize = [transforms.ToTensor(), transforms.Normalize((.5,) * 3, (.5,) * 3)]
    train_data = datasets.CIFAR10(root, train=True, download=True, transform=
        transforms.Compose([transforms.RandomHorizontalFlip()] + normalize))
    val_data = datasets.CIFAR10(root, train=True, download=False,
        transform=transforms.Compose(normalize))
    train_idx, val_idx = split_indices(train_data.targets, seed)
    if class_ids is not None:
        # Сначала исходный split, затем фильтрация: прежние validation-примеры
        # выбранных классов не могут попасть в новое обучение.
        targets = np.asarray(train_data.targets)
        train_idx = train_idx[np.isin(targets[train_idx], class_ids)]
        val_idx = val_idx[np.isin(targets[val_idx], class_ids)]
        mapping = {cifar_id: local_id for local_id, cifar_id in enumerate(class_ids)}
        train_data.target_transform = mapping.__getitem__
        val_data.target_transform = mapping.__getitem__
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
