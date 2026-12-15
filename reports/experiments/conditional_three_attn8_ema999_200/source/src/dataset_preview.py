"""Настоящие CIFAR-10 validation-примеры для визуального просмотра SR."""

import numpy as np
from torchvision import datasets

from .data import split_indices


def load_validation_examples(root):
    # Ничего не скачиваем из браузера и не обращаемся к test.
    dataset = datasets.CIFAR10(root, train=True, download=False)
    _, validation = split_indices(dataset.targets, seed=42)
    targets = np.asarray(dataset.targets)
    by_class = {class_id: validation[targets[validation] == class_id].tolist()
                for class_id in range(10)}
    return dataset, by_class
