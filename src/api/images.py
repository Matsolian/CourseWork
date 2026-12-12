"""Перевод изображений в RGB-батч и PNG для браузера."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image
from torchvision.utils import make_grid


def image_to_batch(image):
    """PIL RGB → float32 [1,3,H,W] в [0,1], без изменения пикселей."""
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255.


def encode_grid(images, padding=2):
    grid = make_grid(images, nrow=4, padding=padding)
    pixels = (grid.permute(1, 2, 0).numpy().clip(0, 1) * 255).round().astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()
