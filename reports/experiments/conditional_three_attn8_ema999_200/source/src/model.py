"""Две сети предсказания шума: простая CNN и U-Net с временным входом."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import conditional_class_ids


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        frequencies = torch.exp(-math.log(10000) * torch.arange(width // 2) / (width // 2 - 1))
        self.register_buffer('frequencies', frequencies)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):
        angles = t.float()[:, None] * self.frequencies[None, :]
        return self.mlp(torch.cat([angles.sin(), angles.cos()], dim=1))


class Block(nn.Module):
    def __init__(self, in_channels, out_channels, time_width):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.time = nn.Linear(time_width, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, time):
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.time(time)[:, :, None, None]
        h = self.norm2(self.conv2(F.silu(h)))
        return F.silu(h + self.skip(x))


class NoiseCNN(nn.Module):
    """Baseline: все свёртки работают на 32×32, нет encoder/decoder."""

    def __init__(self, width=32, num_classes=None):
        super().__init__()
        self.time = TimeEmbedding(width)
        self.class_embedding = nn.Embedding(num_classes, width) if num_classes else None
        self.input = Block(3, width, width)
        self.middle = Block(width, width, width)
        self.output = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, x, t, labels=None):
        time = self.time(t)
        if self.class_embedding is not None:
            if labels is None:
                raise ValueError('Условной модели нужны метки классов')
            time = time + self.class_embedding(labels)
        return self.output(self.middle(self.input(x, time), time))


class SpatialAttention(nn.Module):
    """Одна голова self-attention по пространственным позициям + residual."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.projection = nn.Conv2d(channels, channels, 1)
        # Изначально блок — identity, без изменения масштаба основного сигнала.
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x):
        batch, channels, height, width = x.shape
        q, k, v = self.qkv(self.norm(x)).flatten(2).chunk(3, dim=1)
        weights = torch.bmm(q.transpose(1, 2), k) * channels ** -.5
        weights = weights.softmax(dim=-1)
        h = torch.bmm(v, weights.transpose(1, 2)).reshape(batch, channels, height, width)
        return x + self.projection(h)


class UNet(nn.Module):
    def __init__(self, width=64, num_classes=None, attention_8x8=False):
        super().__init__()
        self.time = TimeEmbedding(width)
        self.class_embedding = nn.Embedding(num_classes, width) if num_classes else None
        self.enc1 = Block(3, width, width)
        self.enc2 = Block(width, width * 2, width)
        self.bottom = Block(width * 2, width * 4, width)
        self.dec2 = Block(width * 6, width * 2, width)
        self.dec1 = Block(width * 3, width, width)
        self.output = nn.Conv2d(width, 3, 3, padding=1)
        # Общие слои и их RNG остаются такими же, как у старой U-Net.
        # Новые веса не сдвигают RNG случайных аугментаций обучения.
        if attention_8x8:
            with torch.random.fork_rng(devices=[]):
                self.attention = SpatialAttention(width * 4)
        else:
            self.attention = nn.Identity()

    def forward(self, x, t, labels=None):
        time = self.time(t)
        if self.class_embedding is not None:
            if labels is None:
                raise ValueError('Условной модели нужны метки классов')
            time = time + self.class_embedding(labels)
        e1 = self.enc1(x, time)                         # [B, w, 32, 32]
        e2 = self.enc2(F.avg_pool2d(e1, 2), time)       # [B, 2w, 16, 16]
        h = self.bottom(F.avg_pool2d(e2, 2), time)      # [B, 4w, 8, 8]
        h = self.attention(h)                         # 64 пространственные позиции
        h = F.interpolate(h, scale_factor=2, mode='nearest')
        h = self.dec2(torch.cat([h, e2], dim=1), time)
        h = F.interpolate(h, scale_factor=2, mode='nearest')
        h = self.dec1(torch.cat([h, e1], dim=1), time)
        return self.output(h)                          # [B, 3, 32, 32]


def make_model(config):
    width = config['width']
    num_classes = config.get('num_classes')
    conditional_class_ids(config)
    attention = config.get('attention_8x8', False)
    if type(attention) is not bool:
        raise ValueError('attention_8x8 должно быть true или false')
    if width < 8 or width % 8:
        raise ValueError('width должен быть положительным числом, кратным 8')
    if config['model'] == 'cnn':
        if attention:
            raise ValueError('attention_8x8 поддерживается только U-Net')
        return NoiseCNN(width, num_classes)
    if config['model'] == 'unet':
        return UNet(width, num_classes, attention_8x8=attention)
    raise ValueError('model должен быть cnn или unet')
