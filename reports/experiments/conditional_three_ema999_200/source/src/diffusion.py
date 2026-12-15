"""Прямое зашумление и обратные переходы DDPM / DDIM.

Сеть отделена от семплера: predict можно реализовать через PyTorch или ONNX.
"""

import math

import torch


class Diffusion:
    def __init__(self, steps=1000, schedule='linear', device='cpu'):
        if steps < 2:
            raise ValueError('Нужно хотя бы 2 шага диффузии')
        self.steps = steps
        self.device = device
        if schedule == 'linear':
            betas = torch.linspace(1e-4, .02, steps, device=device)
        elif schedule == 'cosine':
            times = torch.linspace(0, 1, steps + 1, device=device)
            curve = torch.cos((times + .008) / 1.008 * math.pi / 2) ** 2
            betas = (1 - curve[1:] / curve[:-1]).clamp(max=.999)
        else:
            raise ValueError('schedule должен быть linear или cosine')
        self.alpha_bar = torch.cumprod(1 - betas, dim=0)

    def add_noise(self, x0, t, noise):
        a = self.alpha_bar[t][:, None, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    @torch.inference_mode()
    def sample(self, predict, count=16, steps=50, sampler='ddim', seed=42):
        if sampler not in ('ddpm', 'ddim'):
            raise ValueError('sampler должен быть ddpm или ddim')
        if not 1 <= steps <= self.steps or count < 1:
            raise ValueError('Некорректное число шагов или изображений')
        generator = torch.Generator(device=self.device).manual_seed(seed)
        x = torch.randn((count, 3, 32, 32), device=self.device, generator=generator)
        # Включаем самый шумный шаг. Последний переход ведёт к чистому x0.
        times = torch.linspace(self.steps - 1, 0, steps).long().tolist()
        for i, t in enumerate(times):
            previous = times[i + 1] if i + 1 < len(times) else -1
            a = self.alpha_bar[t]
            a_prev = self.alpha_bar[previous] if previous >= 0 else torch.ones_like(a)
            t_batch = torch.full((count,), t, device=self.device, dtype=torch.long)
            noise_pred = predict(x, t_batch)
            x0 = ((x - (1 - a).sqrt() * noise_pred) / a.sqrt()).clamp(-1, 1)
            # После clipping пересчитываем epsilon для согласованного перехода.
            noise_pred = (x - a.sqrt() * x0) / (1 - a).sqrt()
            # DDPM: posterior variance и для пропущенных шагов (respacing).
            # DDIM: eta=0, то есть детерминированный переход.
            variance = ((1 - a_prev) / (1 - a) * (1 - a / a_prev)).clamp(min=0)
            sigma = variance.sqrt() if sampler == 'ddpm' else torch.zeros_like(a)
            direction = (1 - a_prev - sigma.square()).clamp(min=0).sqrt()
            x = a_prev.sqrt() * x0 + direction * noise_pred
            if previous >= 0 and sampler == 'ddpm':
                x = x + sigma * torch.randn(x.shape, device=self.device, generator=generator)
        return x.clamp(-1, 1)
