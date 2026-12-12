"""EMA — отдельная копия весов для генерации, без влияния на optimizer."""

from copy import deepcopy

import torch


class EMA:
    def __init__(self, model, decay):
        if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not 0 < decay < 1:
            raise ValueError('ema_decay должен быть числом строго между 0 и 1')
        self.decay = float(decay)
        # deepcopy не инициализирует новую сеть и не расходует RNG.
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        for average, parameter in zip(self.model.parameters(), model.parameters()):
            average.mul_(self.decay).add_(parameter.detach(), alpha=1 - self.decay)
        # Постоянные buffers (например, частоты time embedding) не усредняем.
        for average, buffer in zip(self.model.buffers(), model.buffers()):
            average.copy_(buffer)
        self.updates += 1

    def restore(self, checkpoint):
        if checkpoint.get('ema_decay') != self.decay or 'ema_model' not in checkpoint:
            raise ValueError('Исходный checkpoint не содержит согласованного состояния EMA')
        if (type(checkpoint.get('ema_updates')) is not int
                or checkpoint['ema_updates'] != checkpoint.get('optimizer_steps')):
            raise ValueError('Число обновлений EMA не совпадает с optimizer_steps')
        self.model.load_state_dict(checkpoint['ema_model'])
        self.updates = checkpoint['ema_updates']
