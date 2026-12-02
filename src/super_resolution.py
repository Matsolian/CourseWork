"""Компактная готовая Real-ESRGAN ×4: 32×32 RGB → 128×128 RGB.

Архитектура адаптирована из Real-ESRGAN (Xintao Wang, BSD-3-Clause).
Источник и текст лицензии: docs/third_party/Real-ESRGAN-LICENSE.txt.
PyTorch нужен только при подготовке ONNX; веб-сервер использует ONNX Runtime.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS_URL = ('https://github.com/xinntao/Real-ESRGAN/releases/download/'
               'v0.2.5.0/realesr-general-x4v3.pth')
DEFAULT_PATH = Path(__file__).resolve().parent.parent / 'models/super_resolution.onnx'


class SRVGGNetCompact(nn.Module):
    """Свёртки в низком разрешении, PixelShuffle ×4 и остаточная связь."""

    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(3, 64, 3, padding=1), nn.PReLU(64)]
        for _ in range(32):
            layers.extend([nn.Conv2d(64, 64, 3, padding=1), nn.PReLU(64)])
        layers.append(nn.Conv2d(64, 3 * 4 * 4, 3, padding=1))
        # Индексы body совпадают с именами параметров официальных весов.
        self.body = nn.Sequential(*layers)
        self.upsampler = nn.PixelShuffle(4)

    def forward(self, images):
        details = self.upsampler(self.body(images))
        base = F.interpolate(images, scale_factor=4, mode='nearest')
        return details + base


def prepare(output=DEFAULT_PATH):
    """Однократная загрузка официальных весов и проверенный экспорт в ONNX."""
    output = Path(output)
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError(f'{output} или его JSON уже существует; выбери другой --output')
    output.parent.mkdir(parents=True, exist_ok=True)
    weights_path = output.parent / 'realesr-general-x4v3.pth'
    if not weights_path.exists():
        # Загрузка только явной командой, никогда при старте веб-сервера.
        temporary = weights_path.with_suffix('.pth.part')
        torch.hub.download_url_to_file(WEIGHTS_URL, str(temporary))
        temporary.replace(weights_path)
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=True)
    weights = checkpoint['params_ema'] if 'params_ema' in checkpoint else checkpoint['params']
    model = SRVGGNetCompact().eval()
    model.load_state_dict(weights, strict=True)
    generator = torch.Generator().manual_seed(42)
    sample = torch.rand(1, 3, 32, 32, generator=generator)
    # Публикуем готовую модель только после проверки, чтобы API не загрузил пол-файла.
    temporary_onnx = output.with_suffix('.pending.onnx')
    torch.onnx.export(model, sample, str(temporary_onnx), opset_version=17,
        input_names=['image'], output_names=['upscaled'],
        dynamic_axes={'image': {0: 'batch'}, 'upscaled': {0: 'batch'}}, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(temporary_onnx), sess_options=options,
        providers=['CPUExecutionProvider'])
    max_error = 0.
    for count in (1, 4):
        images = torch.rand(count, 3, 32, 32, generator=generator)
        with torch.inference_mode():
            expected = model(images).numpy()
        actual = session.run(['upscaled'], {'image': images.numpy()})[0]
        error = float(np.abs(actual - expected).max())
        if actual.shape != (count, 3, 128, 128) or not np.isfinite(error) or error > 1e-3:
            raise RuntimeError(f'SR ONNX не прошёл проверку: {error=}, shape={actual.shape}')
        max_error = max(max_error, error)
    metadata = {'model': 'realesr-general-x4v3', 'source': WEIGHTS_URL,
        'weights_sha256': hashlib.sha256(weights_path.read_bytes()).hexdigest(),
        'scale': 4, 'input': 'RGB float32 [B,3,32,32], range [0,1]',
        'output': 'RGB float32 [B,3,128,128], clamp to [0,1]',
        'max_abs_error': max_error, 'opset': 17,
        'note': 'Pretrained external model, not trained as part of the DDPM experiments'}
    temporary_onnx.replace(output)
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print(f'Super-resolution готова: {output}; максимальная ошибка ONNX: {max_error:.8f}')


def upscale(session, images):
    """Обрабатываем каждую картинку отдельно, до сборки сетки и добавления рамок."""
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 4 or images.shape[1:] != (3, 32, 32) or len(images) == 0:
        raise ValueError('SR ожидает RGB-изображения [B,3,32,32]')
    if not np.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError('SR ожидает конечные пиксели в диапазоне [0,1]')
    results = []
    for image in images:
        result = session.run(['upscaled'], {'image': image[None]})[0]
        if result.shape != (1, 3, 128, 128) or not np.isfinite(result).all():
            raise RuntimeError('Некорректный выход SR-модели')
        results.append(result[0].clip(0, 1))
    return np.stack(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(DEFAULT_PATH))
    args = parser.parse_args()
    torch.set_num_threads(4)
    prepare(args.output)
