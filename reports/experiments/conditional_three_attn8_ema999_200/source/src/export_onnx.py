"""Экспорт только предсказателя шума, не всего цикла диффузии."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .model import make_model
from .data import CIFAR_CLASSES, conditional_class_ids


def export(checkpoint_path, output):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    class_ids = conditional_class_ids(config)
    model = make_model(config).eval()
    model.load_state_dict(checkpoint['model'])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError('Выбери новое имя ONNX: существующая модель не перезаписывается')
    x, t = torch.randn(1, 3, 32, 32), torch.tensor([500], dtype=torch.long)
    conditional = model.class_embedding is not None
    inputs = (x, t, torch.tensor([0], dtype=torch.long)) if conditional else (x, t)
    input_names = ['image', 'timestep', 'class_id'] if conditional else ['image', 'timestep']
    dynamic_axes = {name: {0: 'batch'} for name in input_names + ['noise']}
    torch.onnx.export(model, inputs, str(output), opset_version=17,
        input_names=input_names, output_names=['noise'],
        dynamic_axes=dynamic_axes,
        dynamo=False)
    session = ort.InferenceSession(str(output), providers=['CPUExecutionProvider'])
    max_error = 0.
    for batch in (1, 4, 8):
        for timestep in (0, config['diffusion_steps'] // 2, config['diffusion_steps'] - 1):
            x = torch.randn(batch, 3, 32, 32)
            t = torch.full((batch,), timestep, dtype=torch.long)
            # Проверяем все внутренние метки, а не только экспортный пример.
            for class_id in range(len(class_ids)) if conditional else [None]:
                feed = {'image': x.numpy(), 'timestep': t.numpy()}
                inputs = (x, t)
                if conditional:
                    labels = torch.full((batch,), class_id, dtype=torch.long)
                    feed['class_id'] = labels.numpy()
                    inputs = (x, t, labels)
                with torch.inference_mode():
                    expected = model(*inputs).numpy()
                actual = session.run(None, feed)[0]
                error = float(np.abs(actual - expected).max())
                if not np.isfinite(error) or error > 1e-3:
                    raise RuntimeError(f'ONNX не прошёл проверку: {error=}')
                max_error = max(max_error, error)
    metadata = {'config': config, 'max_abs_error': max_error, 'opset': 17,
        'input': 'float32 [B,3,32,32], range [-1,1]; int64 timestep [B]',
        'output': 'predicted noise float32 [B,3,32,32]',
        'checkpoint': str(checkpoint_path), 'epoch': checkpoint['epoch'],
        'weights_kind': checkpoint.get('weights_kind', 'raw'),
        'ema_decay': checkpoint.get('ema_decay'), 'ema_updates': checkpoint.get('ema_updates')}
    if conditional:
        metadata['input'] += f'; int64 class_id [B], local values 0..{len(class_ids) - 1}'
        metadata['classes'] = [CIFAR_CLASSES[i] for i in class_ids]
        metadata['class_ids'] = class_ids
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print(f'Экспорт: {output}; максимальная ошибка: {max_error:.8f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', default='models/unet.onnx')
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    export(args.checkpoint, args.output)
