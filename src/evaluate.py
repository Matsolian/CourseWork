"""Сравнение конфигураций генерации. Validation по умолчанию, test — только финально."""

import argparse
import csv
import json
from pathlib import Path
import time

import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import datasets, transforms
from torchvision.utils import save_image

from .data import split_indices
from .diffusion import Diffusion
from .model import make_model


def evaluate(checkpoint_path, output, count=1000, split='val', device='cuda'):
    if count < 2 or count > (5000 if split == 'val' else 10000):
        raise ValueError('count должен быть от 2 до размера отложенной выборки')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model = make_model(config).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    diffusion = Diffusion(config['diffusion_steps'], config['schedule'], device)

    def generate(count, steps, sampler, seed, offset=0):
        if model.class_embedding is None:
            predict = model
        else:
            # Сбалансированная смесь классов для общего FID; не class-conditional FID.
            labels = torch.arange(offset, offset + count, device=device) % config['num_classes']
            def predict(images, t):
                return model(images, t, labels)
        return diffusion.sample(predict, count, steps, sampler, seed)
    real = datasets.CIFAR10(config['data_root'], train=split == 'val', download=True,
        transform=transforms.ToTensor())
    if split == 'val':
        _, indices = split_indices(real.targets, config['seed'])
    else:
        indices = list(range(len(real)))
    # Перемешиваем отложенные примеры, чтобы подвыборка не зависела от порядка файла.
    order = torch.randperm(len(indices), generator=torch.Generator().manual_seed(config['seed'])).tolist()
    indices = [int(indices[i]) for i in order[:count]]
    fid = FrechetInceptionDistance(feature=2048, normalize=True, reset_real_features=False).to(device)
    for offset in range(0, count, 64):
        images = torch.stack([real[i][0] for i in indices[offset:offset + 64]]).to(device)
        fid.update(images, real=True)
    results = []
    for sampler, step_counts in [('ddpm', [50, 100, 250, 1000]), ('ddim', [10, 25, 50, 100])]:
        for steps in step_counts:
            if steps > diffusion.steps:
                continue
            fid.reset()  # real features сохраняются, generated features очищаются
            generate(1, steps, sampler, config['seed'])  # прогрев
            if device == 'cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            seconds = 0.
            for offset in range(0, count, 64):
                start = time.perf_counter()
                images = generate(min(64, count - offset), steps,
                    sampler, config['seed'] + offset, offset)
                if device == 'cuda':
                    torch.cuda.synchronize()
                seconds += time.perf_counter() - start
                fid.update((images + 1) / 2, real=False)
                if offset == 0:
                    save_image((images[:16] + 1) / 2, output / f'{sampler}_{steps}.png', nrow=4)
            row = {'sampler': sampler, 'steps': steps, 'fid': float(fid.compute()),
                'count': count, 'split': split, 'seed': config['seed'],
                'seconds': seconds, 'seconds_per_image': seconds / count,
                'peak_gpu_mb': torch.cuda.max_memory_allocated() / 2**20 if device == 'cuda' else None}
            results.append(row)
            with (output / 'comparison.csv').open('w') as file:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
                writer.writerows(results)
            print(row, flush=True)
    (output / 'protocol.json').write_text(json.dumps({'checkpoint': str(checkpoint_path),
        'config': config, 'feature': 2048, 'normalize': True, 'device': device,
        'torch': torch.__version__,
        'class_sampling': 'cyclic 0..9, balanced mixture' if config.get('num_classes') else None,
        'note': 'FID на малой выборке смещён; сравнивать при одинаковом count'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output, args.count, args.split, args.device)
