"""Сравнение конфигураций генерации. Validation по умолчанию, test — только финально."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import datasets, transforms
from torchvision.utils import save_image

from .data import conditional_class_ids, split_indices
from .diffusion import Diffusion
from .model import make_model


def evaluate(checkpoint_path, output, count=1000, split='val', device='cuda',
             seeds=None, ddpm_steps=None, ddim_steps=None, batch_size=64):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    class_ids = conditional_class_ids(config)
    real_class_ids = class_ids if class_ids is not None else list(range(10))
    max_count = len(real_class_ids) * (500 if split == 'val' else 1000)
    if count < 2 or count > max_count:
        raise ValueError(f'count должен быть от 2 до размера отложенного подмножества ({max_count})')
    seeds = list(seeds) if seeds is not None else [config['seed']]
    ddpm_steps = list(ddpm_steps) if ddpm_steps is not None else [50, 100, 250, 1000]
    ddim_steps = list(ddim_steps) if ddim_steps is not None else [10, 25, 50, 100]
    if batch_size < 1 or not seeds or not (ddpm_steps or ddim_steps):
        raise ValueError('Нужны положительный batch_size, seeds и хотя бы один семплер')
    if any(seed < 0 or seed > 2**32 - 1 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Seed должны быть различными целыми числами в диапазоне 0..2^32-1')
    for steps in ddpm_steps + ddim_steps:
        if not 1 <= steps <= config['diffusion_steps']:
            raise ValueError('Число шагов должно быть от 1 до diffusion_steps')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    protocol = {'version': 2, 'started_utc': started, 'checkpoint': str(checkpoint_path),
        'checkpoint_epoch': checkpoint['epoch'], 'config': config, 'count': count, 'split': split,
        'weights_kind': checkpoint.get('weights_kind', 'raw'),
        'ema_decay': checkpoint.get('ema_decay'), 'ema_updates': checkpoint.get('ema_updates'),
        'seeds': seeds, 'batch_size': batch_size, 'ddpm_steps': ddpm_steps, 'ddim_steps': ddim_steps,
        'feature': 2048, 'normalize': True, 'device': device,
        'gpu_name': torch.cuda.get_device_name() if device == 'cuda' else None,
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'class_sampling': (f'cyclic local 0..{len(class_ids) - 1}; CIFAR IDs {class_ids}; balanced when count divisible by num_classes'
            if class_ids is not None else None),
        'class_ids': real_class_ids,
        'timing': 'sampling only; synchronize CUDA before and after every measured batch; PNG/FID excluded',
        'memory': 'peak_gpu_mb includes resident Inception; generation_extra_gpu_mb is peak minus allocated memory before sampling',
        'note': 'FID на малой выборке смещён; повторы seed оценивают разброс генерации, не независимого обучения'}
    protocol['source_sha256'] = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
        for name in ('evaluate.py', 'diffusion.py', 'model.py', 'data.py')}
    with Path(checkpoint_path).open('rb') as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
        protocol['checkpoint_sha256'] = digest.hexdigest()
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
    (output / 'environment.txt').write_text(subprocess.check_output(
        [sys.executable, '-m', 'pip', 'freeze'], text=True))
    model = make_model(config).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    diffusion = Diffusion(config['diffusion_steps'], config['schedule'], device)

    def generate(count, steps, sampler, seed, offset=0):
        if model.class_embedding is None:
            predict = model
        else:
            # Локальные метки embedding; не исходные CIFAR-ID.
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
    indices = [int(i) for i in indices if real.targets[i] in real_class_ids]
    # Перемешиваем отложенные примеры, чтобы подвыборка не зависела от порядка файла.
    order = torch.randperm(len(indices), generator=torch.Generator().manual_seed(config['seed'])).tolist()
    indices = [int(indices[i]) for i in order[:count]]
    (output / 'real_indices.json').write_text(json.dumps(indices))
    fid = FrechetInceptionDistance(feature=2048, normalize=True, reset_real_features=False).to(device)
    for offset in range(0, count, batch_size):
        images = torch.stack([real[i][0] for i in indices[offset:offset + batch_size]]).to(device)
        fid.update(images, real=True)
        del images
    results = []
    for sampler, step_counts in [('ddpm', ddpm_steps), ('ddim', ddim_steps)]:
        for steps in step_counts:
            for seed in seeds:
                fid.reset()  # real features сохраняются, generated features очищаются
                warmup = generate(min(batch_size, count), steps, sampler, seed)
                del warmup
                seconds, peak_mb, extra_mb = 0., 0., 0.
                for offset in range(0, count, batch_size):
                    if device == 'cuda':
                        # Не включаем незавершённые операции предыдущего FID в таймер.
                        torch.cuda.synchronize()
                        baseline_bytes = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    images = generate(min(batch_size, count - offset), steps,
                        sampler, seed + offset, offset)
                    if device == 'cuda':
                        torch.cuda.synchronize()
                    seconds += time.perf_counter() - start
                    if device == 'cuda':
                        peak_bytes = torch.cuda.max_memory_allocated()
                        peak_mb = max(peak_mb, peak_bytes / 2**20)
                        extra_mb = max(extra_mb, (peak_bytes - baseline_bytes) / 2**20)
                    fid.update((images + 1) / 2, real=False)
                    if offset == 0:
                        save_image((images[:16] + 1) / 2,
                            output / f'{sampler}_{steps}_seed{seed}.png', nrow=4)
                    del images
                row = {'sampler': sampler, 'steps': steps, 'fid': float(fid.compute()),
                    'count': count, 'split': split, 'seed': seed,
                    'seconds': seconds, 'seconds_per_image': seconds / count,
                    'peak_gpu_mb': peak_mb if device == 'cuda' else None,
                    'generation_extra_gpu_mb': extra_mb if device == 'cuda' else None}
                results.append(row)
                temporary = output / 'comparison.tmp'
                with temporary.open('w') as file:
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    writer.writeheader()
                    writer.writerows(results)
                temporary.replace(output / 'comparison.csv')
                print(row, flush=True)
    protocol['finished_utc'] = datetime.now(timezone.utc).isoformat()
    protocol['rows'] = len(results)
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--seeds', nargs='+', type=int, help='Повторы генерации, например 42 43 44')
    parser.add_argument('--ddpm-steps', nargs='*', type=int, default=None)
    parser.add_argument('--ddim-steps', nargs='*', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    evaluate(args.checkpoint, args.output, args.count, args.split, args.device,
        args.seeds, args.ddpm_steps, args.ddim_steps, args.batch_size)
