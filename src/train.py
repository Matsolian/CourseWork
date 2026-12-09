"""Запуск: python -m src.train --config configs/unet.json."""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.utils import save_image

from .data import make_loaders
from .diffusion import Diffusion
from .model import make_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, diffusion, device, seed, optimizer=None, deadline=None, progress=None):
    training = optimizer is not None
    model.train(training)
    # Одинаковые t и шум validation во всех эпохах; train меняется по эпохам.
    generator = torch.Generator(device=device).manual_seed(seed)
    total, seen = 0., 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            if training and deadline is not None and time.perf_counter() >= deadline:
                break
            images = images.to(device)
            t = torch.randint(diffusion.steps, (len(images),), device=device, generator=generator)
            noise = torch.randn(images.shape, device=device, generator=generator)
            noisy = diffusion.add_noise(images, t, noise)
            if model.class_embedding is not None:
                prediction = model(noisy, t, labels.to(device=device, dtype=torch.long))
            else:
                prediction = model(noisy, t)
            loss = F.mse_loss(prediction, noise)
            if not torch.isfinite(loss):
                raise RuntimeError('Loss стал NaN/Inf: проверь данные и learning rate')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                if progress is not None:
                    progress['optimizer_steps'] += 1
            total += loss.item() * len(images)
            seen += len(images)
    if seen == 0:
        return None
    return total / seen


def train(config, device, limit=None):
    set_seed(config['seed'])
    if config['epochs'] < 1 or config['patience'] < 1 or config['max_hours'] <= 0:
        raise ValueError('epochs, patience и max_hours должны быть положительными')
    checkpoint_epochs = config.get('checkpoint_epochs', [])
    if any(not isinstance(epoch, int) or not 1 <= epoch <= config['epochs'] for epoch in checkpoint_epochs):
        raise ValueError('checkpoint_epochs должны быть номерами эпох от 1 до epochs')
    output = Path(config['output_root']) / config['name']
    # Не перезаписываем чужие результаты и ранее обученные веса.
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    (output / 'environment.txt').write_text(subprocess.check_output(
        [sys.executable, '-m', 'pip', 'freeze'], text=True))
    train_loader, val_loader, train_idx, val_idx = make_loaders(
        config['data_root'], config['batch_size'], config['seed'], config['workers'], limit)
    np.savez(output / 'split.npz', train=train_idx, val=val_idx)
    model = make_model(config).to(device)
    diffusion = Diffusion(config['diffusion_steps'], config['schedule'], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=.5)
    parameters = sum(p.numel() for p in model.parameters())
    print(f'{device=}, параметров: {parameters:,}', flush=True)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    deadline = start + config['max_hours'] * 3600
    best, bad_epochs, history = float('inf'), 0, []
    progress = {'optimizer_steps': 0}
    stop_reason = 'epochs_completed'
    for epoch in range(1, config['epochs'] + 1):
        if time.perf_counter() >= deadline:
            stop_reason = 'time_budget'
            break
        train_loss = run_epoch(model, train_loader, diffusion, device,
            config['seed'] + epoch, optimizer, deadline, progress)
        if train_loss is None:
            stop_reason = 'time_budget'
            break
        val_loss = run_epoch(model, val_loader, diffusion, device, config['seed'] + 10000)
        lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        improved = val_loss < best
        if improved:
            best, bad_epochs = val_loss, 0
        else:
            bad_epochs += 1
        checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'config': config, 'epoch': epoch,
            'val_loss': val_loss, 'parameters': parameters,
            'optimizer_steps': progress['optimizer_steps']}
        torch.save(checkpoint, output / 'last.pt')
        if improved:
            torch.save(checkpoint, output / 'best.pt')
        if epoch in checkpoint_epochs:
            torch.save(checkpoint, output / f'epoch_{epoch:04d}.pt')
        row = {'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
            'lr': lr, 'seconds': time.perf_counter() - start,
            'optimizer_steps': progress['optimizer_steps']}
        history.append(row)
        with (output / 'history.csv').open('w') as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(history)
        print(row, flush=True)
        if config.get('early_stopping', True) and bad_epochs >= config['patience']:
            stop_reason = 'early_stopping'
            break
        if time.perf_counter() >= deadline:
            stop_reason = 'time_budget'
            break
    if not history:
        raise RuntimeError('Не выполнен ни один шаг обучения')
    for key in ('train_loss', 'val_loss'):
        plt.plot([r['epoch'] for r in history], [r[key] for r in history], label=key)
    plt.xlabel('Epoch')
    plt.ylabel('Noise MSE')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / 'loss.png')
    plt.close()
    model.load_state_dict(torch.load(output / 'best.pt', map_location=device, weights_only=True)['model'])
    model.eval()
    if model.class_embedding is not None:
        labels = torch.arange(16, device=device) % config['num_classes']
        def predict(images, t):
            return model(images, t, labels)
        (output / 'samples_classes.json').write_text(json.dumps(labels.tolist()))
    else:
        predict = model
    samples = diffusion.sample(predict, count=16, steps=50, seed=config['seed'])
    save_image((samples + 1) / 2, output / 'samples.png', nrow=4)
    summary = {'best_val_mse': best, 'epochs': len(history), 'parameters': parameters,
        'seconds': time.perf_counter() - start, 'device': device,
        'gpu_name': torch.cuda.get_device_name() if device == 'cuda' else None,
        'peak_gpu_mb': torch.cuda.max_memory_allocated() / 2**20 if device == 'cuda' else None,
        'optimizer_steps': progress['optimizer_steps'], 'stop_reason': stop_reason,
        'saved_epoch_checkpoints': [epoch for epoch in checkpoint_epochs if epoch <= len(history)],
        'smoke_test': limit is not None}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    return output


def smoke_name(output_root, name):
    """Повторная проверка не должна затирать предыдущие результаты."""
    base = name + '_smoke'
    candidate = base
    number = 2
    while (Path(output_root) / candidate).exists():
        candidate = f'{base}_{number}'
        number += 1
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--name', help='Имя новой папки эксперимента вместо name из JSON')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--smoke', action='store_true', help='1 эпоха, 64 изображения; не оценка качества')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.name:
        if Path(args.name).name != args.name or args.name in ('.', '..'):
            parser.error('--name должно быть именем папки без пути')
        config['name'] = args.name
    if args.smoke:
        config.update(name=smoke_name(config['output_root'], config['name']), epochs=1, batch_size=8)
        if 'checkpoint_epochs' in config:
            config['checkpoint_epochs'] = [1]
    output = Path(config['output_root']) / config['name']
    if output.exists():
        parser.error(f'Папка {output} уже существует. Укажи новое имя через --name; старые результаты сохранены.')
    print(f'Результаты будут сохранены в {output}', flush=True)
    print(train(config, args.device, limit=64 if args.smoke else None))


if __name__ == '__main__':
    main()
