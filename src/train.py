"""Запуск: python -m src.train --config configs/unet.json."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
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

from .data import conditional_class_ids, make_loaders
from .diffusion import Diffusion
from .ema import EMA
from .model import make_model
from .plot_training import plot_training


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, diffusion, device, seed, optimizer=None, deadline=None, progress=None, ema=None):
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
                if ema is not None:
                    ema.update(model)
                if progress is not None:
                    progress['optimizer_steps'] += 1
            total += loss.item() * len(images)
            seen += len(images)
    if seen == 0:
        return None
    return total / seen


def rng_state(loader):
    numpy = np.random.get_state()
    return {'python': random.getstate(),
        'numpy': (numpy[0], numpy[1].tolist(), numpy[2], numpy[3], numpy[4]),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'loader': loader.generator.get_state() if loader.generator is not None else None}


def restore_rng(state, loader):
    random.setstate(state['python'])
    numpy = state['numpy']
    np.random.set_state((numpy[0], np.array(numpy[1], dtype=np.uint32), *numpy[2:]))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])
    if state['loader'] is not None and loader.generator is not None:
        loader.generator.set_state(state['loader'].cpu())


def load_resume(path, config):
    """Продолжение только в новую папку и без скрытой смены гиперпараметров."""
    path = Path(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('weights_kind') == 'ema':
        raise ValueError('EMA-веса предназначены для оценки; продолжай обучение из обычного last.pt')
    allowed = {'name', 'output_root', 'epochs', 'checkpoint_epochs', 'early_stopping', 'max_hours'}
    original = checkpoint['config']
    changed = [key for key in set(original) | set(config)
        if key not in allowed and original.get(key) != config.get(key)]
    if changed:
        raise ValueError(f'При продолжении изменены управляющие настройки: {sorted(changed)}')
    if config['epochs'] <= checkpoint['epoch']:
        raise ValueError('epochs должно быть больше эпохи исходного checkpoint')
    with (path.parent / 'history.csv').open() as file:
        history = [{key: int(value) if key in ('epoch', 'optimizer_steps') else float(value)
            for key, value in row.items()} for row in csv.DictReader(file)]
    if [row['epoch'] for row in history] != list(range(1, checkpoint['epoch'] + 1)):
        raise ValueError('Для продолжения нужен last.pt с полной согласованной history.csv')
    if not (path.parent / 'best.pt').is_file():
        raise ValueError('Отсутствует исходный best.pt')
    return checkpoint, history


def train(config, device, limit=None, resume=None):
    set_seed(config['seed'])
    class_ids = conditional_class_ids(config)
    if config['epochs'] < 1 or config['patience'] < 1 or config['max_hours'] <= 0:
        raise ValueError('epochs, patience и max_hours должны быть положительными')
    scheduler_min_lr = config.get('scheduler_min_lr', 0.)
    if not 0 <= scheduler_min_lr <= config['lr']:
        raise ValueError('scheduler_min_lr должен быть от 0 до исходного lr')
    ema_decay = config.get('ema_decay')
    if ema_decay is not None and (isinstance(ema_decay, bool)
            or not isinstance(ema_decay, (int, float)) or not 0 < ema_decay < 1):
        raise ValueError('ema_decay должен быть числом строго между 0 и 1')
    checkpoint_epochs = config.get('checkpoint_epochs', [])
    if any(not isinstance(epoch, int) or not 1 <= epoch <= config['epochs'] for epoch in checkpoint_epochs):
        raise ValueError('checkpoint_epochs должны быть номерами эпох от 1 до epochs')
    if resume is not None and limit is not None:
        raise ValueError('Продолжение smoke-запуска не поддерживается')
    source, history = load_resume(resume, config) if resume is not None else (None, [])
    output = Path(config['output_root']) / config['name']
    # Не перезаписываем чужие результаты и ранее обученные веса.
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    (output / 'environment.txt').write_text(subprocess.check_output(
        [sys.executable, '-m', 'pip', 'freeze'], text=True))
    train_loader, val_loader, train_idx, val_idx = make_loaders(
        config['data_root'], config['batch_size'], config['seed'], config['workers'], limit, class_ids)
    if source is not None:
        with np.load(Path(resume).parent / 'split.npz') as split:
            if not np.array_equal(train_idx, split['train']) or not np.array_equal(val_idx, split['val']):
                raise ValueError('Индексы train/validation отличаются от исходного запуска')
    np.savez(output / 'split.npz', train=train_idx, val=val_idx)
    model = make_model(config).to(device)
    ema = EMA(model, ema_decay) if ema_decay is not None else None
    diffusion = Diffusion(config['diffusion_steps'], config['schedule'], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,
        patience=3, factor=.5, min_lr=scheduler_min_lr)
    parameters = sum(p.numel() for p in model.parameters())
    print(f'{device=}, параметров: {parameters:,}', flush=True)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    deadline = start + config['max_hours'] * 3600
    best, bad_epochs = float('inf'), 0
    progress = {'optimizer_steps': 0}
    start_epoch, previous_seconds = 0, 0.
    if source is not None:
        model.load_state_dict(source['model'])
        if ema is not None:
            ema.restore(source)
        optimizer.load_state_dict(source['optimizer'])
        scheduler.load_state_dict(source['scheduler'])
        start_epoch = source['epoch']
        best = min(row['val_loss'] for row in history)
        best_epoch = min(history, key=lambda row: row['val_loss'])['epoch']
        bad_epochs = start_epoch - best_epoch
        previous_seconds = history[-1]['seconds']
        progress['optimizer_steps'] = source.get('optimizer_steps', start_epoch * len(train_loader))
        shutil.copyfile(Path(resume).parent / 'best.pt', output / 'best.pt')
        shutil.copyfile(resume, output / f'epoch_{start_epoch:04d}.pt')
        if 'rng_state' in source:
            restore_rng(source['rng_state'], train_loader)
        metadata = {'source_checkpoint': str(Path(resume).resolve()),
            'source_sha256': hashlib.sha256(Path(resume).read_bytes()).hexdigest(),
            'source_epoch': start_epoch, 'rng_restored': 'rng_state' in source,
            'inherited_history_epochs': start_epoch,
            'optimizer_steps_inferred': 'optimizer_steps' not in source,
            'rng_note': 'Restored' if 'rng_state' in source else
                'Legacy checkpoint: RNG and shuffle restarted from training seed; not an exact uninterrupted trajectory.'}
        (output / 'resume.json').write_text(json.dumps(metadata, indent=2))
        print(f'Продолжение с эпохи {start_epoch}; RNG восстановлен: {metadata["rng_restored"]}', flush=True)
    stop_reason = 'epochs_completed'
    for epoch in range(start_epoch + 1, config['epochs'] + 1):
        if time.perf_counter() >= deadline:
            stop_reason = 'time_budget'
            break
        train_args = (model, train_loader, diffusion, device,
            config['seed'] + epoch, optimizer, deadline, progress)
        train_loss = run_epoch(*train_args, ema=ema) if ema is not None else run_epoch(*train_args)
        if train_loss is None:
            stop_reason = 'time_budget'
            break
        if time.perf_counter() >= deadline:
            # Не выдаём незавершённую эпоху за полноценный checkpoint.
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
            'optimizer_steps': progress['optimizer_steps'],
            'rng_state': rng_state(train_loader)}
        if ema is not None:
            checkpoint.update(ema_model=ema.model.state_dict(), ema_updates=ema.updates,
                ema_decay=ema.decay, weights_kind='raw')
        torch.save(checkpoint, output / 'last.pt')
        if improved:
            torch.save(checkpoint, output / 'best.pt')
        if epoch in checkpoint_epochs:
            torch.save(checkpoint, output / f'epoch_{epoch:04d}.pt')
            if ema is not None:
                # Оценочные EMA-веса: не приписываем им val_loss обычной модели
                # и не добавляем optimizer, который обновлял другую копию весов.
                averaged = {'model': ema.model.state_dict(), 'config': config,
                    'epoch': epoch, 'parameters': parameters,
                    'optimizer_steps': progress['optimizer_steps'],
                    'weights_kind': 'ema', 'ema_decay': ema.decay, 'ema_updates': ema.updates,
                    'source_checkpoint': str(output / f'epoch_{epoch:04d}.pt')}
                torch.save(averaged, output / f'epoch_{epoch:04d}_ema.pt')
        row = {'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
            'lr': lr, 'seconds': previous_seconds + time.perf_counter() - start,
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
    plot_training(output, output / 'training_plots')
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
        'saved_epoch_checkpoints': sorted(int(path.stem.split('_')[1]) for path in output.glob('epoch_*.pt')
            if not path.stem.endswith('_ema')),
        'resumed_from_epoch': start_epoch, 'new_epochs': len(history) - start_epoch,
        'smoke_test': limit is not None}
    if ema is not None:
        summary.update(ema_decay=ema.decay, ema_updates=ema.updates,
            ema_note='Fixed decay from initialization, after each optimizer step; no warmup or debiasing')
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
    parser.add_argument('--resume', help='Исходный last.pt; продолжение только в новую папку')
    args = parser.parse_args()
    if args.resume and args.smoke:
        parser.error('--resume нельзя сочетать с --smoke')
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
    print(train(config, args.device, limit=64 if args.smoke else None, resume=args.resume))


if __name__ == '__main__':
    main()
