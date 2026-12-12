"""Проверка и графики сохранённых DDPM/DDIM-оценок по эпохам, без генерации."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .experiments import aggregate, write_csv


def summarize(roots, output, epochs=(50, 100, 150, 200), seeds=(42, 43, 44)):
    modes = [('ddim', 50), ('ddpm', 50), ('ddpm', 1000)]
    controls = ('version', 'weights_kind', 'count', 'split', 'batch_size', 'feature', 'normalize',
        'class_sampling', 'source_sha256', 'torch', 'cuda', 'device', 'gpu_name', 'timing', 'memory')
    model_controls = ('model', 'width', 'num_classes', 'class_ids', 'attention_8x8',
        'ema_decay', 'schedule', 'diffusion_steps', 'seed')
    reference, indices, environment = None, None, None
    hashes, observed, raw = {}, set(), []
    protocols = []
    for root in roots:
        protocols.extend(sorted(Path(root).rglob('protocol.json')))
    for path in protocols:
        protocol = json.loads(path.read_text())
        if not protocol.get('finished_utc'):
            raise ValueError(f'Незавершённое измерение: {path}')
        real = json.loads((path.parent / 'real_indices.json').read_text())
        versions = (path.parent / 'environment.txt').read_text()
        if reference is None:
            reference, indices, environment = protocol, real, versions
        if any(protocol.get(key) != reference.get(key) for key in controls):
            raise ValueError(f'Не совпадают протоколы: {path}')
        if any(protocol['config'].get(key) != reference['config'].get(key) for key in model_controls):
            raise ValueError(f'Не совпадают настройки модели: {path}')
        if real != indices or versions != environment:
            raise ValueError(f'Не совпадают реальные индексы или окружение: {path}')
        if len(real) != protocol['count'] or len(set(real)) != len(real):
            raise ValueError(f'Некорректный набор реальных изображений: {path}')
        epoch = protocol['checkpoint_epoch']
        if epoch not in epochs:
            raise ValueError(f'Неожиданная эпоха: {epoch}')
        digest = protocol['checkpoint_sha256']
        if epoch in hashes and hashes[epoch] != digest:
            raise ValueError(f'Разные веса внутри эпохи {epoch}')
        hashes[epoch] = digest
        expected = {(sampler, step, seed) for sampler in ('ddim', 'ddpm')
            for step in protocol[f'{sampler}_steps'] for seed in protocol['seeds']}
        local = set()
        with (path.parent / 'comparison.csv').open() as file:
            for row in csv.DictReader(file):
                sampler, step, seed = row['sampler'], int(row['steps']), int(row['seed'])
                key = (epoch, sampler, step, seed)
                if key in observed or (sampler, step, seed) in local:
                    raise ValueError(f'Повтор измерения: {key}')
                if ((sampler, step) not in modes or seed not in seeds
                        or int(row['count']) != protocol['count'] or row['split'] != protocol['split']):
                    raise ValueError(f'CSV не соответствует дизайну: {path}')
                local.add((sampler, step, seed))
                observed.add(key)
                raw.append({'epoch': epoch, 'experiment': f'epoch_{epoch:04d}',
                    'sampler': sampler, 'steps': step, 'seed': seed,
                    'count': int(row['count']), 'split': row['split'],
                    **{key: float(row[key]) for key in ('fid', 'seconds', 'seconds_per_image')},
                    'generation_extra_gpu_mb': float(row['generation_extra_gpu_mb'])
                        if row['generation_extra_gpu_mb'] else None})
        if local != expected:
            raise ValueError(f'Неполные измерения протокола: {path}')
    required = {(epoch, sampler, step, seed) for epoch in epochs for sampler, step in modes for seed in seeds}
    if observed != required:
        raise ValueError(f'Неполный дизайн: отсутствуют {sorted(required - observed)}')
    raw.sort(key=lambda row: (row['epoch'], row['sampler'], row['steps'], row['seed']))
    summary = []
    for epoch in epochs:
        summary.extend({'epoch': epoch, **row}
            for row in aggregate([row for row in raw if row['epoch'] == epoch]))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'raw.csv', raw)
    write_csv(output / 'summary.csv', summary)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for sampler, steps in modes:
        points = [row for row in summary if row['sampler'] == sampler and row['steps'] == steps]
        label = f'{sampler.upper()}-{steps}'
        x = [row['epoch'] for row in points]
        axes[0].errorbar(x, [row['fid_mean'] for row in points],
            yerr=[row['fid_std'] for row in points], marker='o', capsize=4, label=label)
        axes[1].errorbar(x, [row['seconds_per_image_mean'] for row in points],
            yerr=[row['seconds_per_image_std'] for row in points], marker='o', capsize=4, label=label)
    axes[0].set_ylabel('Validation FID (mean ± sample SD; lower is better)')
    axes[1].set_ylabel('GPU seconds / image (batch-amortized, log scale)')
    axes[1].set_yscale('log')
    for ax in axes:
        ax.set_xlabel('Completed training epoch')
        ax.set_xticks(epochs)
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle(f"Same conditional U-Net weights per epoch · {reference['count']} validation images\n"
        f'Generation seeds {list(seeds)}; SD is not a confidence interval')
    fig.tight_layout()
    for extension in ('png', 'svg'):
        fig.savefig(output / f'ddpm_ddim_by_epoch.{extension}', dpi=160)
    plt.close(fig)
    (output / 'study.json').write_text(json.dumps({'measurement_roots': [str(root) for root in roots],
        'epochs': list(epochs), 'seeds': list(seeds), 'checkpoint_sha256_by_epoch': hashes,
        'controls': {key: reference.get(key) for key in controls}, 'modes': modes,
        'note': 'Generation repeats, not independent training; SD, not CI.'}, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurements', nargs='+', required=True)
    parser.add_argument('--output', required=True, help='Новая папка сводки')
    args = parser.parse_args()
    for row in summarize(args.measurements, args.output):
        print(row)


if __name__ == '__main__':
    main()
