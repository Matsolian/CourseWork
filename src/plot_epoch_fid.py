"""Сводка FID по уже измеренным checkpoint: без генерации и переобучения."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .experiments import aggregate, write_csv


def plot_epoch_fid(measurements, output):
    measurements, output = Path(measurements), Path(output)
    raw, summaries, reference, reference_indices = [], [], None, None
    controls = ('version', 'weights_kind', 'count', 'split', 'seeds', 'batch_size', 'ddpm_steps',
        'ddim_steps', 'feature', 'normalize', 'class_sampling', 'source_sha256',
        'torch', 'cuda', 'device', 'gpu_name')
    model_controls = ('model', 'width', 'num_classes', 'class_ids', 'attention_8x8',
        'ema_decay', 'schedule', 'diffusion_steps', 'seed')
    for folder in sorted(measurements.glob('epoch_*')):
        protocol = json.loads((folder / 'protocol.json').read_text())
        indices = json.loads((folder / 'real_indices.json').read_text())
        if not protocol.get('finished_utc'):
            raise ValueError(f'Измерение не завершено: {folder}')
        if reference is None:
            reference, reference_indices = protocol, indices
        if any(protocol.get(key) != reference.get(key) for key in controls):
            raise ValueError(f'Различаются протоколы FID: {folder}')
        if any(protocol['config'].get(key) != reference['config'].get(key) for key in model_controls):
            raise ValueError(f'Различаются настройки модели: {folder}')
        if indices != reference_indices:
            raise ValueError(f'Различаются validation-индексы: {folder}')
        if protocol['ddpm_steps'] or protocol['ddim_steps'] != [50]:
            raise ValueError('Ожидался единый протокол DDIM-50')
        with (folder / 'comparison.csv').open() as file:
            measured = list(csv.DictReader(file))
        if sorted(int(row['seed']) for row in measured) != sorted(protocol['seeds']):
            raise ValueError(f'Неполный набор seed: {folder}')
        epoch = protocol['checkpoint_epoch']
        rows = []
        for row in measured:
            if (row['sampler'] != 'ddim' or int(row['steps']) != 50
                    or int(row['count']) != protocol['count'] or row['split'] != protocol['split']):
                raise ValueError(f'CSV не соответствует протоколу: {folder}')
            rows.append({'experiment': folder.name, 'sampler': row['sampler'],
                'steps': int(row['steps']), 'seed': int(row['seed']),
                'count': int(row['count']), 'split': row['split'],
                **{key: float(row[key]) for key in ('fid', 'seconds', 'seconds_per_image')},
                'generation_extra_gpu_mb': float(row['generation_extra_gpu_mb'])
                    if row['generation_extra_gpu_mb'] else None})
        raw.extend({'epoch': epoch, **row} for row in rows)
        summaries.append({'epoch': epoch, **aggregate(rows)[0]})
    if not summaries:
        raise ValueError('Нет завершённых измерений')
    if len({row['epoch'] for row in summaries}) != len(summaries):
        raise ValueError('Номера эпох повторяются')
    summaries.sort(key=lambda row: row['epoch'])
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'raw.csv', raw)
    write_csv(output / 'fid_by_epoch.csv', summaries)
    fig, ax = plt.subplots(figsize=(9, 5))
    epochs = [row['epoch'] for row in summaries]
    values = [row['fid_mean'] for row in summaries]
    ax.errorbar(epochs, values, yerr=[row['fid_std'] or 0 for row in summaries],
        marker='o', capsize=5, label='Mean ± sample SD (generation seeds)')
    for row in summaries:
        sd = row['fid_std'] or 0
        ax.annotate(f"{row['fid_mean']:.2f} ± {sd:.2f}",
            (row['epoch'], row['fid_mean']), xytext=(0, 12),
            textcoords='offset points', ha='center', fontsize=9)
    ax.set_xlabel('Completed training epoch')
    ax.set_ylabel('Validation FID (lower is better)')
    ax.set_xticks(epochs)
    ax.set_title(f"Conditional U-Net · DDIM-50 · {reference['count']} real / generated images\n"
        f"Generation seeds {reference['seeds']}; SD is not a confidence interval")
    ax.grid(alpha=.25)
    ax.margins(x=.14, y=.2)
    ax.legend()
    fig.tight_layout()
    for extension in ('png', 'svg'):
        fig.savefig(output / f'fid_by_epoch.{extension}', dpi=160)
    plt.close(fig)
    (output / 'study.json').write_text(json.dumps({
        'measurements': str(measurements), 'protocol': {key: reference.get(key) for key in controls},
        'epochs': epochs, 'warning': 'Generation repeats, not independent training; SD, not CI.'},
        indent=2))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurements', required=True)
    parser.add_argument('--output', required=True, help='Новая папка сводки')
    args = parser.parse_args()
    for row in plot_epoch_fid(args.measurements, args.output):
        print(row)


if __name__ == '__main__':
    main()
