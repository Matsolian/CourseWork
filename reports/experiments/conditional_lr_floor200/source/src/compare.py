"""Свести результаты завершённых экспериментов в одну таблицу."""

import argparse
import csv
import json
from pathlib import Path


def compare(root, output):
    rows = []
    for name in ('baseline', 'unet', 'cosine', 'conditional_unet'):
        folder = Path(root) / name
        if not (folder / 'summary.json').exists():
            print(f'Пропуск {name}: обучение ещё не завершено')
            continue
        config = json.loads((folder / 'config.json').read_text())
        summary = json.loads((folder / 'summary.json').read_text())
        evaluation = Path(root) / f'{name}_eval' / 'comparison.csv'
        row = {'experiment': name, 'model': config['model'], 'width': config['width'],
            'num_classes': config.get('num_classes'),
            'schedule': config['schedule'], 'lr': config['lr'], 'batch_size': config['batch_size'],
            'epochs': summary['epochs'], 'parameters': summary['parameters'],
            'val_mse': summary['best_val_mse'], 'train_hours': summary['seconds'] / 3600,
            'fid_ddim_50': None, 'fid_count': None, 'generation_seconds_per_image': None}
        if evaluation.exists():
            with evaluation.open() as file:
                for result in csv.DictReader(file):
                    if result['sampler'] == 'ddim' and result['steps'] == '50':
                        row.update(fid_ddim_50=result['fid'], fid_count=result['count'],
                            generation_seconds_per_image=result['seconds_per_image'])
        rows.append(row)
    if not rows:
        raise ValueError('Нет завершённых экспериментов для сравнения')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='runs')
    parser.add_argument('--output', default='reports/experiments.csv')
    args = parser.parse_args()
    compare(args.root, args.output)
