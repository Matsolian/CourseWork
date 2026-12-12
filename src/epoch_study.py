"""FID по сохранённым эпохам одной U-Net, без повторного обучения."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from .evaluate import evaluate
from .experiments import aggregate, write_csv


def epoch_study(run, output, count=1000, seeds=(42, 43, 44), device='cuda'):
    run, output = Path(run), Path(output)
    # Обычные и EMA-веса одной эпохи нельзя смешивать в кривой эффекта эпох.
    checkpoints = sorted(path for path in run.glob('epoch_*.pt') if not path.stem.endswith('_ema'))
    if not checkpoints:
        raise FileNotFoundError('Нет epoch_*.pt. Сначала обучи configs/unet_epochs.json; best.pt/last.pt не заменяют историю весов.')
    output.mkdir(parents=True, exist_ok=False)
    raw, summaries = [], []
    for path in checkpoints:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        epoch = checkpoint['epoch']
        optimizer_steps = checkpoint.get('optimizer_steps')
        del checkpoint
        measured = evaluate(path, output / 'measurements' / path.stem, count=count,
            seeds=seeds, ddpm_steps=[], ddim_steps=[50], device=device)
        rows = [{'experiment': path.stem, **row} for row in measured]
        raw.extend({'epoch': epoch, **row} for row in rows)
        summary = aggregate(rows)[0]
        summaries.append({'epoch': epoch, 'optimizer_steps': optimizer_steps, **summary})
        write_csv(output / 'raw.csv', raw)
        write_csv(output / 'fid_by_epoch.csv', summaries)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.errorbar([row['epoch'] for row in summaries], [row['fid_mean'] for row in summaries],
            yerr=[row['fid_std'] or 0 for row in summaries], marker='o', capsize=4)
        ax.set_xlabel('Training epoch')
        ax.set_ylabel('Validation FID (mean ± sample SD)')
        ax.set_title('Fixed sampler: DDIM-50; same data and generation seeds')
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(output / 'fid_by_epoch.png', dpi=150)
        plt.close(fig)
    (output / 'study.json').write_text(json.dumps({'run': str(run), 'count': count,
        'seeds': list(seeds), 'sampler': 'ddim', 'steps': 50, 'split': 'val',
        'criterion_proposal': 'practical plateau: <2 FID points improvement for 3 subsequent checkpoints; inspect SD and LR changes',
        'warning': 'Best epoch cannot be extrapolated beyond evaluated budget. No test-set tuning.'}, indent=2))
    print(f'FID по эпохам: {output / "fid_by_epoch.csv"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='runs/unet_epochs')
    parser.add_argument('--output', required=True)
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    epoch_study(args.run, args.output, args.count, args.seeds, args.device)
