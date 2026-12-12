"""Графики сохранённого обучения без изменения логов и весов."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_training(run, output):
    run, output = Path(run), Path(output)
    with (run / 'history.csv').open() as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError('История обучения пуста')
    epochs = [int(row['epoch']) for row in rows]
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = sorted({int(path.stem.split('_')[1]) for path in run.glob('epoch_*.pt')})
    shutil.copyfile(run / 'history.csv', output / 'history.csv')
    metadata = {'run': str(run), 'history_sha256': hashlib.sha256((run / 'history.csv').read_bytes()).hexdigest(),
        'epochs': epochs, 'checkpoint_epochs': checkpoints, 'smoothing': None,
        'metric': 'raw model noise MSE, not FID; not EMA model loss',
        'full_loss_axis': 'starts at zero', 'late_loss_axis': 'autoscaled, not necessarily zero'}
    (output / 'plot_metadata.json').write_text(json.dumps(metadata, indent=2))

    def annotate(ax):
        for epoch in checkpoints:
            ax.axvline(epoch, color='gray', alpha=.35, linewidth=.8, linestyle='--')
        ax.set_xlabel('Completed training epoch')
        ax.grid(alpha=.25)

    def save(fig, name):
        fig.tight_layout()
        for extension in ('png', 'svg'):
            fig.savefig(output / f'{name}.{extension}', dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for key, label in [('train_loss', 'Train'), ('val_loss', 'Validation')]:
        axes[0].plot(epochs, [float(row[key]) for row in rows], label=label, linewidth=1.2)
    axes[0].set_ylabel('Noise MSE (not FID)')
    axes[0].set_ylim(bottom=0)
    axes[0].legend()
    axes[0].set_title(f'{run.name}: saved training history (no smoothing)')
    axes[1].step(epochs, [float(row['lr']) for row in rows], where='post', color='tab:green')
    positive_lr = any(float(row['lr']) > 0 for row in rows)
    if positive_lr:
        axes[1].set_yscale('log')
    axes[1].set_ylabel('Learning rate (log scale)' if positive_lr else 'Learning rate')
    for ax in axes:
        annotate(ax)
    save(fig, 'training')

    late = [row for row in rows if int(row['epoch']) >= 50]
    if late:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for key, label in [('train_loss', 'Train'), ('val_loss', 'Validation')]:
            ax.plot([int(row['epoch']) for row in late], [float(row[key]) for row in late],
                label=label, linewidth=1.2)
        for epoch in checkpoints:
            row = next((row for row in late if int(row['epoch']) == epoch), None)
            if row is not None:
                value = float(row['val_loss'])
                ax.scatter(epoch, value, color='tab:orange', zorder=3)
                ax.annotate(f'{epoch}: {value:.6f}', (epoch, value),
                    xytext=(0, 10), textcoords='offset points', ha='center', fontsize=8)
        annotate(ax)
        ax.margins(x=.08, y=.2)
        ax.set_ylabel('Noise MSE (not FID)')
        ax.set_title(f'Epochs 50–{epochs[-1]}: checkpoints on validation curve; no smoothing')
        ax.legend()
        save(fig, 'loss_late')
    return output


def plot_training_comparison(runs, output):
    """Наложение исходных кривых разных конфигураций, без изменения их логов."""
    output = Path(output)
    histories, hashes, combined = {}, {}, []
    for run in map(Path, runs):
        if run.name in histories:
            raise ValueError('Имена сравниваемых запусков должны различаться')
        with (run / 'history.csv').open() as file:
            rows = list(csv.DictReader(file))
        if not rows:
            raise ValueError('История обучения пуста')
        histories[run.name] = rows
        hashes[run.name] = hashlib.sha256((run / 'history.csv').read_bytes()).hexdigest()
        combined.extend({'experiment': run.name, **row} for row in rows)
    if not histories:
        raise ValueError('Нужен хотя бы один запуск')
    output.mkdir(parents=True, exist_ok=False)
    fields = list(dict.fromkeys(key for row in combined for key in row))
    with (output / 'comparison.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(combined)
    (output / 'plot_metadata.json').write_text(json.dumps({
        'history_sha256': hashes, 'smoothing': None,
        'metric': 'raw model train/validation noise MSE, not FID or EMA loss',
        'full_loss_axis': 'starts at zero', 'late_loss_axis': 'autoscaled'}, indent=2))
    for start, filename in [(1, 'comparison_training'), (50, 'comparison_late')]:
        fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
        found = False
        for name, rows in histories.items():
            selected = [row for row in rows if int(row['epoch']) >= start]
            if not selected:
                continue
            found = True
            epochs = [int(row['epoch']) for row in selected]
            for ax, key in zip(axes[:2], ('train_loss', 'val_loss')):
                ax.plot(epochs, [float(row[key]) for row in selected], label=name)
            axes[2].step(epochs, [float(row['lr']) for row in selected], where='post', label=name)
        if not found:
            plt.close(fig)
            continue
        for ax, title in zip(axes, ('Train noise MSE (not FID)', 'Validation noise MSE (not FID)', 'Learning rate')):
            ax.set_ylabel(title)
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
        if any(float(row['lr']) > 0 for rows in histories.values() for row in rows):
            axes[2].set_yscale('log')
        axes[2].set_xlabel('Completed training epoch')
        if start == 1:
            axes[0].set_ylim(bottom=0)
            axes[1].set_ylim(bottom=0)
        axes[0].set_title(f'Saved raw-model curves from epoch {start}; no smoothing')
        fig.tight_layout()
        for extension in ('png', 'svg'):
            fig.savefig(output / f'{filename}.{extension}', dpi=160)
        plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True, help='Новая папка графиков')
    args = parser.parse_args()
    print(plot_training(args.run, args.output))


if __name__ == '__main__':
    main()
