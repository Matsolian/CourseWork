"""Графики сохранённого обучения без изменения логов и весов."""

import argparse
import csv
from pathlib import Path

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
    checkpoints = [int(path.stem.split('_')[1]) for path in sorted(run.glob('epoch_*.pt'))]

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
    axes[0].legend()
    axes[0].set_title(f'{run.name}: saved training history (no smoothing)')
    axes[1].step(epochs, [float(row['lr']) for row in rows], where='post', color='tab:green')
    axes[1].set_yscale('log')
    axes[1].set_ylabel('Learning rate (log scale)')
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True, help='Новая папка графиков')
    args = parser.parse_args()
    print(plot_training(args.run, args.output))


if __name__ == '__main__':
    main()
