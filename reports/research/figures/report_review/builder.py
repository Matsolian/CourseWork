"""Оформление сохранённых результатов: только чтение CSV/JSON, без обучения.

Запуск из корня: .venv/bin/python reports/research/build_report_figures.py
Для повторения укажи новую папку через --output; перезапись запрещена.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {}


def remember(path):
    path = ROOT / path
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read_csv(path):
    with remember(path).open() as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(remember(path).read_text())


def save_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, folder, name):
    fig.tight_layout()
    for extension in ('png', 'svg'):
        fig.savefig(folder / f'{name}.{extension}', dpi=160, metadata={'Date': None} if extension == 'svg' else None)
    plt.close(fig)


def training_plot(output, name, runs, title, resume_epoch=None):
    folder = output / name
    folder.mkdir()
    histories = [(run, label, read_csv(f'runs/{run}/history.csv')) for run, label in runs]
    save_csv(folder / 'history.csv', [{'run': run, 'label': label, **row}
        for run, label, rows in histories for row in rows])
    for first_epoch, filename in [(1, 'training'), (50, 'late')]:
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        for run, label, rows in histories:
            selected = [row for row in rows if int(row['epoch']) >= first_epoch]
            epochs = [int(row['epoch']) for row in selected]
            for ax, key in zip(axes[:2], ('train_loss', 'val_loss')):
                ax.plot(epochs, [float(row[key]) for row in selected], label=label, linewidth=1.2)
            axes[2].step(epochs, [float(row['lr']) for row in selected], where='post', label=label)
        for ax, label in zip(axes, ('MSE шума: обучение', 'MSE шума: валидация', 'Learning rate (лог. шкала)')):
            ax.set_ylabel(label)
            ax.grid(alpha=.25)
            if resume_epoch is not None:
                ax.axvline(resume_epoch, color='black', linestyle='--', linewidth=1,
                    label=f'Продолжение после эпохи {resume_epoch}')
                if first_epoch == 1:
                    ax.axvspan(1, resume_epoch, color='gray', alpha=.08)
            ax.legend(fontsize=8)
        axes[2].set_yscale('log')
        axes[2].set_xlabel('Завершённая эпоха обучения')
        if first_epoch == 1:
            for ax in axes[:2]:
                ax.set_ylim(bottom=0)
        axes[0].set_title(title + ('\nПолная история; без сглаживания' if first_epoch == 1 else '\nС эпохи 50; увеличенный диапазон MSE, без сглаживания'))
        save_figure(fig, folder, filename)


def fid_plot(output, name, entries, title):
    folder = output / name
    folder.mkdir()
    values, protocols, indices, raw = [], [], [], []
    for label, path in entries:
        rows = read_csv(path + '/comparison.csv')
        protocol = read_json(path + '/protocol.json')
        protocols.append(protocol)
        indices.append(read_json(path + '/real_indices.json'))
        assert len(rows) == 3 and {int(row['seed']) for row in rows} == {42, 43, 44}
        assert all(row['sampler'] == 'ddim' and int(row['steps']) == 50 for row in rows)
        samples = [float(row['fid']) for row in rows]
        values.append({'label': label, 'mean': statistics.mean(samples), 'sd': statistics.stdev(samples)})
        raw.extend({'configuration': label, **row} for row in rows)
    for protocol, real in zip(protocols, indices):
        for key in ('count', 'split', 'seeds', 'batch_size', 'ddim_steps', 'ddpm_steps',
                    'feature', 'normalize', 'class_sampling', 'source_sha256'):
            assert protocol[key] == protocols[0][key], (name, key)
        assert real == indices[0]
    save_csv(folder / 'raw.csv', raw)
    save_csv(folder / 'summary.csv', values)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar([row['label'] for row in values], [row['mean'] for row in values],
        yerr=[row['sd'] for row in values], capsize=5, color=['#64748b', '#b45309', '#2563eb'][:len(values)])
    for bar, row in zip(bars, values):
        ax.annotate(f"{row['mean']:.2f} ± {row['sd']:.2f}", (bar.get_x() + bar.get_width()/2, row['mean'] + row['sd']),
            xytext=(0, 7), textcoords='offset points', ha='center')
    ax.set_ylim(0, max(row['mean'] + row['sd'] for row in values) * 1.2)
    ax.set_ylabel('FID ↓ — среднее и выборочное SD повторов генерации')
    ax.set_title(title + f"\nDDIM-50, {protocols[0]['count']} validation, seed 42/43/44, без SR")
    ax.grid(axis='y', alpha=.2)
    save_figure(fig, folder, 'fid')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='reports/research/figures/report_review')
    output = ROOT / parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, output / 'builder.py')
    groups = [
        ('initial', [('baseline', 'Простая CNN'), ('unet', 'U-Net, linear'), ('cosine', 'U-Net, cosine')], 'Первые обучения: CNN и U-Net'),
        ('matched50', [('unet', 'Без условия класса'), ('conditional_unet_matched50', 'С условием класса')], 'Согласованные запуски на 50 эпох'),
        ('epochs200', [('conditional_unet_epochs200', 'Одна продолженная U-Net')], 'Продолжение обучения: 50 → 200 эпох'),
        ('lr_floor', [('conditional_lr_control200', 'Без нижнего предела lr'), ('conditional_lr_floor200', 'Минимальный lr = 1e-5')], 'Проверка нижнего предела learning rate'),
        ('three_classes', [('conditional_three_classes200', 'Самолёт, автомобиль, корабль')], 'Отдельная задача на трёх классах'),
        ('ema9999', [('conditional_three_ema200', 'Обычная модель; EMA накапливается отдельно')], 'Обучение с накоплением EMA = 0.9999'),
        ('ema999', [('conditional_three_ema999_200', 'Обычная модель; EMA накапливается отдельно')], 'Обучение с накоплением EMA = 0.999'),
        ('attention', [('conditional_three_ema999_200', 'Без attention, EMA = 0.999'), ('conditional_three_attn8_ema999_200', 'Attention 8×8, EMA = 0.999')], 'Добавление одного attention-блока на 8×8'),
    ]
    for name, runs, title in groups:
        training_plot(output, name, runs, title, resume_epoch=50 if name == 'epochs200' else None)
        print('Training graphs:', name)
    experiments = 'reports/experiments/'
    fid_plot(output, 'lr_fid', [('Без нижнего предела lr', experiments + 'conditional_lr_floor200/control'),
        ('Минимальный lr = 1e-5', experiments + 'conditional_lr_floor200/floor')], 'Десять классов: изменение нижнего предела lr')
    fid_plot(output, 'ema_fid', [('Обычные веса', experiments + 'conditional_three_ema999_200/raw'),
        ('EMA = 0.9999', experiments + 'conditional_three_ema200/ema'),
        ('EMA = 0.999', experiments + 'conditional_three_ema999_200/ema')], 'Три класса: выбор EMA-весов')
    fid_plot(output, 'attention_fid', [('Без attention', experiments + 'conditional_three_attn8_ema999_200/control'),
        ('Attention 8×8', experiments + 'conditional_three_attn8_ema999_200/attention')], 'Три класса: конфигурация с attention')
    run_names = list(dict.fromkeys(run for _, runs, _ in groups for run, _ in runs))
    summary = []
    for name in run_names:
        config = read_json(f'runs/{name}/config.json')
        result = read_json(f'runs/{name}/summary.json')
        history = read_csv(f'runs/{name}/history.csv')
        train_size = 4500 * len(config.get('class_ids', list(range(10))))
        inferred_steps = ((train_size + config['batch_size'] - 1) // config['batch_size']) * len(history)
        summary.append({'run': name, 'epochs': len(history), 'parameters': result['parameters'],
            'optimizer_steps': result.get('optimizer_steps', inferred_steps),
            'steps_source': 'saved' if 'optimizer_steps' in result else 'calculated from split size and batch',
            'resumed_from_epoch': result.get('resumed_from_epoch', 0),
            'train_loss_last': history[-1]['train_loss'], 'val_loss_last': history[-1]['val_loss'],
            'lr_last': history[-1]['lr'], 'seconds': result['seconds']})
    save_csv(output / 'training_runs.csv', summary)
    (output / 'provenance.json').write_text(json.dumps({'new_training': False, 'new_generation': False,
        'source_sha256': SOURCES, 'note': 'Derived plots only; raw-model MSE is not FID or EMA validation loss; SD is not CI.'}, indent=2))
    print('Saved:', output)


if __name__ == '__main__':
    main()
