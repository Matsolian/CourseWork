"""Воспроизводимое сравнение уже обученных моделей для этапа 3."""

import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import numpy as np

from .evaluate import evaluate
from .comparison import require_same_controls


def write_csv(path, rows):
    with Path(path).open('w') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    groups = {}
    for row in rows:
        key = (row['experiment'], row['sampler'], row['steps'])
        groups.setdefault(key, []).append(row)
    result = []
    for (experiment, sampler, steps), repeats in groups.items():
        fids = [row['fid'] for row in repeats]
        times = [row['seconds_per_image'] for row in repeats]
        memory = [row['generation_extra_gpu_mb'] for row in repeats if row['generation_extra_gpu_mb'] is not None]
        result.append({'experiment': experiment, 'sampler': sampler, 'steps': steps,
            'repeats': len(repeats), 'fid_mean': statistics.mean(fids),
            'fid_std': statistics.stdev(fids) if len(fids) > 1 else None,
            'seconds_per_image_mean': statistics.mean(times),
            'seconds_per_image_std': statistics.stdev(times) if len(times) > 1 else None,
            'generation_extra_gpu_mb_max': max(memory) if memory else None})
    return result


def make_figures(output, summaries):
    names = list(dict.fromkeys(row['experiment'] for row in summaries))
    for name in names:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for sampler in ('ddpm', 'ddim'):
            points = sorted([row for row in summaries if row['experiment'] == name and row['sampler'] == sampler], key=lambda row: row['steps'])
            if not points:
                continue
            axes[0].errorbar([row['steps'] for row in points], [row['fid_mean'] for row in points],
                yerr=[row['fid_std'] or 0 for row in points], marker='o', capsize=3, label=sampler.upper())
            axes[1].errorbar([row['seconds_per_image_mean'] for row in points], [row['fid_mean'] for row in points],
                yerr=[row['fid_std'] or 0 for row in points], marker='o', capsize=3, label=sampler.upper())
            for row in points:
                axes[1].annotate(str(row['steps']), (row['seconds_per_image_mean'], row['fid_mean']), xytext=(4, 5), textcoords='offset points', fontsize=8)
        axes[0].set_xlabel('Network calls / sampling steps')
        axes[0].set_xscale('log')
        axes[1].set_xlabel('Batch-amortized seconds per image (GPU)')
        for ax in axes:
            ax.set_ylabel('Validation FID (mean ± sample SD)')
            ax.grid(alpha=.25)
            ax.legend()
        fig.suptitle(name)
        fig.tight_layout()
        fig.savefig(output / f'{name}_sampling.png', dpi=150)
        plt.close(fig)
    comparison = [row for row in summaries if row['sampler'] == 'ddim' and row['steps'] == 50]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([row['experiment'] for row in comparison], [row['fid_mean'] for row in comparison],
        yerr=[row['fid_std'] or 0 for row in comparison], capsize=4)
    ax.set_ylabel('Validation FID (mean ± sample SD)')
    ax.set_title('Fixed sampler: DDIM, 50 steps')
    fig.tight_layout()
    fig.savefig(output / 'models_ddim50.png', dpi=150)
    plt.close(fig)


def write_report(output, summaries, training, count, seeds, checkpoint_kind='last'):
    lines = ['# Этап 3: обучение и эксперименты', '',
        '## Протокол', '',
        f'CIFAR-10 validation; {count} реальных и {count} сгенерированных изображений на оценку; '
        f'Inception 2048, TorchMetrics FID. Seed генерации: {seeds}. Меньший FID лучше.',
        'Повторы используют одни обученные веса: это разброс генерации, а не независимого обучения. '
        'Показывается среднее ± выборочное стандартное отклонение, не доверительный интервал.',
        'SR отключена. Test не используется. Модели оцениваются последовательно, не одновременно.', '',
        '## Эксперимент 1: CNN baseline и выбор U-Net', '',
        'Сравниваются модели на linear schedule, с одинаковым бюджетом обучения и семплером DDIM-50. '
        'Меняются архитектура и число параметров; это сравнение конфигураций, не изолированное исследование одного слоя.', '',
        '## Эксперимент 2: расписание шума', '',
        'Сравниваются unet (linear) и cosine при одной архитектуре, одинаковых исходных lr, seed, batch и числе эпох. '
        'Критерий — FID, а не сравнение noise MSE разных расписаний.', '',
        '| Модель | Эпох обучено | Выбрана эпоха | Параметры | Лучший val MSE |',
        '| --- | ---: | ---: | ---: | ---: |']
    for row in training:
        lines.append(f"| {row['experiment']} | {row['epochs']} | {row['checkpoint_epoch']} | {row['parameters']} | {row['best_val_mse']:.6f} |")
    checkpoint_note = ('Использованы last.pt: одинаковый фактически выполненный бюджет и одинаковая выбранная эпоха. '
                       'Входные конфигурации, split и траектории learning rate проверены до оценки.'
                       if checkpoint_kind == 'last' else
                       'Использованы best.pt, выбранные по validation MSE. Это сравнение правила выбора конфигураций, '
                       'а не строго одинаковой выбранной эпохи. Оно не изолирует эффект длительности обучения.')
    lines += ['', checkpoint_note, '',
        '### Сравнение при DDIM-50', '',
        '| Модель | FID, среднее ± SD | Время на изображение, с |', '| --- | ---: | ---: |']
    for row in summaries:
        if row['sampler'] == 'ddim' and row['steps'] == 50:
            sd = f"{row['fid_std']:.2f}" if row['fid_std'] is not None else 'нет повторов'
            lines.append(f"| {row['experiment']} | {row['fid_mean']:.2f} ± {sd} | {row['seconds_per_image_mean']:.6f} |")
    lines += ['', '![Сравнение моделей](models_ddim50.png)', '',
        '## Эксперимент 3: DDPM против DDIM и число шагов', '',
        'Внутри каждой модели используются одни и те же веса и начальные seed. DDIM eta=0. '
        'DDPM при сокращении числа шагов использует respacing; DDPM-1000 — полный обратный процесс. '
        'Для равного бюджета вызовов отдельно сопоставляются 50 и 100 шагов.', '',
        '| Модель | Семплер | Шаги | FID, среднее ± SD | Время/изображение, с | Доп. память генерации, МиБ |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in summaries:
        sd = f"{row['fid_std']:.2f}" if row['fid_std'] is not None else 'нет повторов'
        memory = row['generation_extra_gpu_mb_max']
        memory_text = f'{memory:.2f}' if memory is not None else 'не измерено'
        lines.append(f"| {row['experiment']} | {row['sampler'].upper()} | {row['steps']} | {row['fid_mean']:.2f} ± {sd} | {row['seconds_per_image_mean']:.6f} | {memory_text} |")
    for name in dict.fromkeys(row['experiment'] for row in summaries):
        lines += ['', f'![{name}: шаги и стоимость генерации]({name}_sampling.png)']
    lines += ['', '## Наблюдения по данным', '']
    fixed = {row['experiment']: row for row in summaries if row['sampler'] == 'ddim' and row['steps'] == 50}
    if 'baseline' in fixed and 'unet' in fixed:
        difference = fixed['unet']['fid_mean'] - fixed['baseline']['fid_mean']
        lines.append(f'- U-Net минус CNN по среднему FID DDIM-50: **{difference:+.2f} пункта**. Отрицательное значение означает меньший FID U-Net.')
    if 'unet' in fixed and 'cosine' in fixed:
        difference = fixed['cosine']['fid_mean'] - fixed['unet']['fid_mean']
        lines.append(f'- Cosine минус linear по среднему FID DDIM-50: **{difference:+.2f} пункта**. Это наблюдение для текущего бюджета обучения, не универсальный закон.')
    for name in dict.fromkeys(row['experiment'] for row in summaries):
        points = [row for row in summaries if row['experiment'] == name]
        best = min(points, key=lambda row: row['fid_mean'])
        lines.append(f"- {name}: минимальный измеренный средний FID **{best['fid_mean']:.2f}** у {best['sampler'].upper()}-{best['steps']}. Выбор сделан на validation, а не test.")
    lines += ['', '## Ограничения и следующие шаги', '',
        '- На 1000 изображениях FID является пилотной оценкой; перед окончательным выводом нужны больший объём и независимые seed обучения.',
        '- Время — сумма синхронизированных GPU-интервалов семплирования после прогрева, делённая на число изображений. Это не latency одного запроса в браузере.',
        '- Доп. память — максимум прироста выделенной памяти PyTorch во время семплирования сверх резидентных объектов. Это не вся VRAM процесса и не память весов. peak_gpu_mb в исходном CSV включает резидентную Inception.',
        '- На GPU могут находиться другие приложения; времена относятся к текущему окружению. Версии и SHA-256 источников/весов сохранены в measurements/*/protocol.json и environment.txt.',
        '- Плато качества по эпохам пока не установлено. У старых запусков нет промежуточных весов; их FID нельзя восстановить по loss. Нужен отдельный запуск с сохранением эпох и одинаковой оценкой каждого checkpoint.',
        '- Измерения по этому протоколу (версия 2) не смешивать со старым baseline_eval при сравнении времени/памяти.',
        '- Условная U-Net с выбором класса — отдельная конфигурация. Сравнивать её с безусловной после разного числа эпох как изолированный эффект класса нельзя.', '',
        'Первичные данные: raw.csv; агрегаты: summary.csv; параметры обучения: training.csv; '
        'сетки генераций и точные протоколы — measurements/<имя>/. Плохие результаты не исключались.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def validate_runs(names, checkpoint_kind):
    configs, records = {}, {}
    for name in names:
        if not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError('Имя эксперимента должно быть именем папки внутри runs/')
        folder = Path('runs') / name
        path = folder / f'{checkpoint_kind}.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        config = checkpoint['config']
        summary = json.loads((folder / 'summary.json').read_text())
        if summary.get('smoke_test'):
            raise ValueError(f'{name}: smoke-запуск не подходит для сравнения качества')
        configs[name] = config
        records[name] = {'path': path, 'epoch': checkpoint['epoch'],
                         'optimizer_steps': checkpoint.get('optimizer_steps'), 'summary': summary}
        del checkpoint
    require_same_controls(configs)
    # Для каждой пары допускается ровно заявленный фактор исследования.
    names_list = list(configs)
    for i, left in enumerate(names_list):
        for right in names_list[i + 1:]:
            a, b = configs[left], configs[right]
            fixed_fields = []
            if a.get('model') == b.get('model'):
                fixed_fields.append('width')
                if a.get('num_classes') != b.get('num_classes'):
                    fixed_fields.append('schedule')
                if a.get('schedule') != b.get('schedule'):
                    fixed_fields.append('num_classes')
            for field in fixed_fields:
                if a.get(field) != b.get(field):
                    raise ValueError(f'{left}/{right}: незаявленное различие {field}')
    completed = {name: record['summary']['epochs'] for name, record in records.items()}
    if len(set(completed.values())) != 1:
        raise ValueError(f'Разное фактическое число эпох: {completed}')
    if checkpoint_kind == 'last':
        chosen = {name: record['epoch'] for name, record in records.items()}
        if any(record['epoch'] != record['summary']['epochs'] for record in records.values()):
            raise ValueError('last.pt не соответствует завершённой эпохе в summary.json')
        if len(set(chosen.values())) != 1:
            raise ValueError(f'Нужно сравнивать одну эпоху, получено: {chosen}')
        steps = [record['optimizer_steps'] for record in records.values()]
        if all(step is not None for step in steps) and len(set(steps)) != 1:
            raise ValueError('Разное число обновлений весов у выбранных checkpoint')
    reference_split, reference_lr = None, None
    for name, record in records.items():
        folder = Path('runs') / name
        with np.load(folder / 'split.npz') as split:
            indices = {key: split[key].copy() for key in ('train', 'val')}
        if reference_split is not None:
            if any(not np.array_equal(indices[key], reference_split[key]) for key in indices):
                raise ValueError(f'{name}: train/validation split отличается')
        reference_split = indices
        with (folder / 'history.csv').open() as file:
            lr = [(int(row['epoch']), float(row['lr'])) for row in csv.DictReader(file)]
        if [epoch for epoch, _ in lr] != list(range(1, record['summary']['epochs'] + 1)):
            raise ValueError(f'{name}: история эпох неполная или не совпадает со сводкой')
        if reference_lr is not None and lr != reference_lr:
            raise ValueError(f'{name}: траектория learning rate отличается; это уже дополнительный фактор')
        reference_lr = lr
    return records


def run_experiments(output, names=('baseline', 'unet', 'cosine'), count=1000, seeds=(42, 43, 44), device='cuda', checkpoint_kind='last'):
    output = Path(output)
    # Проверяем до создания папки и дорогого расчёта FID.
    records = validate_runs(names, checkpoint_kind)
    output.mkdir(parents=True, exist_ok=False)
    rows, training = [], []
    for name in names:
        checkpoint_path = records[name]['path']
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        summary = json.loads((Path('runs') / name / 'summary.json').read_text())
        training.append({'experiment': name, 'epochs': summary['epochs'],
            'checkpoint_epoch': checkpoint['epoch'], 'parameters': summary['parameters'],
            'best_val_mse': summary['best_val_mse'], 'training_seconds': summary['seconds']})
        del checkpoint
        measured = evaluate(checkpoint_path, output / 'measurements' / name,
            count=count, seeds=seeds, device=device)
        rows.extend({'experiment': name, **row} for row in measured)
        write_csv(output / 'raw.csv', rows)
        summaries = aggregate(rows)
        write_csv(output / 'summary.csv', summaries)
        write_csv(output / 'training.csv', training)
        make_figures(output, summaries)
        write_report(output, summaries, training, count, seeds, checkpoint_kind)
    print(f'Готовые эксперименты и отчёт: {output / "report.md"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--names', nargs='+', default=['baseline', 'unet', 'cosine'],
        help='Имена папок в runs/, включая согласованные повторные запуски')
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--checkpoint-kind', choices=['last', 'best'], default='last',
        help='last: равная выбранная эпоха; best: отдельное сравнение по правилу выбора весов')
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    run_experiments(args.output, args.names, args.count, args.seeds, args.device, args.checkpoint_kind)
