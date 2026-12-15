"""Один attention-блок: фиксированная эпоха, EMA 0.999, графики и FID."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

import numpy as np
import torch

from src.model import make_model
from src.plot_training import plot_training, plot_training_comparison

ROOT = Path.cwd()
NAME = 'conditional_three_attn8_ema999_200'
RUN = ROOT / 'runs' / NAME
CONTROL = ROOT / 'runs/conditional_three_ema999_200'
OUTPUT = ROOT / 'reports/experiments' / NAME
CONFIG = ROOT / 'configs' / (NAME + '.json')
torch.set_num_threads(4)


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write_json(path, value):
    with path.open('x') as file:
        json.dump(value, file, indent=2, ensure_ascii=False)


def run(arguments, log):
    for name, expected in source_hashes.items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f'Код изменился во время опыта: {name}')
    print('RUN:', ' '.join(arguments), flush=True)
    with log.open('x') as file:
        subprocess.run([sys.executable, *arguments], cwd=ROOT, env=os.environ,
                       stdout=file, stderr=subprocess.STDOUT, check=True)


if OUTPUT.exists() or RUN.exists():
    raise FileExistsError('Результаты с этим именем уже существуют; перезапись запрещена')
config = json.loads(CONFIG.read_text())
reference = torch.load(CONTROL / 'epoch_0200_ema.pt', map_location='cpu', weights_only=True)
reference_config = reference['config']
assert {key for key in config.keys() | reference_config.keys()
    if config.get(key) != reference_config.get(key)} == {'name', 'attention_8x8'}
assert reference['epoch'] == 200 and reference['weights_kind'] == 'ema' and reference['ema_decay'] == .999
torch.manual_seed(config['seed'])
base = make_model(reference_config)
base_rng = torch.get_rng_state().clone()
torch.manual_seed(config['seed'])
candidate = make_model(config)
assert torch.equal(base_rng, torch.get_rng_state())
assert all(torch.equal(value, candidate.state_dict()[key]) for key, value in base.state_dict().items())
parameter_counts = {'control': sum(p.numel() for p in base.parameters()),
                    'attention': sum(p.numel() for p in candidate.parameters())}
del base, candidate, reference
OUTPUT.mkdir(parents=True, exist_ok=False)
shutil.copyfile(__file__, OUTPUT / 'driver.py')
source_hashes = {str(path.relative_to(ROOT)): digest(path)
    for path in [*sorted((ROOT / 'src').glob('*.py')), CONFIG]}
write_json(OUTPUT / 'source_sha256.json', source_hashes)
for name in source_hashes:
    destination = OUTPUT / 'source' / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / name, destination)
originals = {str(path.relative_to(ROOT)): digest(path)
    for folder in ('runs', 'models')
    for path in sorted((ROOT / folder).rglob('*')) if path.is_file()}
write_json(OUTPUT / 'original_artifacts_sha256.json', originals)
write_json(OUTPUT / 'started.json', {'status': 'running', 'config': config,
    'original_files': len(originals), 'parameters': parameter_counts,
    'shared_initial_weights_match': True, 'initial_rng_matches': True})
print(f'Сохранены SHA-256 {len(originals)} старых файлов. Параметры: {parameter_counts}.', flush=True)
try:
    plot_training(CONTROL, OUTPUT / 'plots/control')
    run(['-m', 'src.train', '--config', str(CONFIG), '--device', 'cuda'], OUTPUT / 'train.log')
    summary = json.loads((RUN / 'summary.json').read_text())
    assert summary['epochs'] == 200 and summary['optimizer_steps'] == summary['ema_updates'] == 21200
    assert summary['stop_reason'] == 'epochs_completed'
    assert summary['parameters'] == parameter_counts['attention']
    trained = torch.load(RUN / 'epoch_0200_ema.pt', map_location='cpu', weights_only=True)
    assert trained['config'] == config and trained['epoch'] == 200
    assert trained['weights_kind'] == 'ema' and trained['ema_decay'] == .999
    assert trained['model']['attention.projection.weight'].abs().sum() > 0
    del trained
    with np.load(RUN / 'split.npz') as a, np.load(CONTROL / 'split.npz') as b:
        assert all(np.array_equal(a[key], b[key]) for key in ('train', 'val'))
    plot_training(RUN, OUTPUT / 'plots/attention')
    plot_training_comparison([CONTROL, RUN], OUTPUT / 'plots/comparison')
    histories = []
    for folder in (CONTROL, RUN):
        with (folder / 'history.csv').open() as file:
            histories.append(list(csv.DictReader(file)))
    assert all([int(row['epoch']) for row in rows] == list(range(1, 201)) for rows in histories)
    assert all([int(row['optimizer_steps']) for row in rows] == [106 * epoch for epoch in range(1, 201)] for rows in histories)
    first_lr_difference = next((int(a['epoch']) for a, b in zip(*histories)
        if float(a['lr']) != float(b['lr'])), None)
    write_json(OUTPUT / 'training_checks.json', {'same_split': True,
        'same_epoch_and_optimizer_steps': True, 'shared_initial_weights_match': True,
        'initial_rng_matches': True, 'parameters': parameter_counts,
        'lr_trajectories_match': first_lr_difference is None,
        'first_lr_difference_epoch': first_lr_difference})
    print('Обучение завершено. Графики PNG/SVG и CSV сохранены, split проверен.', flush=True)
    for kind, folder in [('control', CONTROL), ('attention', RUN)]:
        run(['-m', 'src.evaluate', '--checkpoint', str(folder / 'epoch_0200_ema.pt'),
             '--output', str(OUTPUT / kind), '--count', '1500',
             '--seeds', '42', '43', '44', '--ddpm-steps', '--ddim-steps', '50',
             '--batch-size', '64', '--device', 'cuda'], OUTPUT / (kind + '_evaluate.log'))
        print(f'{kind}: три оценки FID завершены.', flush=True)
    assert (OUTPUT / 'control/real_indices.json').read_bytes() == (OUTPUT / 'attention/real_indices.json').read_bytes()
    protocols = [json.loads((OUTPUT / kind / 'protocol.json').read_text()) for kind in ('control', 'attention')]
    for key in ('version', 'weights_kind', 'checkpoint_epoch', 'count', 'split', 'seeds', 'batch_size',
                'ddpm_steps', 'ddim_steps', 'feature', 'normalize', 'source_sha256',
                'class_sampling', 'class_ids', 'device', 'gpu_name', 'torch', 'cuda', 'ema_decay', 'ema_updates'):
        assert protocols[0][key] == protocols[1][key], key
    assert {key for key in protocols[0]['config'].keys() | protocols[1]['config'].keys()
        if protocols[0]['config'].get(key) != protocols[1]['config'].get(key)} == {'name', 'attention_8x8'}
    results = {}
    for kind in ('control', 'attention'):
        with (OUTPUT / kind / 'comparison.csv').open() as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 3 and [int(row['seed']) for row in rows] == [42, 43, 44]
        assert all(row['sampler'] == 'ddim' and int(row['steps']) == 50 and int(row['count']) == 1500 for row in rows)
        values = [float(row['fid']) for row in rows]
        results[kind] = {'fid': values, 'mean': statistics.mean(values), 'sd': statistics.stdev(values)}
    delta = results['attention']['mean'] - results['control']['mean']
    write_json(OUTPUT / 'summary.json', {'results': results, 'delta_attention_minus_control': delta,
        'parameters': parameter_counts, 'first_lr_difference_epoch': first_lr_difference})
    lines = ['# U-Net с одним attention-блоком 8×8', '',
        '200 эпох / 21 200 обновлений; EMA 0.999 у обеих конфигураций.',
        'DDIM-50, 1500 validation, seed генерации 42/43/44, без SR.', '',
        '| Конфигурация | Параметры | FID seed 42 / 43 / 44 | Среднее ± SD |', '| --- | ---: | --- | --- |']
    for kind in ('control', 'attention'):
        result = results[kind]
        values = ' / '.join(f'{v:.4f}' for v in result['fid'])
        lines.append(f'| {kind} | {parameter_counts[kind]} | {values} | {result["mean"]:.2f} ± {result["sd"]:.2f} |')
    lines += ['', f'Разность средних attention − контроль: {delta:.2f}.',
        'Практический ориентир снижения на 2 пункта: ' + ('достигнут.' if delta <= -2 else 'не достигнут.'), '',
        'Число параметров и вычислений выросло: бюджет одинаков по эпохам/обновлениям, не по FLOPs.',
        (f'Фактические lr различаются с эпохи {first_lr_difference}; это сравнение конфигураций при общей адаптивной политике, не при фиксированной последовательности lr.'
         if first_lr_difference is not None else 'Фактические траектории lr совпали.'), '',
        '## Графики для отчётности', '',
        '![Train/validation noise MSE и learning rate](plots/comparison/comparison_training.png)', '',
        '[SVG полного графика](plots/comparison/comparison_training.svg) · [CSV исходных кривых](plots/comparison/comparison.csv)', '',
        '![Поздний участок обучения](plots/comparison/comparison_late.png)', '',
        '[SVG позднего участка](plots/comparison/comparison_late.svg)', '',
        'Отдельные графики PNG/SVG, CSV и SHA-256: plots/control/ и plots/attention/.',
        'Полный MSE-график начинается от нуля; поздний участок имеет увеличенный диапазон.',
        'Графики без сглаживания относятся к обычной модели, не к validation EMA.',
        'Noise MSE не является FID и не доказывает плато качества.', '',
        'Один seed обучения; SD относится к повторам генерации, не независимым обучениям или доверительному интервалу.',
        'Сетки control/ и attention/ требуют отдельного визуального просмотра.',
        'Сайт не переключался; старые результаты не менялись.']
    with (OUTPUT / 'report.md').open('x') as file:
        file.write('\n'.join(lines) + '\n')
    write_json(OUTPUT / 'completed.json', {'status': 'completed'})
    print('\n'.join(lines), flush=True)
except BaseException as error:
    write_json(OUTPUT / 'failed.json', {'status': 'failed', 'error': repr(error)})
    raise
finally:
    changed = [name for name, value in originals.items()
               if not (ROOT / name).is_file() or digest(ROOT / name) != value]
    write_json(OUTPUT / 'preservation_check.json', {'original_files': len(originals),
        'unchanged': not changed, 'changed_or_missing': changed})
    print('Сохранность старых результатов:', 'OK' if not changed else changed, flush=True)
    if changed:
        raise RuntimeError('Изменились исходные файлы; см. preservation_check.json')
