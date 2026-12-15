"""Один новый запуск: обычные и EMA-веса одинаковой эпохи."""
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

ROOT = Path.cwd()
NAME = sys.argv[1] if len(sys.argv) > 1 else 'conditional_three_ema200'
if Path(NAME).name != NAME or NAME in ('.', '..'):
    raise ValueError('Имя опыта должно быть именем папки без пути')
RUN = ROOT / 'runs' / NAME
OUTPUT = ROOT / 'reports/experiments' / NAME
CONFIG = ROOT / 'configs' / (NAME + '.json')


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
previous_config = json.loads((ROOT / 'configs/conditional_three_classes200.json').read_text())
assert {key for key in config.keys() | previous_config.keys()
        if config.get(key) != previous_config.get(key)} == {'name', 'ema_decay'}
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
    'original_files': len(originals), 'weights': ['raw', 'ema'],
    'ema_initial_weight_at_target': config['ema_decay'] ** 21200})
print(f'Сохранены SHA-256 {len(originals)} старых файлов. Старт обучения с EMA.', flush=True)
try:
    run(['-m', 'src.train', '--config', str(CONFIG), '--device', 'cuda'], OUTPUT / 'train.log')
    summary = json.loads((RUN / 'summary.json').read_text())
    assert summary['epochs'] == 200 and summary['optimizer_steps'] == summary['ema_updates'] == 21200
    assert summary['stop_reason'] == 'epochs_completed'
    raw = torch.load(RUN / 'epoch_0200.pt', map_location='cpu', weights_only=True)
    ema = torch.load(RUN / 'epoch_0200_ema.pt', map_location='cpu', weights_only=True)
    assert raw['config'] == ema['config'] == config
    assert raw['epoch'] == ema['epoch'] == 200
    assert raw['weights_kind'] == 'raw' and ema['weights_kind'] == 'ema'
    assert raw['ema_decay'] == ema['ema_decay'] == config['ema_decay']
    assert raw['ema_updates'] == ema['ema_updates'] == raw['optimizer_steps'] == ema['optimizer_steps'] == 21200
    assert all(torch.equal(raw['ema_model'][key], ema['model'][key]) for key in ema['model'])
    assert any(not torch.equal(raw['model'][key], ema['model'][key]) for key in ema['model'])
    previous = torch.load(ROOT / 'runs/conditional_three_classes200/epoch_0200.pt',
                          map_location='cpu', weights_only=True)
    matches_previous = all(torch.equal(raw['model'][key], previous['model'][key]) for key in raw['model'])
    write_json(OUTPUT / 'training_checks.json', {'same_epoch_and_steps': True,
        'ema_state_matches_dedicated_checkpoint': True, 'raw_matches_previous_run': matches_previous})
    del raw, ema, previous
    with np.load(RUN / 'split.npz') as a, np.load(ROOT / 'runs/conditional_three_classes200/split.npz') as b:
        assert all(np.array_equal(a[key], b[key]) for key in ('train', 'val'))
    print('Обучение 200 эпох завершено. Парные веса и split проверены.', flush=True)
    for kind, filename in [('raw', 'epoch_0200.pt'), ('ema', 'epoch_0200_ema.pt')]:
        run(['-m', 'src.evaluate', '--checkpoint', str(RUN / filename),
             '--output', str(OUTPUT / kind), '--count', '1500',
             '--seeds', '42', '43', '44', '--ddpm-steps', '--ddim-steps', '50',
             '--batch-size', '64', '--device', 'cuda'], OUTPUT / (kind + '_evaluate.log'))
        print(f'{kind}: три оценки FID завершены.', flush=True)
    assert (OUTPUT / 'raw/real_indices.json').read_bytes() == (OUTPUT / 'ema/real_indices.json').read_bytes()
    protocols = [json.loads((OUTPUT / kind / 'protocol.json').read_text()) for kind in ('raw', 'ema')]
    for key in ('version', 'config', 'checkpoint_epoch', 'count', 'split', 'seeds', 'batch_size',
                'ddpm_steps', 'ddim_steps', 'feature', 'normalize', 'source_sha256',
                'class_sampling', 'class_ids', 'device', 'gpu_name', 'torch', 'cuda', 'ema_decay', 'ema_updates'):
        assert protocols[0][key] == protocols[1][key], key
    assert [p['weights_kind'] for p in protocols] == ['raw', 'ema']
    results = {}
    for kind in ('raw', 'ema'):
        with (OUTPUT / kind / 'comparison.csv').open() as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 3 and [int(row['seed']) for row in rows] == [42, 43, 44]
        assert all(row['sampler'] == 'ddim' and int(row['steps']) == 50 and int(row['count']) == 1500 for row in rows)
        values = [float(row['fid']) for row in rows]
        results[kind] = {'fid': values, 'mean': statistics.mean(values), 'sd': statistics.stdev(values)}
    delta = results['ema']['mean'] - results['raw']['mean']
    write_json(OUTPUT / 'summary.json', {'results': results, 'delta_ema_minus_raw': delta,
        'raw_matches_previous_run': matches_previous,
        'ema_initial_weight': config['ema_decay'] ** 21200})
    lines = ['# EMA против обычных весов одной трёхклассовой U-Net', '',
        '200 эпох, 21 200 обновлений, одинаковые данные и условия одного обучения.',
        'DDIM-50, 1500 validation, seed генерации 42/43/44, без SR.', '',
        '| Веса | FID seed 42 / 43 / 44 | Среднее ± SD |', '| --- | --- | --- |']
    for kind in ('raw', 'ema'):
        result = results[kind]
        values = ' / '.join(f'{v:.4f}' for v in result['fid'])
        lines.append(f'| {kind} | {values} | {result["mean"]:.2f} ± {result["sd"]:.2f} |')
    lines += ['', f'Разность средних EMA − raw: {delta:.2f}.',
        'Практический ориентир снижения на 2 пункта: ' + ('достигнут.' if delta <= -2 else 'не достигнут.'),
        f'Обычные веса совпали с прежним трёхклассовым запуском: {matches_previous}.', '',
        f'EMA: фиксированный decay={config["ema_decay"]}, обновление после каждого optimizer.step,',
        'без warmup или debiasing. Вклад начальных весов после 21 200 обновлений',
        f'составляет {config["ema_decay"] ** 21200:.6g}.', '',
        'Один seed обучения; SD относится к повторам генерации, не независимым',
        'обучениям и не доверительному интервалу. Общий FID смеси не измеряет точность класса.',
        'Сетки raw/ и ema/ требуют отдельного визуального просмотра.',
        'Сайт автоматически не переключался; старые результаты не менялись.']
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
