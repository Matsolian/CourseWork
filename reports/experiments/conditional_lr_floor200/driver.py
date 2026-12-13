"""Последовательный запуск заранее зафиксированного опыта; без перезаписи результатов."""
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
OUTPUT = ROOT / 'reports/experiments/conditional_lr_floor200'
NAMES = ['conditional_lr_control200', 'conditional_lr_floor200']
CONFIGS = [ROOT / 'configs' / (name + '.json') for name in NAMES]


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write_json(path, value):
    with path.open('x') as file:
        json.dump(value, file, indent=2, ensure_ascii=False)


def run(arguments, log):
    for name, value in source_hashes.items():
        if digest(ROOT / name) != value:
            raise RuntimeError(f'Исходный код изменился во время опыта: {name}')
    print('RUN:', ' '.join(arguments), flush=True)
    with log.open('x') as file:
        subprocess.run([sys.executable, *arguments], cwd=ROOT, env=os.environ,
                       stdout=file, stderr=subprocess.STDOUT, check=True)


if OUTPUT.exists() or any((ROOT / 'runs' / name).exists() for name in NAMES):
    raise FileExistsError('Папка опыта уже существует; старые результаты не перезаписываются')
configs = [json.loads(path.read_text()) for path in CONFIGS]
assert {key for key in configs[0].keys() | configs[1].keys()
        if configs[0].get(key) != configs[1].get(key)} == {'name', 'scheduler_min_lr'}
OUTPUT.mkdir(parents=True, exist_ok=False)
shutil.copyfile(__file__, OUTPUT / 'driver.py')
source_hashes = {str(path.relative_to(ROOT)): digest(path)
                 for path in [*sorted((ROOT / 'src').glob('*.py')), *CONFIGS]}
write_json(OUTPUT / 'source_sha256.json', source_hashes)
snapshot = OUTPUT / 'source'
snapshot.mkdir()
for name in source_hashes:
    destination = snapshot / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / name, destination)
originals = {str(path.relative_to(ROOT)): digest(path)
             for folder in ('runs', 'models')
             for path in sorted((ROOT / folder).rglob('*')) if path.is_file()}
write_json(OUTPUT / 'original_artifacts_sha256.json', originals)
write_json(OUTPUT / 'started.json', {'status': 'running', 'configs': configs,
    'original_files': len(originals), 'training_seed': 42, 'generation_seeds': [42, 43, 44]})
print(f'Сохранены SHA-256 {len(originals)} старых файлов. Старт обучения.', flush=True)
try:
    for config, name in zip(CONFIGS, NAMES):
        run(['-m', 'src.train', '--config', str(config), '--device', 'cuda'],
            OUTPUT / (name + '_train.log'))
        summary = json.loads((ROOT / 'runs' / name / 'summary.json').read_text())
        assert summary['epochs'] == 200 and summary['optimizer_steps'] == 70400
        assert summary['stop_reason'] == 'epochs_completed'
        print(f'{name}: обучение 200 эпох завершено.', flush=True)
    paths = [ROOT / 'runs' / name for name in NAMES]
    with np.load(paths[0] / 'split.npz') as a, np.load(paths[1] / 'split.npz') as b:
        assert all(np.array_equal(a[key], b[key]) for key in ('train', 'val'))
    # До достижения нижнего предела проверяем идентичность траекторий.
    initial = [torch.load(path / 'epoch_0050.pt', map_location='cpu', weights_only=True)
               for path in paths]
    assert all(torch.equal(initial[0]['model'][key], initial[1]['model'][key])
               for key in initial[0]['model']), 'Веса эпохи 50 различаются; нужен разбор контроля условий'
    del initial
    for name, label in zip(NAMES, ['control', 'floor']):
        run(['-m', 'src.evaluate', '--checkpoint', f'runs/{name}/epoch_0200.pt',
             '--output', str(OUTPUT / label), '--count', '5000',
             '--seeds', '42', '43', '44', '--ddpm-steps', '--ddim-steps', '50',
             '--batch-size', '64', '--device', 'cuda'], OUTPUT / (label + '_evaluate.log'))
        print(f'{label}: три оценки FID завершены.', flush=True)
    assert (OUTPUT / 'control/real_indices.json').read_bytes() == (OUTPUT / 'floor/real_indices.json').read_bytes()
    protocols = [json.loads((OUTPUT / label / 'protocol.json').read_text())
                 for label in ('control', 'floor')]
    for key in ('source_sha256', 'checkpoint_epoch', 'count', 'split', 'seeds',
                'batch_size', 'ddpm_steps', 'ddim_steps', 'feature', 'normalize',
                'device', 'gpu_name', 'torch', 'cuda', 'class_sampling'):
        assert protocols[0][key] == protocols[1][key], key
    rows = {}
    for label in ('control', 'floor'):
        with (OUTPUT / label / 'comparison.csv').open() as file:
            records = list(csv.DictReader(file))
        assert len(records) == 3 and {int(r['seed']) for r in records} == {42, 43, 44}
        assert all(r['sampler'] == 'ddim' and int(r['steps']) == 50 and int(r['count']) == 5000 for r in records)
        values = [float(row['fid']) for row in records]
        rows[label] = {'fid': values, 'mean': statistics.mean(values), 'sd': statistics.stdev(values)}
    delta = rows['floor']['mean'] - rows['control']['mean']
    write_json(OUTPUT / 'summary.json', {'results': rows, 'delta_floor_minus_control': delta,
        'same_split': True, 'same_weights_epoch50': True, 'same_evaluation_protocol': True})
    lines = ['# Результат проверки нижнего предела learning rate', '',
        'Оба новых запуска завершили 200 эпох и 70 400 обновлений весов.',
        'Совпадение split, весов эпохи 50 и протоколов FID проверено.', '',
        'DDIM-50, 5000 validation-изображений, seed генерации 42/43/44, без SR.', '',
        '| Нижний предел lr | FID seed 42/43/44 | Среднее ± SD |',
        '| --- | --- | --- |']
    for label, floor in [('control', '0'), ('floor', '1e-5')]:
        result = rows[label]
        values = ' / '.join(f'{v:.4f}' for v in result['fid'])
        lines.append(f'| {floor} | {values} | {result["mean"]:.2f} ± {result["sd"]:.2f} |')
    lines += ['', f'Разность средних FID (кандидат − контроль): {delta:.2f}.',
        'Практический ориентир снижения на 2 пункта: ' + ('достигнут.' if delta <= -2 else 'не достигнут.'), '',
        'Один seed обучения; SD относится к повторам генерации, не независимым',
        'обучениям и не доверительному интервалу. FID смеси не оценивает точность класса.',
        'Сетки сохранены в control/ и floor/ и требуют отдельного визуального просмотра.',
        'Сайт автоматически не переключался; старые веса не изменялись.']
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
    print('Сохранность старых файлов:', 'OK' if not changed else changed, flush=True)
    if changed:
        raise RuntimeError('Обнаружено изменение исходных файлов; см. preservation_check.json')
