"""Новая трёхклассовая задача, без изменения старых результатов и сайта."""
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
NAME = 'conditional_three_classes200'
OUTPUT = ROOT / 'reports/experiments' / NAME
CONFIG = ROOT / 'configs' / (NAME + '.json')
RUN = ROOT / 'runs' / NAME
ONNX = ROOT / 'models' / (NAME + '.onnx')


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write_json(path, value):
    with path.open('x') as file:
        json.dump(value, file, indent=2, ensure_ascii=False)


def run(arguments, log):
    for name, expected in source_hashes.items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f'Код изменён во время опыта: {name}')
    print('RUN:', ' '.join(arguments), flush=True)
    with log.open('x') as file:
        subprocess.run([sys.executable, *arguments], cwd=ROOT, env=os.environ,
                       stdout=file, stderr=subprocess.STDOUT, check=True)


if any(path.exists() for path in (OUTPUT, RUN, ONNX, ONNX.with_suffix('.json'))):
    raise FileExistsError('Результаты с этим именем уже существуют, перезапись запрещена')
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
write_json(OUTPUT / 'started.json', {'status': 'running', 'class_ids': [0, 1, 8],
    'local_labels': [0, 1, 2], 'original_files': len(originals)})
print(f'Сохранены SHA-256 {len(originals)} старых файлов. Старт трёхклассового обучения.', flush=True)
try:
    run(['-m', 'src.train', '--config', str(CONFIG), '--device', 'cuda'], OUTPUT / 'train.log')
    summary = json.loads((RUN / 'summary.json').read_text())
    assert summary['epochs'] == 200 and summary['optimizer_steps'] == 21200
    assert summary['stop_reason'] == 'epochs_completed'
    checkpoint = torch.load(RUN / 'epoch_0200.pt', map_location='cpu', weights_only=True)
    assert checkpoint['config']['class_ids'] == [0, 1, 8]
    assert checkpoint['model']['class_embedding.weight'].shape[0] == 3
    del checkpoint
    with np.load(RUN / 'split.npz') as selected, np.load(ROOT / 'runs/conditional_lr_floor200/split.npz') as original:
        assert len(selected['train']) == 13500 and len(selected['val']) == 1500
        assert not np.intersect1d(selected['train'], original['val']).size
        assert np.isin(selected['train'], original['train']).all()
        assert np.isin(selected['val'], original['val']).all()
    print('200 эпох, 21 200 обновлений; проверка split и трёх embeddings: OK.', flush=True)
    run(['-m', 'src.evaluate', '--checkpoint', str(RUN / 'epoch_0200.pt'),
         '--output', str(OUTPUT / 'evaluation'), '--count', '1500',
         '--seeds', '42', '43', '44', '--ddpm-steps', '--ddim-steps', '50',
         '--batch-size', '64', '--device', 'cuda'], OUTPUT / 'evaluate.log')
    run(['-m', 'src.export_onnx', '--checkpoint', str(RUN / 'epoch_0200.pt'),
         '--output', str(ONNX)], OUTPUT / 'export.log')
    with (OUTPUT / 'evaluation/comparison.csv').open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 3 and {int(row['seed']) for row in rows} == {42, 43, 44}
    assert all(row['sampler'] == 'ddim' and int(row['steps']) == 50 and int(row['count']) == 1500 for row in rows)
    values = [float(row['fid']) for row in rows]
    metadata = json.loads(ONNX.with_suffix('.json').read_text())
    assert metadata['class_ids'] == [0, 1, 8] and metadata['epoch'] == 200
    # Проверяем настоящий экспорт через API, не меняя работающий сервер.
    from fastapi.testclient import TestClient
    from src.api import create_app
    with TestClient(create_app(ONNX, ROOT / 'models/missing_sr_for_check.onnx')) as client:
        health = client.get('/health').json()
        assert health['status'] == 'ok' and [item['id'] for item in health['classes']] == [0, 1, 8]
        for class_id in (0, 1, 8):
            response = client.post('/generate', json={'class_id': class_id, 'count': 1, 'steps': 50})
            assert response.status_code == 200 and response.json()['class_id'] == class_id
        assert client.post('/generate', json={'class_id': 2}).status_code == 422
    result = {'epochs': 200, 'optimizer_steps': 21200, 'class_ids': [0, 1, 8],
        'fid': values, 'fid_mean': statistics.mean(values), 'fid_sd': statistics.stdev(values),
        'onnx': str(ONNX.relative_to(ROOT)), 'api_check': 'passed',
        'note': 'FID только новой трёхклассовой смеси на 1500 validation; не сравнивать напрямую с 10 классами.'}
    write_json(OUTPUT / 'summary.json', result)
    lines = ['# Результат отдельной трёхклассовой модели', '',
        'Самолёт, автомобиль, корабль: CIFAR-ID 0/1/8, локальные метки 0/1/2.',
        'Обучение с нуля: 200 эпох, 21 200 обновлений, 13 500 train / 1500 validation.',
        'Проверено отсутствие попадания прежних validation-примеров в train.', '',
        'DDIM-50, 1500 validation и 1500 генераций на seed, без SR.',
        f'FID seed 42/43/44: {values[0]:.4f} / {values[1]:.4f} / {values[2]:.4f}.',
        f'Среднее ± выборочное SD: {result["fid_mean"]:.2f} ± {result["fid_sd"]:.2f}.', '',
        'Это FID новой смеси на меньшей выборке, его нельзя напрямую сравнивать',
        'с десятиклассовой оценкой. Один seed обучения, три повтора генерации;',
        'SD не является доверительным интервалом или разбросом независимых обучений.', '',
        'ONNX экспортирован и проверен через API для всех трёх классов.',
        'Сетки evaluation/ddim_50_seed*.png требуют отдельного визуального просмотра.',
        'Работающий сайт автоматически не переключался.']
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
        raise RuntimeError('Изменились исходные файлы: см. preservation_check.json')
