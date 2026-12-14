"""Чтение сохранённых логов для графиков. Ничего не обучает и не меняет на диске."""

import csv
import json
import math
from pathlib import Path

FIELDS = ('epoch', 'train_loss', 'val_loss', 'lr', 'seconds')
CONFIG_FIELDS = ('model', 'width', 'schedule', 'num_classes', 'seed', 'batch_size', 'epochs')


def read_histories(root):
    root = Path(root).resolve()
    experiments, warnings = [], []
    if not root.is_dir():
        return {'experiments': [], 'warnings': [], 'metric': 'Noise MSE, not FID'}
    for folder in sorted(root.iterdir()):
        # Не читаем ссылки на внешние каталоги или файлы, заданные пользователем запроса.
        if folder.is_symlink() or not folder.is_dir():
            continue
        history = folder / 'history.csv'
        if not history.is_file() or history.is_symlink():
            continue
        try:
            rows = []
            skipped = 0
            with history.open(newline='', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                if not set(FIELDS).issubset(reader.fieldnames or []):
                    raise ValueError('нет обязательных столбцов history.csv')
                for row in reader:
                    try:
                        point = {key: float(row[key]) for key in FIELDS}
                        if not all(math.isfinite(value) and value >= 0 for value in point.values()):
                            raise ValueError('нечисловое значение')
                        if point['epoch'] < 1 or not point['epoch'].is_integer():
                            raise ValueError('некорректная эпоха')
                        point['epoch'] = int(point['epoch'])
                        rows.append(point)
                    except (TypeError, ValueError):
                        skipped += 1
            rows.sort(key=lambda point: point['epoch'])
            if skipped:
                warnings.append(f'{folder.name}: пропущено некорректных строк: {skipped}')
            if not rows:
                continue
            config = {}
            config_path = folder / 'config.json'
            if config_path.is_file() and not config_path.is_symlink():
                try:
                    source = json.loads(config_path.read_text(encoding='utf-8'))
                    for key in CONFIG_FIELDS:
                        value = source.get(key)
                        if value is None or isinstance(value, (str, bool)):
                            config[key] = value
                        elif isinstance(value, (int, float)) and math.isfinite(value):
                            config[key] = value
                except (ValueError, AttributeError):
                    warnings.append(f'{folder.name}: не удалось прочитать config.json')
            best = min(rows, key=lambda point: point['val_loss'])
            experiments.append({'name': folder.name, 'config': config, 'history': rows,
                'smoke': '_smoke' in folder.name,
                'epochs_logged': len(rows), 'last_epoch': rows[-1]['epoch'],
                'best_epoch': best['epoch'], 'best_val_loss': best['val_loss']})
        except (OSError, ValueError, csv.Error) as error:
            warnings.append(f'{folder.name}: лог недоступен или повреждён ({type(error).__name__})')
    return {'experiments': experiments, 'warnings': warnings, 'metric': 'Noise MSE, not FID'}
