import csv
import json

import numpy as np
import pytest
import torch

from src.comparison import control_differences, require_same_controls
from src.experiments import validate_runs


def test_mismatched_patience_and_epochs_are_not_silently_compared():
    base = {'seed': 42, 'epochs': 50, 'patience': 10}
    changed = {**base, 'epochs': 100, 'patience': 15}
    differences = control_differences({'unet': base, 'conditional_unet': changed})
    assert set(differences) == {'epochs', 'patience'}
    with pytest.raises(ValueError, match='patience'):
        require_same_controls({'unet': base, 'conditional_unet': changed})


def test_research_factor_is_not_a_control_mismatch():
    base = {'seed': 42, 'epochs': 50, 'patience': 10, 'schedule': 'linear'}
    assert control_differences({'unet': base, 'cosine': {**base, 'schedule': 'cosine'}}) == {}
    assert control_differences({'unet': base, 'conditional_unet': {**base, 'num_classes': 10}}) == {}


def write_run(root, name, schedule='linear', lr=.0002, val_indices=(2, 3)):
    folder = root / 'runs' / name
    folder.mkdir(parents=True)
    config = {'model': 'unet', 'width': 8, 'schedule': schedule, 'seed': 42,
        'epochs': 2, 'batch_size': 2, 'lr': .0002, 'patience': 10,
        'diffusion_steps': 1000, 'workers': 0, 'max_hours': 6, 'data_root': 'data'}
    torch.save({'config': config, 'epoch': 2, 'optimizer_steps': 4}, folder / 'last.pt')
    (folder / 'summary.json').write_text(json.dumps({'epochs': 2, 'smoke_test': False}))
    np.savez(folder / 'split.npz', train=[0, 1], val=val_indices)
    with (folder / 'history.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=['epoch', 'lr'])
        writer.writeheader()
        writer.writerows([{'epoch': 1, 'lr': .0002}, {'epoch': 2, 'lr': lr}])
    return folder


def test_validate_runs_checks_real_checkpoint_split_and_lr(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_run(tmp_path, 'unet')
    cosine = write_run(tmp_path, 'cosine', schedule='cosine')
    records = validate_runs(['unet', 'cosine'], 'last')
    assert records['unet']['epoch'] == 2
    np.savez(cosine / 'split.npz', train=[0, 1], val=[8, 9])
    with pytest.raises(ValueError, match='split'):
        validate_runs(['unet', 'cosine'], 'last')
    np.savez(cosine / 'split.npz', train=[0, 1], val=[2, 3])
    (cosine / 'history.csv').write_text('epoch,lr\n1,0.0002\n2,0.0001\n')
    with pytest.raises(ValueError, match='learning rate'):
        validate_runs(['unet', 'cosine'], 'last')


def test_templates_match_for_class_conditioning():
    # Проверяем именно гиперпараметры будущего опыта, не меняем прошлые runs/.
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    unet = json.loads((root / 'configs/unet.json').read_text())
    conditional = json.loads((root / 'configs/conditional_unet.json').read_text())
    require_same_controls({'unet': unet, 'conditional_unet': conditional})
    differences = {key for key in set(unet) | set(conditional) if unet.get(key) != conditional.get(key)}
    assert differences == {'name', 'num_classes'}
