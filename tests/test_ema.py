import json

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.ema import EMA
from src import train as training


def test_ema_formula_buffers_no_rng_or_shared_parameters():
    model = torch.nn.Linear(2, 1, bias=False)
    model.register_buffer('counter', torch.tensor(0))
    with torch.no_grad():
        model.weight.fill_(2.)
    rng = torch.get_rng_state().clone()
    ema = EMA(model, .9)
    assert torch.equal(rng, torch.get_rng_state())
    assert not ema.model.training and not ema.model.weight.requires_grad
    assert ema.model.weight.data_ptr() != model.weight.data_ptr()
    with torch.no_grad():
        model.weight.fill_(4.)
        model.counter.fill_(3)
    ema.update(model)
    assert torch.allclose(ema.model.weight, torch.full_like(model.weight, 2.2))
    assert torch.equal(model.weight, torch.full_like(model.weight, 4.))
    assert ema.model.counter.item() == 3 and ema.updates == 1


@pytest.fixture
def small_training(tmp_path, monkeypatch):
    def loaders(*args):
        dataset = TensorDataset(torch.zeros(4, 3, 32, 32), torch.tensor([0, 1, 2, 0]))
        loader = DataLoader(dataset, batch_size=2, shuffle=True,
            generator=torch.Generator().manual_seed(42))
        return loader, DataLoader(dataset, batch_size=2), [0, 1, 2, 3], [4, 5, 6, 7]
    monkeypatch.setattr(training, 'make_loaders', loaders)
    monkeypatch.setattr(training.subprocess, 'check_output', lambda *args, **kwargs: 'test')
    monkeypatch.setattr(training.Diffusion, 'sample', lambda *args, **kwargs: torch.zeros(16, 3, 32, 32))
    return {'name': 'ema', 'model': 'unet', 'width': 8, 'num_classes': 3,
        'class_ids': [0, 1, 8], 'seed': 42, 'epochs': 2, 'batch_size': 2,
        'lr': .001, 'ema_decay': .9, 'patience': 10, 'max_hours': 1,
        'workers': 0, 'diffusion_steps': 1000, 'schedule': 'linear',
        'data_root': 'unused', 'output_root': str(tmp_path),
        'checkpoint_epochs': [1, 2], 'early_stopping': False}


def test_ema_does_not_change_raw_training_and_checkpoint_selection(small_training):
    config = small_training
    raw_config = {key: value for key, value in config.items() if key != 'ema_decay'}
    raw = training.train(dict(raw_config, name='control'), 'cpu')
    output = training.train(config, 'cpu')
    expected = torch.load(raw / 'last.pt', weights_only=True)
    actual = torch.load(output / 'last.pt', weights_only=True)
    assert actual['ema_updates'] == actual['optimizer_steps'] == 4
    assert actual['weights_kind'] == 'raw'
    assert actual['scheduler'] == expected['scheduler']
    for key in actual['model']:
        assert torch.equal(actual['model'][key], expected['model'][key])
    assert any(not torch.equal(actual['model'][key], actual['ema_model'][key])
               for key in actual['model'])
    averaged = torch.load(output / 'epoch_0002_ema.pt', weights_only=True)
    assert averaged['weights_kind'] == 'ema' and averaged['epoch'] == 2
    assert 'optimizer' not in averaged and 'val_loss' not in averaged
    assert averaged['config'] == actual['config']
    for key in actual['ema_model']:
        assert torch.equal(averaged['model'][key], actual['ema_model'][key])
    assert json.loads((output / 'summary.json').read_text())['saved_epoch_checkpoints'] == [1, 2]
    with pytest.raises(ValueError, match='EMA-веса'):
        training.train(dict(config, name='wrong', epochs=3), 'cpu', resume=output / 'epoch_0002_ema.pt')


def test_ema_resume_is_exact_and_preserves_source(small_training):
    config = small_training
    source = training.train(dict(config, epochs=1, checkpoint_epochs=[1]), 'cpu')
    before = {str(path.relative_to(source)): path.read_bytes() for path in source.rglob('*') if path.is_file()}
    continued = training.train(dict(config, name='continued'), 'cpu', resume=source / 'last.pt')
    full = training.train(dict(config, name='full'), 'cpu')
    a = torch.load(continued / 'last.pt', weights_only=True)
    b = torch.load(full / 'last.pt', weights_only=True)
    assert a['ema_updates'] == b['ema_updates'] == 4
    for field in ('model', 'ema_model'):
        assert all(torch.equal(a[field][key], b[field][key]) for key in a[field])
    assert before == {str(path.relative_to(source)): path.read_bytes() for path in source.rglob('*') if path.is_file()}
    with pytest.raises(ValueError, match='управляющие настройки'):
        training.train(dict(config, name='changed_decay', ema_decay=.99), 'cpu', resume=source / 'last.pt')


@pytest.mark.parametrize('decay', [0, 1, -1, float('nan'), True, '0.9999'])
def test_invalid_decay_does_not_create_run(tmp_path, decay):
    config = {'name': 'invalid', 'seed': 42, 'epochs': 1, 'patience': 10,
        'max_hours': 1, 'lr': .0002, 'ema_decay': decay, 'output_root': str(tmp_path)}
    with pytest.raises(ValueError, match='ema_decay'):
        training.train(config, 'cpu')
    assert not (tmp_path / 'invalid').exists()
