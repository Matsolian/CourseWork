import torch
import pytest
from torch.utils.data import DataLoader, TensorDataset

from src.diffusion import Diffusion
from src.model import make_model
from src.train import run_epoch, set_seed, smoke_name, train
from src import train as training


def test_repeated_smoke_uses_new_folder(tmp_path):
    assert smoke_name(tmp_path, 'unet') == 'unet_smoke'
    (tmp_path / 'unet_smoke').mkdir()
    assert smoke_name(tmp_path, 'unet') == 'unet_smoke_2'
    (tmp_path / 'unet_smoke_2').mkdir()
    assert smoke_name(tmp_path, 'unet') == 'unet_smoke_3'


@pytest.mark.parametrize('conditional', [False, True])
def test_train_updates_weights_and_validation_is_fixed(conditional):
    set_seed(42)
    config = {'model': 'unet', 'width': 8}
    if conditional:
        config['num_classes'] = 10
    model = make_model(config)
    loader = DataLoader(TensorDataset(torch.rand(4, 3, 32, 32) * 2 - 1, torch.zeros(4)), batch_size=2)
    diffusion = Diffusion()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    before = model.output.weight.detach().clone()
    train_loss = run_epoch(model, loader, diffusion, 'cpu', 42, optimizer)
    assert train_loss > 0
    assert not torch.equal(before, model.output.weight)
    before = model.output.weight.detach().clone()
    first = run_epoch(model, loader, diffusion, 'cpu', 10042)
    second = run_epoch(model, loader, diffusion, 'cpu', 10042)
    assert first == second
    assert torch.equal(before, model.output.weight)


def test_epoch_checkpoints_and_actual_steps(tmp_path, monkeypatch):
    loader = DataLoader(TensorDataset(torch.zeros(4, 3, 32, 32), torch.zeros(4)), batch_size=2)
    monkeypatch.setattr(training, 'make_loaders', lambda *args: (loader, loader, [0, 1, 2, 3], [4, 5, 6, 7]))
    monkeypatch.setattr(training.subprocess, 'check_output', lambda *args, **kwargs: 'test environment')
    monkeypatch.setattr(training.Diffusion, 'sample', lambda self, *args, **kwargs: torch.zeros(16, 3, 32, 32))
    config = {'name': 'epoch_test', 'seed': 42, 'epochs': 3, 'patience': 1, 'max_hours': 1,
        'model': 'unet', 'width': 8, 'lr': 0., 'batch_size': 2, 'workers': 0,
        'diffusion_steps': 1000, 'schedule': 'linear', 'data_root': 'unused',
        'output_root': str(tmp_path), 'checkpoint_epochs': [1, 3], 'early_stopping': False}
    output = train(config, 'cpu')
    assert (output / 'epoch_0001.pt').exists()
    assert not (output / 'epoch_0002.pt').exists()
    checkpoint = torch.load(output / 'epoch_0003.pt', weights_only=True)
    assert checkpoint['epoch'] == 3 and checkpoint['optimizer_steps'] == 6


def test_resume_preserves_source_and_matches_uninterrupted(tmp_path, monkeypatch):
    def loaders(*args):
        dataset = TensorDataset(torch.zeros(4, 3, 32, 32), torch.zeros(4))
        train_loader = DataLoader(dataset, batch_size=2, shuffle=True,
            generator=torch.Generator().manual_seed(42))
        return train_loader, DataLoader(dataset, batch_size=2), [0, 1, 2, 3], [4, 5, 6, 7]

    monkeypatch.setattr(training, 'make_loaders', loaders)
    monkeypatch.setattr(training.subprocess, 'check_output', lambda *args, **kwargs: 'test environment')
    monkeypatch.setattr(training.Diffusion, 'sample', lambda self, *args, **kwargs: torch.zeros(16, 3, 32, 32))
    config = {'name': 'original', 'seed': 42, 'epochs': 1, 'patience': 10, 'max_hours': 1,
        'model': 'unet', 'width': 8, 'lr': .001, 'batch_size': 2, 'workers': 0,
        'diffusion_steps': 1000, 'schedule': 'linear', 'data_root': 'unused',
        'output_root': str(tmp_path), 'checkpoint_epochs': [1], 'early_stopping': False}
    original = train(config, 'cpu')
    before = {path.name: path.read_bytes() for path in original.iterdir()}
    continued = train(dict(config, name='continued', epochs=2, checkpoint_epochs=[2]),
        'cpu', resume=original / 'last.pt')
    uninterrupted = train(dict(config, name='uninterrupted', epochs=2), 'cpu')
    actual = torch.load(continued / 'last.pt', weights_only=True)
    expected = torch.load(uninterrupted / 'last.pt', weights_only=True)
    assert actual['epoch'] == 2 and actual['optimizer_steps'] == 4
    assert actual['scheduler'] == expected['scheduler']
    for key in actual['model']:
        assert torch.equal(actual['model'][key], expected['model'][key])
    assert before == {path.name: path.read_bytes() for path in original.iterdir()}
    assert (continued / 'epoch_0001.pt').read_bytes() == before['last.pt']
    with pytest.raises(FileExistsError):
        train(dict(config, epochs=2), 'cpu', resume=original / 'last.pt')
    with pytest.raises(ValueError, match='управляющие настройки'):
        train(dict(config, name='wrong', epochs=2, batch_size=4), 'cpu', resume=original / 'last.pt')


def test_legacy_checkpoint_can_resume(tmp_path, monkeypatch):
    # Старые веса не содержат RNG; это явно фиксируется, а не скрывается.
    loader = DataLoader(TensorDataset(torch.zeros(2, 3, 32, 32), torch.zeros(2)), batch_size=2)
    monkeypatch.setattr(training, 'make_loaders', lambda *args: (loader, loader, [0, 1], [2, 3]))
    monkeypatch.setattr(training.subprocess, 'check_output', lambda *args, **kwargs: 'test')
    monkeypatch.setattr(training.Diffusion, 'sample', lambda *args, **kwargs: torch.zeros(16, 3, 32, 32))
    config = {'name': 'legacy', 'seed': 42, 'epochs': 1, 'patience': 10, 'max_hours': 1,
        'model': 'unet', 'width': 8, 'lr': .001, 'batch_size': 2, 'workers': 0,
        'diffusion_steps': 1000, 'schedule': 'linear', 'data_root': 'unused',
        'output_root': str(tmp_path), 'early_stopping': False}
    original = train(config, 'cpu')
    checkpoint = torch.load(original / 'last.pt', weights_only=True)
    del checkpoint['rng_state']
    torch.save(checkpoint, original / 'last.pt')
    output = train(dict(config, name='resumed_legacy', epochs=2), 'cpu', resume=original / 'last.pt')
    import json
    assert json.loads((output / 'resume.json').read_text())['rng_restored'] is False
