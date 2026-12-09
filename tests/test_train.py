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
