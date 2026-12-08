import torch
import pytest
from torch.utils.data import DataLoader, TensorDataset

from src.diffusion import Diffusion
from src.model import make_model
from src.train import run_epoch, set_seed, smoke_name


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
