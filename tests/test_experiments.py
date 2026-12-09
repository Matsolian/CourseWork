import json

import pytest
import torch
from torch import nn

from src.experiments import aggregate
from src import evaluate as evaluation
from src.epoch_study import epoch_study


def test_aggregate_repeats_are_grouped_by_model_sampler_steps():
    rows = [dict(experiment='unet', sampler='ddim', steps=50, fid=fid,
        seconds_per_image=seconds, generation_extra_gpu_mb=memory)
        for fid, seconds, memory in [(10., .1, 20.), (14., .3, 22.)]]
    rows.append(dict(experiment='cosine', sampler='ddpm', steps=100, fid=30.,
        seconds_per_image=.4, generation_extra_gpu_mb=None))
    result = aggregate(rows)
    assert result[0]['fid_mean'] == 12
    assert result[0]['fid_std'] == pytest.approx(8**.5)
    assert result[0]['repeats'] == 2
    assert result[0]['generation_extra_gpu_mb_max'] == 22
    assert result[1]['fid_std'] is None


class TinyModel(nn.Module):
    class_embedding = None


class TinyDataset:
    def __init__(self, *args, **kwargs):
        self.targets = [0, 1, 2, 3]

    def __len__(self):
        return 4

    def __getitem__(self, i):
        return torch.full((3, 32, 32), .5), self.targets[i]


class FakeFID:
    def __init__(self, **kwargs):
        self.fake = 0

    def to(self, device):
        return self

    def reset(self):
        self.fake = 0

    def update(self, images, real):
        if not real:
            self.fake += len(images)

    def compute(self):
        return torch.tensor(float(self.fake))


def test_evaluation_repeats_and_protocol(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'model.pt'
    config = {'seed': 42, 'diffusion_steps': 1000, 'schedule': 'linear', 'data_root': 'unused'}
    torch.save({'config': config, 'model': {}, 'epoch': 50}, checkpoint)
    monkeypatch.setattr(evaluation, 'make_model', lambda config: TinyModel())
    monkeypatch.setattr(evaluation.datasets, 'CIFAR10', TinyDataset)
    monkeypatch.setattr(evaluation, 'FrechetInceptionDistance', FakeFID)
    monkeypatch.setattr(evaluation.subprocess, 'check_output', lambda *args, **kwargs: 'test environment')
    calls = []

    def sample(self, predict, count, steps, sampler, seed):
        calls.append((count, steps, sampler, seed))
        return torch.zeros(count, 3, 32, 32)

    monkeypatch.setattr(evaluation.Diffusion, 'sample', sample)
    output = tmp_path / 'evaluation'
    rows = evaluation.evaluate(checkpoint, output, count=4, split='test', device='cpu',
        seeds=[42, 43], ddpm_steps=[], ddim_steps=[25, 50], batch_size=2)
    assert len(rows) == 4
    assert [row['seed'] for row in rows] == [42, 43, 42, 43]
    assert all(row['fid'] == 4 for row in rows)
    protocol = json.loads((output / 'protocol.json').read_text())
    assert protocol['version'] == 2 and protocol['rows'] == 4
    assert protocol['checkpoint_epoch'] == 50
    assert 'finished_utc' in protocol
    assert len(protocol['checkpoint_sha256']) == 64
    assert len(list(output.glob('*.png'))) == 4
    assert calls[0] == (2, 25, 'ddim', 42)  # прогрев с размером измеряемого batch
    assert (output / 'real_indices.json').exists()


def test_evaluation_rejects_empty_seeds(tmp_path):
    checkpoint = tmp_path / 'model.pt'
    torch.save({'config': {'seed': 42, 'diffusion_steps': 1000}, 'model': {}}, checkpoint)
    with pytest.raises(ValueError, match='seeds'):
        evaluation.evaluate(checkpoint, tmp_path / 'result', seeds=[])


def test_epoch_study_requires_intermediate_weights(tmp_path):
    with pytest.raises(FileNotFoundError, match='epoch_'):
        epoch_study(tmp_path, tmp_path / 'results')
