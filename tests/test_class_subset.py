import base64
from io import BytesIO
import json

from fastapi.testclient import TestClient
import numpy as np
import onnxruntime as ort
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import data, evaluate as evaluation
from src.api import create_app, encode_grid
from src.data import conditional_class_ids, make_loaders, split_indices
from src.diffusion import Diffusion
from src.export_onnx import export
from src.model import make_model
from src.train import run_epoch


class FakeCIFAR:
    def __init__(self, *args, **kwargs):
        self.targets = np.repeat(np.arange(10), 5000).tolist()
        self.target_transform = None

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        label = self.targets[index]
        if self.target_transform is not None:
            label = self.target_transform(label)
        return torch.zeros(3, 32, 32), label


def test_subset_preserves_split_and_remaps_ship_to_two(monkeypatch):
    monkeypatch.setattr(data.datasets, 'CIFAR10', FakeCIFAR)
    train, val, train_idx, val_idx = make_loaders('unused', 128, class_ids=[0, 1, 8])
    targets = np.array(train.dataset.dataset.targets)
    original_train, original_val = split_indices(targets)
    assert len(train_idx) == 13500 and len(val_idx) == 1500
    assert np.array_equal(train_idx, original_train[np.isin(targets[original_train], [0, 1, 8])])
    assert np.array_equal(val_idx, original_val[np.isin(targets[original_val], [0, 1, 8])])
    assert not np.intersect1d(train_idx, val_idx).size
    for subset in (train.dataset, val.dataset):
        for cifar_id, local_id in [(0, 0), (1, 1), (8, 2)]:
            index = next(i for i, raw in enumerate(subset.indices) if targets[raw] == cifar_id)
            assert subset[index][1] == local_id
    assert np.bincount(targets[train_idx], minlength=10).tolist() == [4500, 4500, 0, 0, 0, 0, 0, 0, 4500, 0]


@pytest.mark.parametrize('config', [
    {'num_classes': 3}, {'num_classes': 3, 'class_ids': [0, 1]},
    {'num_classes': 3, 'class_ids': [0, 1, 1]},
    {'num_classes': 3, 'class_ids': [0, 1, 10]},
    {'num_classes': 3, 'class_ids': [False, 1, 8]},
    {'class_ids': [0, 1, 8]}, {'num_classes': 0},
])
def test_invalid_class_mapping_is_rejected(config):
    with pytest.raises(ValueError):
        conditional_class_ids(config)


def test_default_and_reordered_class_mapping():
    assert conditional_class_ids({}) is None
    assert conditional_class_ids({'num_classes': 10}) == list(range(10))
    assert conditional_class_ids({'num_classes': 3, 'class_ids': [8, 0, 1]}) == [8, 0, 1]


class LabelSpy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.class_embedding = torch.nn.Embedding(3, 8)
        self.labels_seen = []

    def forward(self, images, timestep, labels):
        self.labels_seen.extend(labels.tolist())
        return torch.zeros_like(images)


def test_training_receives_local_labels_unchanged():
    model = LabelSpy()
    loader = DataLoader(TensorDataset(torch.zeros(3, 3, 32, 32), torch.tensor([2, 0, 1])), batch_size=2)
    assert run_epoch(model, loader, Diffusion(), 'cpu', 42) > 0
    assert model.labels_seen == [2, 0, 1]


def test_three_class_export_and_api_mapping(tmp_path):
    config = {'model': 'unet', 'width': 8, 'num_classes': 3, 'class_ids': [0, 1, 8],
        'diffusion_steps': 10, 'schedule': 'linear'}
    checkpoint = tmp_path / 'three.pt'
    torch.save({'config': config, 'model': make_model(config).state_dict(), 'epoch': 0}, checkpoint)
    output = tmp_path / 'three.onnx'
    export(checkpoint, output)
    metadata = json.loads(output.with_suffix('.json').read_text())
    assert metadata['class_ids'] == [0, 1, 8]
    assert metadata['classes'] == ['Самолёт', 'Автомобиль', 'Корабль']
    session = ort.InferenceSession(str(output), providers=['CPUExecutionProvider'])
    with TestClient(create_app(output, tmp_path / 'missing_sr.onnx')) as client:
        assert client.get('/health').json()['classes'] == [
            {'id': 0, 'name': 'Самолёт'}, {'id': 1, 'name': 'Автомобиль'}, {'id': 8, 'name': 'Корабль'}]
        for cifar_id, local_id in [(0, 0), (1, 1), (8, 2)]:
            response = client.post('/generate', json={'class_id': cifar_id, 'steps': 2, 'count': 1, 'seed': 42})
            assert response.status_code == 200
            actual = response.json()
            assert actual['class_name'] == data.CIFAR_CLASSES[cifar_id]
            def predict(x, t):
                return torch.from_numpy(session.run(['noise'], {'image': x.numpy(), 'timestep': t.numpy(),
                    'class_id': np.full(len(x), local_id, dtype=np.int64)})[0])
            expected = Diffusion(10).sample(predict, count=1, steps=2, seed=42)
            assert actual['image'] == encode_grid((expected + 1) / 2)
            assert Image.open(BytesIO(base64.b64decode(actual['image']))).size == (32, 32)
        for rejected in (2, 3, 5, 9):
            assert client.post('/generate', json={'class_id': rejected}).status_code == 422


def test_evaluation_uses_only_selected_real_classes_and_local_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation.datasets, 'CIFAR10', FakeCIFAR)
    monkeypatch.setattr(evaluation.subprocess, 'check_output', lambda *args, **kwargs: 'test')
    spy = LabelSpy()
    monkeypatch.setattr(evaluation, 'make_model', lambda config: spy)
    monkeypatch.setattr(spy, 'load_state_dict', lambda state: None)
    def sample(self, predict, count, steps, sampler, seed):
        images = torch.zeros(count, 3, 32, 32)
        predict(images, torch.zeros(count, dtype=torch.long))
        return images
    monkeypatch.setattr(evaluation.Diffusion, 'sample', sample)
    class FakeFID:
        def __init__(self, **kwargs):
            pass
        def to(self, device):
            return self
        def update(self, images, real):
            pass
        def reset(self):
            pass
        def compute(self):
            return torch.tensor(1.)
    monkeypatch.setattr(evaluation, 'FrechetInceptionDistance', FakeFID)
    config = {'model': 'unet', 'width': 8, 'num_classes': 3, 'class_ids': [0, 1, 8],
        'diffusion_steps': 10, 'schedule': 'linear', 'seed': 42, 'data_root': 'unused'}
    checkpoint = tmp_path / 'three.pt'
    torch.save({'config': config, 'model': {}, 'epoch': 200}, checkpoint)
    output = tmp_path / 'evaluation'
    evaluation.evaluate(checkpoint, output, count=1500, device='cpu', seeds=[42],
        ddpm_steps=[], ddim_steps=[2], batch_size=64)
    indices = json.loads((output / 'real_indices.json').read_text())
    targets = np.array(FakeCIFAR().targets)
    assert len(indices) == 1500
    assert {int(targets[i]) for i in indices} == {0, 1, 8}
    assert all(sum(targets[i] == c for i in indices) == 500 for c in (0, 1, 8))
    assert set(spy.labels_seen) == {0, 1, 2}
    protocol = json.loads((output / 'protocol.json').read_text())
    assert protocol['class_ids'] == [0, 1, 8]
    with pytest.raises(ValueError, match='1500'):
        evaluation.evaluate(checkpoint, tmp_path / 'invalid', count=1501, device='cpu')
    assert not (tmp_path / 'invalid').exists()
