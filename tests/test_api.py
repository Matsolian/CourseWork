import base64
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image
import pytest
import torch
import numpy as np
import onnxruntime as ort

from src.api import create_app
from src.export_onnx import export
from src.model import make_model
from src.super_resolution import SRVGGNetCompact, upscale
from src.api import services as api_services
from src.dataset_preview import load_validation_examples
from src import dataset_preview
from src.data import split_indices


@pytest.fixture(scope='module', params=['cnn', 'unet'])
def onnx_path(tmp_path_factory, request):
    root = tmp_path_factory.mktemp('onnx')
    config = {'model': request.param, 'width': 8, 'schedule': 'linear', 'diffusion_steps': 1000}
    model = make_model(config)
    checkpoint = root / 'test.pt'
    torch.save({'config': config, 'model': model.state_dict(), 'epoch': 0}, checkpoint)
    output = root / 'test.onnx'
    export(checkpoint, output)
    return output


def test_missing_model(tmp_path):
    with TestClient(create_app(tmp_path / 'missing.onnx')) as client:
        assert client.get('/').status_code == 200
        assert client.get('/health').json()['status'] == 'not_ready'
        assert client.post('/generate', json={}).status_code == 503


@pytest.mark.parametrize('payload', [{'steps': 0}, {'count': 100}, {'seed': -1}, {'sampler': 'other'}, {'steps': 'abc'}])
def test_validation(tmp_path, payload):
    with TestClient(create_app(tmp_path / 'missing.onnx')) as client:
        assert client.post('/generate', json=payload).status_code == 422


def test_real_onnx_generation(onnx_path):
    with TestClient(create_app(onnx_path)) as client:
        assert client.get('/health').json()['status'] == 'ok'
        request = {'count': 1, 'steps': 2, 'seed': 42, 'sampler': 'ddim'}
        response = client.post('/generate', json=request)
        assert response.status_code == 200
        data = response.json()
        assert data['runtime'] == 'ONNX Runtime CPU'
        assert data['seconds'] > 0
        image = Image.open(BytesIO(base64.b64decode(data['image'])))
        assert image.size == (32, 32)
        assert client.post('/generate', json=request).json()['image'] == data['image']


@pytest.fixture(scope='module')
def sr_onnx_path(tmp_path_factory):
    # Только проверка кода: случайные веса, без скачивания внешних файлов в тестах.
    root = tmp_path_factory.mktemp('sr')
    path = root / 'sr.onnx'
    model = SRVGGNetCompact().eval()
    torch.onnx.export(model, torch.zeros(1, 3, 32, 32), str(path),
        input_names=['image'], output_names=['upscaled'], opset_version=17, dynamo=False)
    return path


def test_sr_keeps_original_and_returns_4x_grid(onnx_path, sr_onnx_path):
    with TestClient(create_app(onnx_path, sr_onnx_path)) as client:
        assert client.get('/health').json()['super_resolution']['ready']
        request = {'count': 2, 'steps': 2, 'seed': 42}
        original = client.post('/generate', json=request).json()
        assert original['enhanced_image'] is None
        response = client.post('/generate', json={**request, 'super_resolution': True})
        assert response.status_code == 200
        data = response.json()
        assert data['image'] == original['image']
        small = Image.open(BytesIO(base64.b64decode(data['image'])))
        large = Image.open(BytesIO(base64.b64decode(data['enhanced_image'])))
        assert large.size == (small.width * 4, small.height * 4)
        assert data['sr_seconds'] > 0 and data['sr_model'] == 'sr.onnx'


def test_missing_sr_does_not_break_generation(onnx_path, tmp_path):
    with TestClient(create_app(onnx_path, tmp_path / 'missing.onnx')) as client:
        health = client.get('/health').json()
        assert health['status'] == 'ok'
        assert not health['super_resolution']['ready']
        response = client.post('/generate', json={'super_resolution': True, 'steps': 1, 'count': 1})
        assert response.status_code == 503
        assert 'src.super_resolution' in response.json()['detail']
        assert client.post('/generate', json={'steps': 1, 'count': 1}).status_code == 200


def test_sr_output_shape_and_input_checks(sr_onnx_path):
    session = ort.InferenceSession(str(sr_onnx_path), providers=['CPUExecutionProvider'])
    result = upscale(session, np.zeros((2, 3, 32, 32), dtype=np.float32))
    assert result.shape == (2, 3, 128, 128)
    assert result.min() >= 0 and result.max() <= 1
    for images in (np.zeros((1, 3, 16, 16)), np.zeros((0, 3, 32, 32)),
                   np.full((1, 3, 32, 32), np.nan), np.full((1, 3, 32, 32), -1)):
        with pytest.raises(ValueError):
            upscale(session, images)


@pytest.fixture(scope='module', params=['cnn', 'unet'])
def conditional_path(tmp_path_factory, request):
    root = tmp_path_factory.mktemp('conditional')
    config = {'model': request.param, 'width': 8, 'num_classes': 10,
        'schedule': 'linear', 'diffusion_steps': 1000}
    model = make_model(config)
    checkpoint = root / 'test.pt'
    torch.save({'config': config, 'model': model.state_dict(), 'epoch': 0}, checkpoint)
    output = root / 'conditional.onnx'
    export(checkpoint, output)
    return output


def test_conditional_generation_and_validation(conditional_path, tmp_path):
    with TestClient(create_app(conditional_path, tmp_path / 'no_sr.onnx')) as client:
        health = client.get('/health').json()
        assert health['conditional'] and len(health['classes']) == 10
        assert health['classes'][3] == {'id': 3, 'name': 'Кошка'}
        request = {'count': 1, 'steps': 2, 'seed': 42}
        assert client.post('/generate', json=request).status_code == 422
        for value in (-1, 10, 'Кошка', 1.5, True):
            assert client.post('/generate', json={**request, 'class_id': value}).status_code == 422
        for class_id in range(10):
            response = client.post('/generate', json={**request, 'class_id': class_id})
            assert response.status_code == 200
            assert response.json()['class_id'] == class_id
            assert response.json()['class_name'] == health['classes'][class_id]['name']
        cat = client.post('/generate', json={**request, 'class_id': 3}).json()
        repeat = client.post('/generate', json={**request, 'class_id': 3}).json()
        truck = client.post('/generate', json={**request, 'class_id': 9}).json()
        assert cat['image'] == repeat['image']
        assert cat['image'] != truck['image']


def test_old_model_rejects_class_selection(onnx_path, tmp_path):
    with TestClient(create_app(onnx_path, tmp_path / 'no_sr.onnx')) as client:
        assert not client.get('/health').json()['conditional']
        response = client.post('/generate', json={'class_id': 3, 'count': 1, 'steps': 1})
        assert response.status_code == 422
        assert 'безусловная' in response.json()['detail']


def test_conditional_with_super_resolution(conditional_path, sr_onnx_path):
    with TestClient(create_app(conditional_path, sr_onnx_path)) as client:
        response = client.post('/generate', json={
            'class_id': 3, 'count': 1, 'steps': 2, 'super_resolution': True})
        assert response.status_code == 200
        assert response.json()['class_name'] == 'Кошка'
        image = Image.open(BytesIO(base64.b64decode(response.json()['enhanced_image'])))
        assert image.size == (128, 128)


def test_real_dataset_preview_is_lazy_and_independent_of_diffusion(tmp_path, monkeypatch, sr_onnx_path):
    pixels = np.arange(32 * 32 * 3, dtype=np.uint16).reshape(32, 32, 3).astype(np.uint8)
    calls = []
    class Examples:
        def __getitem__(self, index):
            assert index in (61, 73)
            return Image.fromarray(pixels), 1
    def load(root):
        calls.append(root)
        return Examples(), {i: [61, 73] if i == 1 else [] for i in range(10)}
    monkeypatch.setattr(api_services, 'load_validation_examples', load)
    with TestClient(create_app(tmp_path / 'missing.onnx', sr_onnx_path, data_path=tmp_path / 'data')) as client:
        assert calls == []
        assert client.get('/health').json()['status'] == 'not_ready'
        response = client.get('/sr/example?class_id=1&index=0')
        assert response.status_code == 200
        data = response.json()
        assert data['class_name'] == 'Автомобиль' and data['dataset_index'] == 61
        assert data['split'] == 'validation' and data['split_seed'] == 42
        assert data['total'] == 2 and len(data['classes']) == 10
        original = Image.open(BytesIO(base64.b64decode(data['image'])))
        bicubic = Image.open(BytesIO(base64.b64decode(data['bicubic_image'])))
        enhanced = Image.open(BytesIO(base64.b64decode(data['enhanced_image'])))
        assert np.array_equal(np.asarray(original), pixels)
        assert np.array_equal(np.asarray(bicubic), np.asarray(Image.fromarray(pixels).resize((128, 128), Image.Resampling.BICUBIC)))
        assert enhanced.size == (128, 128)
        assert data['sr_seconds'] > 0 and data['sr_model'] == 'sr.onnx'
        assert client.get('/sr/example?class_id=1&index=0').json()['enhanced_image'] == data['enhanced_image']
        assert client.get('/sr/example?class_id=1&index=1').json()['dataset_index'] == 73
        assert calls == [tmp_path / 'data']
        assert client.get('/sr/example?class_id=1&index=2').status_code == 404
        page = client.get('/').text
        assert 'sr-preview-tab' in page and 'Bicubic ×4' in page
        assert client.get('/assets/sr-preview.js').status_code == 200


def test_preview_without_sr_still_shows_unchanged_original(tmp_path, monkeypatch):
    class Examples:
        def __getitem__(self, index):
            return Image.new('RGB', (32, 32), (12, 34, 56)), 8
    monkeypatch.setattr(api_services, 'load_validation_examples', lambda root: (Examples(), {8: [100]}))
    with TestClient(create_app(tmp_path / 'missing.onnx', tmp_path / 'missing_sr.onnx')) as client:
        response = client.get('/sr/example?class_id=8')
        assert response.status_code == 200
        data = response.json()
        assert data['class_name'] == 'Корабль'
        assert data['enhanced_image'] is None and data['sr_seconds'] is None
        assert data['sr_detail']
        original = Image.open(BytesIO(base64.b64decode(data['image'])))
        assert original.getpixel((0, 0)) == (12, 34, 56)


def test_preview_missing_dataset_and_validation(tmp_path, monkeypatch):
    calls = []
    def missing(root):
        calls.append(root)
        raise RuntimeError('Dataset not found')
    monkeypatch.setattr(api_services, 'load_validation_examples', missing)
    with TestClient(create_app(tmp_path / 'missing.onnx', tmp_path / 'missing_sr.onnx')) as client:
        for query in ('class_id=-1', 'class_id=10', 'index=-1', 'index=500', 'index=abc'):
            assert client.get('/sr/example?' + query).status_code == 422
        assert not calls
        response = client.get('/sr/example')
        assert response.status_code == 503
        assert 'ничего не скачивает' in response.json()['detail']
        assert len(calls) == 1


def test_preview_reads_only_original_validation_without_downloading(monkeypatch):
    calls = []
    class FakeCIFAR:
        targets = np.repeat(np.arange(10), 5000).tolist()
    def load(root, **kwargs):
        calls.append((root, kwargs))
        return FakeCIFAR()
    monkeypatch.setattr(dataset_preview.datasets, 'CIFAR10', load)
    dataset, by_class = load_validation_examples('local-data')
    assert calls == [('local-data', {'train': True, 'download': False})]
    _, expected = split_indices(dataset.targets, 42)
    all_indices = [index for indices in by_class.values() for index in indices]
    assert np.array_equal(sorted(all_indices), expected)
    assert all(len(indices) == 500 for indices in by_class.values())
    assert all(dataset.targets[index] == class_id for class_id, indices in by_class.items() for index in indices)
