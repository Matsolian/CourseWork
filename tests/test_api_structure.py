from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from src.api import GenerateRequest, create_app, encode_grid
from src.api.config import APIConfig, ROOT
from src.api.images import encode_grid as image_encoder
from src.api.runtime import ModelRuntime
from src.api.schemas import GenerateRequest as RequestSchema
from src.api.services import DatasetPreviewService, GenerationService, ServiceError


def test_config_preserves_environment_and_explicit_path_priority(tmp_path, monkeypatch):
    names = ('MODEL_PATH', 'SR_MODEL_PATH', 'RUNS_PATH', 'DATA_PATH')
    environment = [tmp_path / f'env_{name.lower()}' for name in names]
    for name, value in zip(names, environment):
        monkeypatch.setenv(name, str(value))
    config = APIConfig.from_paths()
    assert [config.model_path, config.sr_path, config.runs_path, config.data_path] == environment
    explicit = [tmp_path / f'argument_{i}' for i in range(4)]
    config = APIConfig.from_paths(*explicit)
    assert [config.model_path, config.sr_path, config.runs_path, config.data_path] == explicit
    assert config.web_path == ROOT / 'web' and config.onnx_threads == 4


def test_default_paths_and_public_imports_remain_compatible(monkeypatch):
    for name in ('MODEL_PATH', 'SR_MODEL_PATH', 'RUNS_PATH', 'DATA_PATH'):
        monkeypatch.delenv(name, raising=False)
    assert ROOT == Path(__file__).resolve().parents[1]
    config = APIConfig.from_paths()
    assert config.model_path == ROOT / 'models/conditional_three_attn8_ema999_epoch0200.onnx'
    assert config.sr_path == ROOT / 'models/super_resolution.onnx'
    assert config.runs_path == ROOT / 'runs' and config.data_path == ROOT / 'data'
    assert GenerateRequest is RequestSchema and encode_grid is image_encoder


def test_services_share_nonblocking_lock_without_http(tmp_path):
    config = APIConfig.from_paths(*(tmp_path / name for name in ('model', 'sr', 'runs', 'data')))
    runtime = ModelRuntime(config)
    runtime.session = object()
    class BrokenSampler:
        steps = 1000
        def sample(self, *args):
            raise RuntimeError('Sampling failed')
    runtime.diffusion = BrokenSampler()
    generation, preview = GenerationService(runtime), DatasetPreviewService(runtime)
    runtime.lock.acquire()
    try:
        for action in (lambda: generation.generate(GenerateRequest()), lambda: preview.example(1, 0)):
            with pytest.raises(ServiceError) as error:
                action()
            assert error.value.status_code == 429
    finally:
        runtime.lock.release()
    with pytest.raises(RuntimeError, match='Sampling failed'):
        generation.generate(GenerateRequest())
    # Даже неожиданный сбой не оставляет приложение навечно занятым.
    assert not runtime.lock.locked()


def test_services_and_cache_are_scoped_to_application_lifespan(tmp_path):
    app = create_app(tmp_path / 'missing.onnx', tmp_path / 'missing_sr.onnx')
    with TestClient(app) as client:
        first_runtime = app.state.runtime
        first_preview = app.state.preview
        first_preview._data = object()
        assert client.get('/health').json()['status'] == 'not_ready'
    assert first_preview._data is None
    assert first_runtime.session is None and first_runtime.sr_session is None
    with TestClient(app):
        assert app.state.runtime is not first_runtime
        assert app.state.preview is not first_preview
        assert app.state.preview._data is None


def test_invalid_json_is_reported_without_preventing_page_access(tmp_path):
    model = tmp_path / 'broken.onnx'
    model.write_bytes(b'not an ONNX')
    model.with_suffix('.json').write_text('{invalid json')
    with TestClient(create_app(model, tmp_path / 'missing_sr.onnx')) as client:
        health = client.get('/health').json()
        assert health['status'] == 'not_ready'
        assert 'Не удалось загрузить модель' in health['detail']
        assert client.get('/').status_code == 200
        assert client.post('/generate', json={}).status_code == 503


def test_dataset_error_is_translated_to_http_and_releases_lock(tmp_path, monkeypatch):
    from src.api import services
    def fail(root):
        raise OSError('Dataset unavailable')
    monkeypatch.setattr(services, 'load_validation_examples', fail)
    app = create_app(tmp_path / 'missing.onnx', tmp_path / 'missing_sr.onnx')
    with TestClient(app) as client:
        response = client.get('/sr/example')
        assert response.status_code == 503 and 'ничего не скачивает' in response.json()['detail']
        assert not app.state.runtime.lock.locked()
