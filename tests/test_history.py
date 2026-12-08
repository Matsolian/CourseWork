import json

from fastapi.testclient import TestClient

from src.api import create_app
from src.history import read_histories


def write_run(root, name='unet'):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / 'history.csv').write_text(
        'epoch,train_loss,val_loss,lr,seconds\n'
        '1,0.1,0.12,0.0002,6\n'
        '2,0.08,0.09,0.0002,12\n', encoding='utf-8')
    (folder / 'config.json').write_text(json.dumps({
        'model': 'unet', 'width': 64, 'epochs': 50, 'schedule': 'linear',
        'seed': 42, 'batch_size': 128, 'secret': 'must-not-be-exposed'}))
    return folder


def test_history_returns_measurements_and_summary(tmp_path):
    write_run(tmp_path)
    result = read_histories(tmp_path)
    run = result['experiments'][0]
    assert run['name'] == 'unet'
    assert run['last_epoch'] == 2 and run['epochs_logged'] == 2
    assert run['best_epoch'] == 2 and run['best_val_loss'] == 0.09
    assert run['history'][0]['train_loss'] == 0.1
    assert run['history'][1]['seconds'] == 12
    assert run['config']['epochs'] == 50
    assert 'secret' not in run['config']
    assert not run['smoke'] and not result['warnings']


def test_history_without_config_or_summary(tmp_path):
    folder = write_run(tmp_path, 'unet_smoke_2')
    (folder / 'config.json').unlink()
    run = read_histories(tmp_path)['experiments'][0]
    assert run['smoke'] and run['config'] == {}


def test_invalid_rows_are_not_exposed_as_nan(tmp_path):
    folder = write_run(tmp_path)
    with (folder / 'history.csv').open('a') as file:
        file.write('3,nan,0.1,0.0002,18\n4,0.1,inf,0.0002,24\n5,-1,0.1,0.0002,30\n6,0.1\n')
    result = read_histories(tmp_path)
    assert len(result['experiments'][0]['history']) == 2
    assert '4' in result['warnings'][0]
    json.dumps(result, allow_nan=False)


def test_broken_run_does_not_hide_other_runs(tmp_path):
    write_run(tmp_path)
    broken = tmp_path / 'broken'
    broken.mkdir()
    (broken / 'history.csv').write_text('something,else\n1,2\n')
    result = read_histories(tmp_path)
    assert len(result['experiments']) == 1
    assert result['warnings']


def test_missing_root_and_symlinks(tmp_path):
    assert read_histories(tmp_path / 'missing')['experiments'] == []
    outside = tmp_path / 'outside'
    write_run(outside)
    root = tmp_path / 'runs'
    root.mkdir()
    (root / 'external_run').symlink_to(outside / 'unet', target_is_directory=True)
    inside = root / 'linked_file'
    inside.mkdir()
    (inside / 'history.csv').symlink_to(outside / 'unet/history.csv')
    assert read_histories(root)['experiments'] == []


def test_dashboard_works_without_model(tmp_path):
    write_run(tmp_path / 'runs')
    app = create_app(tmp_path / 'missing.onnx', tmp_path / 'missing_sr.onnx', tmp_path / 'runs')
    with TestClient(app) as client:
        assert client.get('/health').json()['status'] == 'not_ready'
        response = client.get('/experiments')
        assert response.status_code == 200
        assert response.json()['experiments'][0]['name'] == 'unet'
        assert response.json()['metric'] == 'Noise MSE, not FID'
        page = client.get('/').text
        assert 'training-panel' in page and 'chart-metric' in page
        script = client.get('/assets/charts.js')
        assert script.status_code == 200 and 'visibleSeries' in script.text
