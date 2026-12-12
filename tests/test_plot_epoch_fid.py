import csv
import json

import pytest

from src.plot_epoch_fid import plot_epoch_fid


def measurement(root, epoch, fids):
    folder = root / f'epoch_{epoch:04d}'
    folder.mkdir(parents=True)
    protocol = {'finished_utc': 'complete', 'checkpoint_epoch': epoch, 'count': 5000,
        'split': 'val', 'seeds': [42, 43, 44], 'ddpm_steps': [], 'ddim_steps': [50],
        'config': {'model': 'unet', 'num_classes': 10}}
    (folder / 'protocol.json').write_text(json.dumps(protocol))
    (folder / 'real_indices.json').write_text('[1, 2, 3]')
    rows = [dict(sampler='ddim', steps=50, seed=seed, count=5000, split='val', fid=fid,
        seconds=1., seconds_per_image=.0002, generation_extra_gpu_mb=100.)
        for seed, fid in zip([42, 43, 44], fids)]
    with (folder / 'comparison.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return folder


def test_plot_saved_fid_and_refuse_overwrite(tmp_path):
    measurements = tmp_path / 'measurements'
    measurement(measurements, 50, [72., 74., 73.])
    measurement(measurements, 100, [50., 51., 52.])
    output = tmp_path / 'summary'
    rows = plot_epoch_fid(measurements, output)
    assert [row['fid_mean'] for row in rows] == [73., 51.]
    assert rows[0]['fid_std'] == 1.
    for name in ('raw.csv', 'fid_by_epoch.csv', 'fid_by_epoch.png', 'fid_by_epoch.svg', 'study.json'):
        assert (output / name).stat().st_size > 0
    with pytest.raises(FileExistsError):
        plot_epoch_fid(measurements, output)


@pytest.mark.parametrize('mismatch', ['indices', 'count', 'seeds', 'unfinished'])
def test_reject_mismatched_measurements(tmp_path, mismatch):
    measurements = tmp_path / 'measurements'
    measurement(measurements, 50, [72., 74., 73.])
    folder = measurement(measurements, 100, [50., 51., 52.])
    path = folder / 'protocol.json'
    protocol = json.loads(path.read_text())
    if mismatch == 'indices':
        (folder / 'real_indices.json').write_text('[2, 1, 3]')
    elif mismatch == 'count':
        protocol['count'] = 1000
    elif mismatch == 'seeds':
        with (folder / 'comparison.csv').open() as file:
            lines = file.readlines()
        (folder / 'comparison.csv').write_text(''.join(lines[:-1]))
    else:
        del protocol['finished_utc']
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError):
        plot_epoch_fid(measurements, tmp_path / 'summary')
    assert not (tmp_path / 'summary').exists()
