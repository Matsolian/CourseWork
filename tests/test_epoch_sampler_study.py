import csv
import json

import pytest

from src.epoch_sampler_study import summarize


def make_measurements(root):
    for sampler, steps in [('ddim', 50), ('ddpm', 50), ('ddpm', 1000)]:
        folder = root / f'{sampler}_{steps}'
        folder.mkdir(parents=True)
        protocol = {'finished_utc': 'complete', 'checkpoint_epoch': 50, 'count': 3,
            'split': 'val', 'seeds': [42, 43, 44], 'ddpm_steps': [steps] if sampler == 'ddpm' else [],
            'ddim_steps': [steps] if sampler == 'ddim' else [], 'checkpoint_sha256': 'same_weights',
            'config': {'model': 'unet', 'num_classes': 10}}
        (folder / 'protocol.json').write_text(json.dumps(protocol))
        (folder / 'real_indices.json').write_text('[1, 2, 3]')
        (folder / 'environment.txt').write_text('same environment')
        rows = [dict(sampler=sampler, steps=steps, seed=seed, count=3, split='val', fid=fid,
            seconds=1., seconds_per_image=1/3, generation_extra_gpu_mb=100.)
            for seed, fid in zip([42, 43, 44], [49., 50., 51.])]
        with (folder / 'comparison.csv').open('w') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def test_summary_and_no_overwrite(tmp_path):
    root, output = tmp_path / 'measurements', tmp_path / 'summary'
    make_measurements(root)
    rows = summarize([root], output, epochs=(50,))
    assert len(rows) == 3
    assert all(row['fid_mean'] == 50. and row['fid_std'] == 1. for row in rows)
    for name in ('raw.csv', 'summary.csv', 'study.json', 'ddpm_ddim_by_epoch.png', 'ddpm_ddim_by_epoch.svg'):
        assert (output / name).stat().st_size > 0
    with pytest.raises(FileExistsError):
        summarize([root], output, epochs=(50,))


@pytest.mark.parametrize('mismatch', ['weights', 'indices', 'environment', 'missing_seed', 'duplicate'])
def test_summary_rejects_mismatches(tmp_path, mismatch):
    root, output = tmp_path / 'measurements', tmp_path / 'summary'
    make_measurements(root)
    folder = root / 'ddpm_50'
    if mismatch == 'weights':
        path = folder / 'protocol.json'
        protocol = json.loads(path.read_text())
        protocol['checkpoint_sha256'] = 'different_weights'
        path.write_text(json.dumps(protocol))
    elif mismatch == 'indices':
        (folder / 'real_indices.json').write_text('[3, 2, 1]')
    elif mismatch == 'environment':
        (folder / 'environment.txt').write_text('different environment')
    elif mismatch == 'missing_seed':
        path = folder / 'comparison.csv'
        path.write_text(''.join(path.read_text().splitlines(keepends=True)[:-1]))
    roots = [root, root] if mismatch == 'duplicate' else [root]
    with pytest.raises(ValueError):
        summarize(roots, output, epochs=(50,))
    assert not output.exists()
