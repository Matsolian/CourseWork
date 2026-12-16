"""Фиксированный этап 4: новые каталоги, аудит, диагностика, затем test-FID.

Запуск из корня: .venv/bin/python reports/research/run_stage4.py
Существующий каталог не используется повторно. Выключение здесь запрещено:
после расчётов ещё нужны просмотр изображений и итоговый отчёт.
"""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision import datasets
from torchvision.utils import save_image

from src.data import split_indices
from src.diffusion import Diffusion
from src.model import make_model

OUT = ROOT / 'reports/experiments/stage4_final_test_v2'
DIAG = ROOT / 'reports/experiments/stage4_diagnostics_v2'


def write_json(path, value):
    with path.open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, ensure_ascii=False)


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(plan):
    train = datasets.CIFAR10('data', train=True, download=False)
    test = datasets.CIFAR10('data', train=False, download=False)
    tr, val = split_indices(train.targets, 42)
    labels = np.asarray(train.targets)
    tr = tr[np.isin(labels[tr], plan['class_ids'])]
    val = val[np.isin(labels[val], plan['class_ids'])]
    te = np.flatnonzero(np.isin(test.targets, plan['class_ids']))
    assert (len(tr), len(val), len(te)) == (13500, 1500, 3000)
    assert not set(tr) & set(val)
    checkpoints = []
    for study in plan['studies']:
        path = Path(study['checkpoint'])
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        assert checkpoint['epoch'] == 200 and checkpoint['optimizer_steps'] == 21200
        assert checkpoint.get('weights_kind', 'raw') == study['weights_kind']
        assert checkpoint['config']['class_ids'] == plan['class_ids']
        saved = np.load(path.parent / 'split.npz')
        assert np.array_equal(saved['train'], tr) and np.array_equal(saved['val'], val)
        checkpoints.append({'name': study['name'], 'path': str(path), 'sha256': sha(path),
                            'parameters': checkpoint['parameters'], 'epoch': checkpoint['epoch'],
                            'optimizer_steps': checkpoint['optimizer_steps']})
    groups = {'train': (train, tr), 'validation': (train, val), 'test': (test, te)}
    hashes = {}
    for name, (data, indices) in groups.items():
        mapping = {}
        for i in indices:
            digest = hashlib.sha256(data.data[i].tobytes()).hexdigest()
            mapping.setdefault(digest, []).append(int(i))
        hashes[name] = mapping
    duplicates = {}
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        duplicates[f'{a}__{b}'] = [
            {'sha256': h, a: hashes[a][h], b: hashes[b][h]}
            for h in sorted(hashes[a].keys() & hashes[b].keys())]
    result = {'sizes': {k: len(v[1]) for k, v in groups.items()},
              'class_counts': {k: {str(c): sum(v[0].targets[i] == c for i in v[1])
                                  for c in plan['class_ids']} for k, v in groups.items()},
              'exact_cross_split_duplicates': duplicates, 'checkpoints': checkpoints,
              'test_changed': False, 'split_matches_saved_training': True}
    write_json(OUT / 'data_audit.json', result)
    return test


def diagnostics(plan, test):
    DIAG.mkdir(exist_ok=False)
    (DIAG / 'samples').mkdir()
    checkpoint = torch.load(plan['studies'][-1]['checkpoint'], map_location='cpu', weights_only=True)
    model = make_model(checkpoint['config']).eval()
    model.load_state_dict(checkpoint['model'])
    diffusion = Diffusion()
    manifest, tiles, attention_rows = [], [], []
    for local_id, cifar_id in enumerate(plan['class_ids']):
        for seed in plan['seeds']:
            captured = {}
            current = [None]

            def hook(module, inputs, output):
                if current[0] not in (999, 509, 20):
                    return
                q, k, _ = output.flatten(2).chunk(3, dim=1)
                weights = (q.transpose(1, 2) @ k * q.shape[1] ** -.5).softmax(-1)
                captured[current[0]] = weights[0, 36].detach().numpy().reshape(8, 8)

            handle = model.attention.qkv.register_forward_hook(hook)

            def predict(x, t):
                current[0] = int(t[0])
                return model(x, t, torch.full((len(x),), local_id, dtype=torch.long))

            try:
                images = (diffusion.sample(predict, 4, 50, 'ddim', seed) + 1) / 2
            finally:
                handle.remove()
            for index, image in enumerate(images):
                name = f'class{cifar_id}_seed{seed}_i{index}'
                path = DIAG / 'samples' / f'{name}.png'
                save_image(image, path)
                manifest.append({'id': name, 'class_id': cifar_id, 'local_id': local_id,
                                 'seed': seed, 'batch_size': 4, 'index': index,
                                 'path': str(path.relative_to(ROOT)), 'sha256': sha(path)})
                tile = Image.new('RGB', (160, 154), 'white')
                tile.paste(Image.open(path).resize((128, 128), Image.Resampling.NEAREST), (16, 0))
                ImageDraw.Draw(tile).text((3, 132), name, fill='black')
                tiles.append(tile)
            fig, axes = plt.subplots(1, 3, figsize=(10, 3))
            for ax, t in zip(axes, (999, 509, 20)):
                weights = captured[t]
                np.save(DIAG / f'attention_class{cifar_id}_seed{seed}_t{t}.npy', weights)
                entropy = float(-(weights * np.log(weights.clip(1e-30))).sum())
                attention_rows.append({'class_id': cifar_id, 'seed': seed, 'image_index': 0,
                                       'timestep': t, 'query_y': 4, 'query_x': 4,
                                       'entropy_nats': entropy, 'max_weight': float(weights.max()),
                                       'uniform_entropy_nats': float(np.log(64))})
                im = ax.imshow(weights, cmap='magma')
                ax.scatter([4], [4], marker='+', color='cyan')
                ax.set_title(f't={t}; H={entropy:.3f}')
                fig.colorbar(im, ax=ax, fraction=.046)
            fig.suptitle(f'Actual attention; class={cifar_id}, seed={seed}, image=0')
            fig.tight_layout()
            for suffix in ('png', 'svg'):
                fig.savefig(DIAG / f'attention_class{cifar_id}_seed{seed}.{suffix}', dpi=160)
            plt.close(fig)
    sheet = Image.new('RGB', (6 * 160, 6 * 154), 'white')
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 6) * 160, (i // 6) * 154))
    sheet.save(DIAG / 'all_36.png')
    write_json(DIAG / 'manifest.json', {'device': 'cpu', 'sampler': 'ddim', 'steps': 50,
        'checkpoint_sha256': sha(plan['studies'][-1]['checkpoint']), 'samples': manifest})
    write_csv(DIAG / 'attention.csv', attention_rows)
    references = []
    ref_sheet = Image.new('RGB', (6 * 160, 3 * 154), 'white')
    for row, class_id in enumerate(plan['class_ids']):
        indices = [i for i, c in enumerate(test.targets) if c == class_id][:6]
        for col, i in enumerate(indices):
            tile = Image.new('RGB', (160, 154), 'white')
            tile.paste(test[i][0].resize((128, 128), Image.Resampling.NEAREST), (16, 0))
            ImageDraw.Draw(tile).text((3, 132), f'class{class_id}_test{i}', fill='black')
            ref_sheet.paste(tile, (col * 160, row * 154))
            references.append({'class_id': class_id, 'test_index': i})
    ref_sheet.save(DIAG / 'real_test_references.png')
    write_json(DIAG / 'real_references.json', references)


def main():
    torch.set_num_threads(4)
    if OUT.exists() or DIAG.exists():
        raise FileExistsError('Этап уже запускался: существующие результаты не перезаписываются')
    protected = {str(p.relative_to(ROOT)): sha(p) for folder in ('runs', 'models', 'reports/experiments')
                 for p in sorted((ROOT / folder).rglob('*')) if p.is_file()}
    OUT.mkdir()
    write_json(OUT / 'protected_before.json', protected)
    plan = json.loads((ROOT / 'configs/stage4_final_test.json').read_text())
    write_json(OUT / 'frozen_plan.json', plan)
    shutil.copyfile(__file__, OUT / 'runner_snapshot.py')
    try:
        test = audit(plan)
        print('Audit complete', flush=True)
        diagnostics(plan, test)
        print('CPU diagnostics complete; GPU measurements begin', flush=True)
        for study in plan['studies']:
            command = [sys.executable, '-m', 'src.evaluate', '--checkpoint', study['checkpoint'],
                       '--output', str(OUT / study['name']), '--count', '3000', '--split', 'test',
                       '--seeds', '42', '43', '44', '--batch-size', '64', '--device', 'cuda',
                       '--ddpm-steps', *map(str, study['ddpm_steps']),
                       '--ddim-steps', *map(str, study['ddim_steps'])]
            with (OUT / f'{study["name"]}.log').open('x') as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            print('Finished', study['name'], flush=True)
        write_json(OUT / 'measurements_completed.json', {'studies': 3, 'measurements': 12,
                                                       'report_and_review_pending': True})
    except Exception:
        write_json(OUT / 'failed.json', {'traceback': traceback.format_exc()})
        raise
    finally:
        changed = [name for name, digest in protected.items()
                   if not (ROOT / name).is_file() or sha(ROOT / name) != digest]
        write_json(OUT / 'preservation_check.json', {'checked': len(protected), 'changed': changed})
        assert not changed, changed


if __name__ == '__main__':
    main()
