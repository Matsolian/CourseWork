"""Проверить 12 завершённых оценок и оформить CSV/PNG/SVG без генерации."""

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/experiments/stage4_final_test_v2'
DIAG = ROOT / 'reports/experiments/stage4_diagnostics_v2'


def load(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(encoding='utf-8') as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def main():
    assert (OUT / 'measurements_completed.json').exists()
    assert not (OUT / 'failed.json').exists()
    assert load(OUT / 'preservation_check.json')['changed'] == []
    plan = load(OUT / 'frozen_plan.json')
    rows, protocols, references = [], [], []
    for study in plan['studies']:
        folder = OUT / study['name']
        protocol = load(folder / 'protocol.json')
        assert 'finished_utc' in protocol
        assert protocol['checkpoint_epoch'] == 200
        assert protocol['checkpoint_sha256'] == sha(ROOT / study['checkpoint'])
        assert protocol['weights_kind'] == study['weights_kind']
        assert protocol['class_ids'] == [0, 1, 8]
        assert protocol['count'] == 3000 and protocol['batch_size'] == 64
        assert protocol['split'] == 'test' and protocol['seeds'] == [42, 43, 44]
        assert protocol['ddpm_steps'] == study['ddpm_steps']
        assert protocol['ddim_steps'] == study['ddim_steps']
        references.append(load(folder / 'real_indices.json'))
        protocols.append(protocol)
        results = csv_rows(folder / 'comparison.csv')
        assert len(results) == (len(study['ddpm_steps']) + len(study['ddim_steps'])) * 3
        for row in results:
            converted = {'experiment': study['name'], 'sampler': row['sampler'],
                         'steps': int(row['steps']), 'seed': int(row['seed']),
                         'count': int(row['count']), 'split': row['split']}
            for field in ('fid', 'seconds', 'seconds_per_image', 'peak_gpu_mb', 'generation_extra_gpu_mb'):
                converted[field] = float(row[field])
                assert math.isfinite(converted[field]) and converted[field] > 0
            rows.append(converted)
    assert len(rows) == 12
    assert references[0] == references[1] == references[2]
    assert len(set(references[0])) == 3000
    for field in ('source_sha256', 'feature', 'normalize', 'torch', 'cuda', 'gpu_name', 'config'):
        if field != 'config':
            assert protocols[0][field] == protocols[1][field] == protocols[2][field]
    assert protocols[0]['config'] == protocols[1]['config']
    write_csv(OUT / 'raw.csv', rows)
    summaries = []
    groups = [('baseline_raw', 'ddim', 50), ('baseline_ema', 'ddim', 50),
              ('final', 'ddim', 50), ('final', 'ddpm', 1000)]
    for name, sampler, steps in groups:
        selected = [r for r in rows if (r['experiment'], r['sampler'], r['steps']) == (name, sampler, steps)]
        assert sorted(r['seed'] for r in selected) == [42, 43, 44]
        row = {'experiment': name, 'sampler': sampler, 'steps': steps, 'repeats': 3}
        for field in ('fid', 'seconds', 'seconds_per_image', 'peak_gpu_mb', 'generation_extra_gpu_mb'):
            values = [r[field] for r in selected]
            row[field + '_mean'] = statistics.mean(values)
            row[field + '_sd'] = statistics.stdev(values)
        summaries.append(row)
    write_csv(OUT / 'summary.csv', summaries)
    paired = []
    for a, b in [(groups[0], groups[1]), (groups[1], groups[2]), (groups[2], groups[3])]:
        for seed in [42, 43, 44]:
            previous = next(r for r in rows if (r['experiment'], r['sampler'], r['steps']) == a and r['seed'] == seed)
            current = next(r for r in rows if (r['experiment'], r['sampler'], r['steps']) == b and r['seed'] == seed)
            paired.append({'from': '/'.join(map(str, a)), 'to': '/'.join(map(str, b)), 'seed': seed,
                           'fid_delta_to_minus_from': current['fid'] - previous['fid'],
                           'time_ratio_to_over_from': current['seconds'] / previous['seconds']})
    write_csv(OUT / 'paired_changes.csv', paired)
    labels = ['U-Net raw\nDDIM-50', 'U-Net EMA\nDDIM-50', 'Attention EMA\nDDIM-50', 'Attention EMA\nDDPM-1000']
    colors = ['#8795a5', '#4d8db8', '#51a889', '#bc7955']
    for field, title, ylabel, scale in [
        ('fid', 'Final test: 3000 real / 3000 generated, 3 seeds', 'FID (lower is better)', 1),
        ('seconds_per_image', 'GPU sampling time, batch=64; mean +/- sample SD', 'ms / image (not API latency)', 1000),
        ('generation_extra_gpu_mb', 'Extra allocated GPU memory during generation', 'MiB (excluding resident allocation)', 1)]:
        fig, ax = plt.subplots(figsize=(9, 5))
        means = [r[field + '_mean'] * scale for r in summaries]
        sd = [r[field + '_sd'] * scale for r in summaries]
        ax.bar(labels, means, yerr=sd, capsize=5, color=colors)
        for index, mean in enumerate(means):
            ax.annotate(f'{mean:.2f}', (index, mean), xytext=(0, 8), textcoords='offset points', ha='center')
        ax.set(title=title, ylabel=ylabel)
        ax.set_ylim(0, max(means) * 1.2)
        fig.tight_layout()
        for suffix in ('png', 'svg'):
            fig.savefig(OUT / f'{field}.{suffix}', dpi=180)
        plt.close(fig)
    errors = csv_rows(DIAG / 'error_annotations.csv')
    manifest = {r['id']: r for r in load(DIAG / 'manifest.json')['samples']}
    assert len(errors) >= 10 and len(manifest) == 36
    sheet = Image.new('RGB', (4 * 192, 3 * 182), 'white')
    for i, row in enumerate(errors):
        image = Image.open(ROOT / manifest[row['id']]['path'])
        tile = Image.new('RGB', (192, 182), 'white')
        tile.paste(image.resize((160, 160), Image.Resampling.NEAREST), (16, 0))
        ImageDraw.Draw(tile).text((6, 163), row['id'], fill='black')
        sheet.paste(tile, ((i % 4) * 192, (i // 4) * 182))
    sheet.save(DIAG / 'selected_errors.png')
    # Повтор диагностики после технического сбоя должен дать те же пиксели.
    old = ROOT / 'reports/experiments/stage4_diagnostics/samples'
    assert all(sha(old / Path(row['path']).name) == row['sha256'] for row in manifest.values())
    attention = csv_rows(DIAG / 'attention.csv')
    for path in DIAG.glob('attention_*.npy'):
        weights = np.load(path)
        assert weights.shape == (8, 8) and np.isclose(weights.sum(), 1, atol=1e-6)
    evidence = {'measurements': 12, 'references_identical': True, 'reference_count': 3000,
                'source_hashes_identical': True, 'diagnostic_count': 36, 'reviewed_failures': len(errors),
                'diagnostics_match_failed_attempt': True, 'attention_rows': len(attention),
                'tests_passed': 105, 'sd': 'sample SD of generation seeds, not confidence interval'}
    with (OUT / 'aggregation_checks.json').open('x') as file:
        json.dump(evidence, file, indent=2)
    report = ['# Этап 4: итоговые метрики на test', '',
              'Модель и протокол зафиксированы до измерений в [записи 26](26_stage4_test_protocol.md).',
              'Ни нового обучения, ни подбора по test не было. Все веса — эпоха 200, 21 200 обновлений.', '',
              '## Итоговая таблица', '',
              'FID: все 3000 официальных test-примеров трёх классов и 3000 генераций на seed.',
              'Среднее ± выборочное SD по seed 42/43/44; это не доверительный интервал.', '',
              '| Вариант | FID ↓ | GPU, мс/изображение ↓ | Доп. память, MiB |',
              '| --- | ---: | ---: | ---: |']
    names = ['Базовая U-Net, raw, DDIM-50', 'Базовая U-Net, EMA 0.999, DDIM-50',
             'Итоговая attention U-Net, EMA 0.999, DDIM-50', 'Те же итоговые веса, DDPM-1000']
    for name, row in zip(names, summaries):
        report.append(f'| {name} | {row["fid_mean"]:.2f} ± {row["fid_sd"]:.2f} | '
                      f'{1000*row["seconds_per_image_mean"]:.2f} ± {1000*row["seconds_per_image_sd"]:.2f} | '
                      f'{row["generation_extra_gpu_mb_mean"]:.2f} ± {row["generation_extra_gpu_mb_sd"]:.2f} |')
    report += ['', '## Индивидуальные результаты', '', '| Вариант | Seed | FID | GPU, с на 3000 |', '| --- | ---: | ---: | ---: |']
    for row in rows:
        report.append(f'| {row["experiment"]}, {row["sampler"]}-{row["steps"]} | {row["seed"]} | {row["fid"]:.4f} | {row["seconds"]:.3f} |')
    report += ['', '## Изменения в этом протоколе', '']
    for a, b, text in [(summaries[0], summaries[1], 'EMA той же базовой траектории'),
                       (summaries[1], summaries[2], 'Итоговая конфигурация против baseline EMA'),
                       (summaries[2], summaries[3], 'DDPM-1000 против DDIM-50 на итоговых весах')]:
        report.append(f'- {text}: ΔFID = **{b["fid_mean"]-a["fid_mean"]:+.2f}**, '
                      f'отношение времени = **{b["seconds_mean"]/a["seconds_mean"]:.2f}×** (второй / первый).')
    report += ['', '![Test FID](../experiments/stage4_final_test_v2/fid.png)', '',
               '![GPU-время](../experiments/stage4_final_test_v2/seconds_per_image.png)', '',
               '![Дополнительная память генерации](../experiments/stage4_final_test_v2/generation_extra_gpu_mb.png)', '',
               '## Проверки данных и границы сравнения', '',
               '- Train / validation / test: **13 500 / 1500 / 3000**, одинаковые классы 0/1/8.',
               '- Официальный test отделён от train; сохранённый split обеих траекторий подтверждён.',
               '- Точных пиксельных дубликатов между этими выбранными split не найдено. Это не поиск близких копий.',
               '- Во всех оценках одинаковы полный список test-индексов, FID features=2048, нормализация, batch и seed.',
               '- Raw и EMA baseline — одна обученная траектория: сравнивается способ получения весов.',
               '- Baseline EMA и attention EMA — разные конфигурации: 2 040 707 против 2 304 387 параметров,',
               '  фактический lr разошёлся с эпохи 48 при одинаковом scheduler. Это не чистый эффект attention.',
               '- DDPM/DDIM используют одинаковые итоговые веса, batch и начальные seed; DDPM добавляет шум переходов.',
               '- Один seed обучения, три seed генерации: независимые обучения и статистическая значимость не оценены.',
               '- Не сравниваем эти числа напрямую с validation-FID на 1500 изображениях.',
               '- FID на 3000 изображениях смещён и не измеряет точность выбранного класса.',
               '- GPU-время — синхронизированное семплирование при batch=64, без FID/PNG и после warmup.',
               '  Это throughput, не CPU/ONNX latency сайта. Память — выделенная PyTorch память, не вся VRAM.',
               '- Пиковая память с Inception также сохранена в CSV, но на графике показан только прирост генерации.', '',
               '## Артефакты и воспроизведение', '',
               '- [Полные 12 измерений CSV](../experiments/stage4_final_test_v2/raw.csv),',
               '  [средние и SD](../experiments/stage4_final_test_v2/summary.csv),',
               '  [попарные изменения](../experiments/stage4_final_test_v2/paired_changes.csv).',
               '- Графики сохранены в PNG/SVG рядом с исходными CSV.',
               '- В каждом каталоге baseline_raw / baseline_ema / final: protocol.json, SHA-256, environment.txt,',
               '  real_indices.json, comparison.csv и сетки первых 16 генераций каждого режима/seed.',
               '- [Проверка данных](../experiments/stage4_final_test_v2/data_audit.json),',
               '  [проверки сводки](../experiments/stage4_final_test_v2/aggregation_checks.json).',
               '- [Разбор 12 ошибок и attention](27_stage4_error_analysis.md).',
               '- Измерительный скрипт: `reports/research/run_stage4.py`; сводка: `summarize_stage4.py`.',
               '  Для повтора нужны новые каталоги: существующие результаты не перезаписываются.', '']
    with (ROOT / 'reports/research/28_stage4_test_results.md').open('x', encoding='utf-8') as file:
        file.write('\n'.join(report))
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
