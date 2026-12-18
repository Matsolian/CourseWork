"""Проверка готового ONNX и CPU latency без обучения и пересчёта FID."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .data import conditional_class_ids
from .diffusion import Diffusion
from .model import make_model


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def latency_stats(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Нужен непустой список конечных положительных времён')
    p50, p95, p99 = np.percentile(values, [50, 95, 99], method='linear')
    return {'runs': len(values), 'mean_ms': float(values.mean()),
        'p50_ms': float(p50), 'p95_ms': float(p95), 'p99_ms': float(p99),
        'min_ms': float(values.min()), 'max_ms': float(values.max())}


def write_csv(path, rows):
    with Path(path).open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def describe_values(values):
    return [{'name': value.name, 'type': value.type, 'shape': value.shape} for value in values]


def validate_graph(path):
    graph = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(str(path))
    opsets = {item.domain: item.version for item in graph.opset_import}
    if opsets.get('', 0) < 17:
        raise ValueError('Нужен ONNX opset >=17')
    for value in list(graph.graph.input) + list(graph.graph.output):
        if not value.type.tensor_type.shape.dim[0].dim_param:
            raise ValueError(f'Нет динамического batch: {value.name}')
    # Этот измеритель учитывает один ONNX-файл; внешние веса требуют отдельного учёта.
    if any(value.data_location == onnx.TensorProto.EXTERNAL for value in graph.graph.initializer):
        raise ValueError('Для external-data ONNX нужно отдельно учитывать файлы весов')
    return opsets


def benchmark(model_path, checkpoint_path, output, runs=100, component_runs=300, warmup=20, threads=4):
    if min(runs, component_runs, warmup, threads) < 1:
        raise ValueError('runs, component_runs, warmup и threads должны быть положительными')
    model_path, checkpoint_path, output = map(Path, (model_path, checkpoint_path, output))
    metadata_path = model_path.with_suffix('.json')
    metadata = json.loads(metadata_path.read_text())
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if config != metadata['config'] or checkpoint['epoch'] != metadata['epoch']:
        raise ValueError('Checkpoint и метаданные ONNX не согласованы')
    if checkpoint.get('weights_kind', 'raw') != metadata.get('weights_kind', 'raw'):
        raise ValueError('Не совпадает вид весов raw/EMA')
    if config['diffusion_steps'] != 1000:
        raise ValueError('Данный фиксированный протокол рассчитан на diffusion_steps=1000')
    class_ids = conditional_class_ids(config)
    model = make_model(config).eval()
    model.load_state_dict(checkpoint['model'])
    del checkpoint
    torch.set_num_threads(threads)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=['CPUExecutionProvider'])
    has_class_input = any(value.name == 'class_id' for value in session.get_inputs())
    if has_class_input != (class_ids is not None):
        raise ValueError('ONNX и checkpoint не совпадают по условию класса')
    opsets = validate_graph(model_path)
    size = model_path.stat().st_size
    if size > 500_000_000:
        raise ValueError('ONNX превышает 500 MB')
    output.mkdir(parents=True, exist_ok=False)

    # Фиксируем отпечатки прежних файлов до измерений. Новая папка сюда не входит.
    protected = subprocess.check_output(['git', 'ls-files', '-z'], text=True).split('\0')
    protected = [Path(path) for path in protected if path and Path(path).is_file()]
    protected += [model_path, checkpoint_path]
    before = {str(path): sha256(path) for path in protected}
    (output / 'protected_before.json').write_text(json.dumps(before, indent=2))
    modes = [('ddim', 25, 4), ('ddim', 50, 1), ('ddim', 50, 4),
        ('ddpm', 50, 1), ('ddpm', 50, 4), ('ddpm', 1000, 1)]
    cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
        if line.startswith('model name')), platform.processor())
    protocol = {'version': 1, 'status': 'running', 'model': str(model_path),
        'checkpoint': str(checkpoint_path), 'epoch': metadata['epoch'],
        'weights_kind': metadata.get('weights_kind', 'raw'), 'config': config,
        'sha256': {str(path): sha256(path) for path in (model_path, metadata_path, checkpoint_path)},
        'source_sha256': {name: sha256(Path(__file__).parent / name)
            for name in ('benchmark_onnx.py', 'model.py', 'data.py', 'diffusion.py')},
        'cpu': cpu, 'logical_cpus': os.cpu_count(), 'affinity': sorted(os.sched_getaffinity(0)),
        'platform': platform.platform(), 'python': platform.python_version(),
        'torch': torch.__version__, 'onnx': onnx.__version__, 'onnxruntime': ort.__version__,
        'available_providers': ort.get_available_providers(), 'active_providers': session.get_providers(),
        'cuda_hardware_available': torch.cuda.is_available(),
        'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        'gpu_onnx_latency': 'not measured: CUDAExecutionProvider unavailable'
            if 'CUDAExecutionProvider' not in ort.get_available_providers() else 'not measured by CPU protocol',
        'threads': threads, 'inter_op_threads': 1, 'execution_mode': 'ORT_SEQUENTIAL',
        'component_batches': [1, 4, 8], 'component_timestep': 500,
        'component_runs': component_runs, 'pipeline_runs': runs, 'warmup_per_mode': warmup,
        'pipeline_modes': modes, 'seed': 42, 'pipeline_cifar_id': class_ids[-1] if class_ids else None,
        'percentile_method': 'numpy.percentile(method=linear)', 'timer': 'perf_counter_ns',
        'component_scope': 'session.run; prepared CPU numpy inputs; output allocation included',
        'pipeline_scope': 'Diffusion.sample + torch/numpy adapters; fixed class; CPU; no SR/PNG/HTTP',
        'excluded': ['model load', 'warmup', 'FID', 'PNG/base64', 'HTTP/network', 'queue', 'SR'],
        'opsets': opsets, 'inputs': describe_values(session.get_inputs()),
        'outputs': describe_values(session.get_outputs()), 'onnx_bytes': size,
        'checkpoint_bytes': checkpoint_path.stat().st_size,
        'quantization': 'not applied; FP32; no after-quantization size',
        'equivalence_threshold': 1e-3,
        'preprocessing': 'RGB [B,3,32,32]; training x0 in [-1,1]; noisy x_t can exceed this range; int64 t; local labels',
        'postprocessing': 'noise output has no image clamp; sampler reconstructs/clamps x0; displayed RGB=(x+1)/2',
        'limitations': 'Sequential local warm latency; repeated fixed input/seed; no concurrency. '
            'p99 from 100 pipeline samples is exploratory, not a production SLA.'}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
    (output / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))

    generator = torch.Generator().manual_seed(42)

    def feed_for(batch, timestep, local_id=0):
        feed = {'image': torch.randn(batch, 3, 32, 32, generator=generator).numpy(),
            'timestep': np.full(batch, timestep, dtype=np.int64)}
        if class_ids is not None:
            feed['class_id'] = np.full(batch, local_id, dtype=np.int64)
        return feed

    equivalence = []
    with torch.inference_mode():
        for batch in (1, 4, 8):
            for timestep in (0, 500, 999):
                for local_id in range(len(class_ids)) if class_ids else [None]:
                    feed = feed_for(batch, timestep, local_id)
                    args = [torch.from_numpy(feed['image']), torch.from_numpy(feed['timestep'])]
                    if class_ids is not None:
                        args.append(torch.from_numpy(feed['class_id']))
                    expected = model(*args).numpy()
                    actual = session.run(['noise'], feed)[0]
                    error = float(np.abs(actual - expected).max())
                    if actual.shape != expected.shape or not np.isfinite(error) or error > 1e-3:
                        raise RuntimeError(f'ONNX equivalence failed: {batch=}, {timestep=}, {local_id=}, {error=}')
                    equivalence.append({'batch': batch, 'timestep': timestep, 'local_id': local_id,
                        'cifar_id': class_ids[local_id] if class_ids else None, 'max_abs_error': error})
    write_csv(output / 'equivalence.csv', equivalence)
    print('Equivalence passed:', len(equivalence), 'cases; max error:', max(row['max_abs_error'] for row in equivalence), flush=True)
    del model

    raw, summaries = [], []

    def measure(scope, batch, sampler, steps, function, repeats):
        for _ in range(warmup):
            function()
        values = []
        for index in range(repeats):
            start = time.perf_counter_ns()
            result = function()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            del result
            values.append(elapsed)
            raw.append({'scope': scope, 'batch': batch, 'sampler': sampler, 'steps': steps,
                'iteration': index, 'milliseconds': elapsed})
        row = {'scope': scope, 'batch': batch, 'sampler': sampler, 'steps': steps, **latency_stats(values)}
        summaries.append(row)
        print(row, flush=True)

    for batch in (1, 4, 8):
        feed = feed_for(batch, 500, len(class_ids) - 1 if class_ids else None)
        measure('unet_call', batch, '', 1, lambda: session.run(['noise'], feed), component_runs)

    diffusion = Diffusion(config['diffusion_steps'], config['schedule'])

    def predict(images, timesteps):
        feed = {'image': images.numpy(), 'timestep': timesteps.numpy()}
        if class_ids is not None:
            feed['class_id'] = np.full(len(images), len(class_ids) - 1, dtype=np.int64)
        return torch.from_numpy(session.run(['noise'], feed)[0])

    for sampler, steps, batch in modes:
        measure('sampling', batch, sampler, steps,
            lambda: diffusion.sample(predict, batch, steps, sampler, 42), runs)
    write_csv(output / 'latency_raw.csv', raw)
    write_csv(output / 'latency_summary.csv', summaries)
    changed = [path for path, digest in before.items() if not Path(path).is_file() or sha256(path) != digest]
    preservation = {'checked_files': len(before), 'changed': changed, 'passed': not changed}
    (output / 'preservation_check.json').write_text(json.dumps(preservation, indent=2))
    if changed:
        raise RuntimeError('За время замера изменились защищённые файлы; см. preservation_check.json')
    protocol.update(status='completed', equivalence_cases=len(equivalence),
        max_abs_error=max(row['max_abs_error'] for row in equivalence), latency_rows=len(raw))
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True, help='Новая папка результатов')
    parser.add_argument('--runs', type=int, default=100)
    parser.add_argument('--component-runs', type=int, default=300)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    benchmark(args.model, args.checkpoint, args.output, args.runs, args.component_runs, args.warmup, args.threads)


if __name__ == '__main__':
    main()
