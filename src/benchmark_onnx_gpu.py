"""ONNX CUDA: host round-trip, GPU-resident sampling и сохранённый FP32-граф."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import onnxruntime as ort
import torch

from .benchmark_onnx import describe_values, latency_stats, sha256, validate_graph, write_csv
from .data import conditional_class_ids
from .diffusion import Diffusion
from .model import make_model


def require_cuda():
    if 'CUDAExecutionProvider' not in ort.get_available_providers() or not torch.cuda.is_available():
        raise RuntimeError('Нужны CUDAExecutionProvider ONNX Runtime и доступная CUDA; CPU fallback запрещён')


def open_cuda_session(path, threads=4, profile_prefix=None):
    require_cuda()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if profile_prefix is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_prefix)
    session = ort.InferenceSession(str(path), sess_options=options,
        providers=[('CUDAExecutionProvider', {'device_id': 0, 'use_tf32': False}), 'CPUExecutionProvider'])
    if not session.get_providers() or session.get_providers()[0] != 'CUDAExecutionProvider':
        raise RuntimeError('CUDA session не активна; не выдаём CPU за GPU')
    session.disable_fallback()
    return session


def save_optimized_graph(path, output, threads=4):
    """Сериализация без CUDA-служебных Memcpy-узлов и NCHWc оптимизаций."""
    if Path(output).exists():
        raise FileExistsError(output)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    options.optimized_model_filepath = str(output)
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    del session
    return validate_graph(output)


def resident_predict(session, images, timesteps, labels=None):
    """CUDA tensors → ONNX CUDA → CUDA tensor, без CPU-копии изображения."""
    if images.device.type != 'cuda' or timesteps.device.type != 'cuda':
        raise ValueError('I/O Binding ожидает CUDA-тензоры')
    images, timesteps = images.contiguous(), timesteps.contiguous()
    result = torch.empty_like(images)
    binding = session.io_binding()
    inputs = [('image', images, np.float32), ('timestep', timesteps, np.int64)]
    if labels is not None:
        labels = labels.contiguous()
        inputs.append(('class_id', labels, np.int64))
    # PyTorch и ORT могут использовать разные CUDA streams: синхронизируем
    # производителей и потребителей явно, включая это в host latency.
    torch.cuda.synchronize()
    for name, value, dtype in inputs:
        binding.bind_input(name, 'cuda', 0, dtype, tuple(value.shape), value.data_ptr())
    binding.bind_output('noise', 'cuda', 0, np.float32, tuple(result.shape), result.data_ptr())
    session.run_with_iobinding(binding)
    binding.synchronize_outputs()
    torch.cuda.synchronize()
    return result


def profile_assignment(path, output, threads):
    session = open_cuda_session(path, threads, profile_prefix=output / 'cuda_profile')
    feed = {'image': np.zeros((1, 3, 32, 32), np.float32),
        'timestep': np.full(1, 500, np.int64), 'class_id': np.full(1, 2, np.int64)}
    session.run(['noise'], feed)
    torch.cuda.synchronize()
    profile = session.end_profiling()
    events = json.loads(Path(profile).read_text())
    counts = Counter((event['args']['provider'], event['args'].get('op_name'))
        for event in events if event.get('cat') == 'Node' and 'provider' in event.get('args', {}))
    if not counts[('CUDAExecutionProvider', 'Conv')]:
        raise RuntimeError('В профиле не подтверждена CUDA-свёртка')
    if any(provider != 'CUDAExecutionProvider' and op in
            ('Conv', 'Gemm', 'MatMul', 'FusedMatMul', 'InstanceNormalization', 'Softmax')
            for provider, op in counts):
        raise RuntimeError('Основные нейросетевые вычисления оказались не на CUDA')
    result = [{'provider': provider, 'op': op, 'kernel_events': count}
        for (provider, op), count in sorted(counts.items())]
    (output / 'provider_assignment.json').write_text(json.dumps(result, indent=2))
    del session
    return result


def benchmark_gpu(model_path, checkpoint_path, output, optimized_path,
                  runs=100, component_runs=300, warmup=20, threads=4):
    if min(runs, component_runs, warmup, threads) < 1:
        raise ValueError('Число прогонов, прогревов и потоков должно быть положительным')
    require_cuda()
    ort.preload_dlls()
    model_path, checkpoint_path, output, optimized_path = map(Path,
        (model_path, checkpoint_path, output, optimized_path))
    if optimized_path.exists() or optimized_path.with_suffix('.json').exists():
        raise FileExistsError('Нужно новое имя оптимизированного артефакта')
    metadata = json.loads(model_path.with_suffix('.json').read_text())
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    class_ids = conditional_class_ids(config)
    if (config != metadata['config'] or checkpoint['epoch'] != metadata['epoch']
            or checkpoint.get('weights_kind', 'raw') != metadata.get('weights_kind', 'raw')):
        raise ValueError('Метаданные ONNX не соответствуют checkpoint')
    if class_ids != [0, 1, 8] or config['diffusion_steps'] != 1000:
        raise ValueError('Этот протокол предназначен для итоговой трёхклассовой модели')
    validate_graph(model_path)
    model = make_model(config).eval()
    model.load_state_dict(checkpoint['model'])
    del checkpoint
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    optimized_path.parent.mkdir(parents=True, exist_ok=True)
    # Включаем прежние неотслеживаемые результаты этапа 5 и исходники.
    paths = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
        text=True).split('\0')
    protected = {str(path): sha256(path) for path in map(Path, filter(None, paths))
        if path.is_file() and not path.is_relative_to(output)}
    protected.update({str(path): sha256(path) for path in (model_path, checkpoint_path)})
    (output / 'protected_before.json').write_text(json.dumps(protected, indent=2))
    source_names = ('benchmark_onnx_gpu.py', 'benchmark_onnx.py', 'diffusion.py', 'model.py', 'data.py')
    modes = [('ddim', 25, 4), ('ddim', 50, 1), ('ddim', 50, 4),
        ('ddpm', 50, 1), ('ddpm', 50, 4), ('ddpm', 1000, 1)]
    protocol = {'version': 1, 'status': 'running', 'model': str(model_path),
        'checkpoint': str(checkpoint_path), 'optimized_model': str(optimized_path),
        'config': config, 'epoch': metadata['epoch'], 'weights_kind': metadata.get('weights_kind', 'raw'),
        'sha256': {str(path): sha256(path) for path in (model_path, model_path.with_suffix('.json'), checkpoint_path)},
        'source_sha256': {name: sha256(Path(__file__).parent / name) for name in source_names},
        'gpu': torch.cuda.get_device_name(), 'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(), 'torch': torch.__version__,
        'onnxruntime': ort.__version__, 'onnxruntime_module': ort.__file__,
        'available_providers': ort.get_available_providers(), 'provider_options': {'use_tf32': False},
        'precision': 'FP32; no quantization; no TF32', 'threads': threads,
        'inter_op_threads': 1, 'graph_optimization': 'ORT_ENABLE_ALL for all timed variants',
        'serialized_optimization': 'CPUExecutionProvider ORT_ENABLE_EXTENDED; standard ONNX checker; no CUDA Memcpy serialization',
        'runs': runs, 'component_runs': component_runs, 'warmup_per_mode': warmup,
        'component_batches': [1, 4, 8], 'component_timestep': 500,
        'modes': modes, 'seed': 42, 'cifar_id': 8, 'percentile_method': 'linear',
        'timing': 'perf_counter_ns; CUDA synchronize before and after every measured call',
        'variants': {'host_roundtrip': 'original ONNX CUDA; session.run CPU numpy I/O; sampler CPU',
            'resident': 'original ONNX CUDA; I/O Binding with CUDA tensors; sampler CUDA',
            'resident_optimized': 'serialized optimized ONNX CUDA; same I/O Binding and CUDA sampler'},
        'controls': 'same checkpoint, FP32, seeds, class, modes, batch, threads and runtime version; '
            'host vs resident also changes sampler device and RNG implementation, not isolated I/O binding effect',
        'excludes': ['warmup', 'model loading', 'HTTP', 'PNG/base64', 'SR', 'FID', 'queue'],
        'threshold': 1e-3, 'profile_scope': 'separate session; profiling disabled for timed sessions',
        'gpu_fallback': 'CUDA required; profile verifies neural ops; CPU shape ops allowed and reported',
        'limitations': 'fixed order; uncontrolled background GPU load/clocks; fixed seed/input; '
            'p99 over 100 sampling runs exploratory, not SLA; CPU and CUDA RNG produce different initial images'}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
    (output / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    assignments = profile_assignment(model_path, output, threads)
    save_optimized_graph(model_path, optimized_path, threads)
    original = open_cuda_session(model_path, threads)
    optimized = open_cuda_session(optimized_path, threads)
    validate_graph(optimized_path)
    generator = torch.Generator().manual_seed(42)
    errors = []
    with torch.inference_mode():
        for batch in (1, 4, 8):
            for timestep in (0, 500, 999):
                for local_id in range(3):
                    x = torch.randn(batch, 3, 32, 32, generator=generator)
                    t, labels = torch.full((batch,), timestep), torch.full((batch,), local_id)
                    expected = model(x, t, labels).numpy()
                    feed = {'image': x.numpy(), 'timestep': t.numpy(), 'class_id': labels.numpy()}
                    for variant, session, resident in [('host_roundtrip', original, False),
                            ('resident', original, True), ('resident_optimized', optimized, True)]:
                        actual = (resident_predict(session, x.cuda(), t.cuda(), labels.cuda()).cpu().numpy()
                            if resident else session.run(['noise'], feed)[0])
                        error = float(np.abs(actual - expected).max())
                        if actual.shape != expected.shape or not np.isfinite(error) or error > 1e-3:
                            raise RuntimeError(f'GPU equivalence failed: {variant=}, {error=}')
                        errors.append({'variant': variant, 'batch': batch, 'timestep': timestep,
                            'local_id': local_id, 'cifar_id': class_ids[local_id], 'max_abs_error': error})
    write_csv(output / 'equivalence.csv', errors)
    del model
    print('GPU equivalence passed:', len(errors), 'cases; max error:', max(row['max_abs_error'] for row in errors), flush=True)
    raw, summaries = [], []

    def measure(variant, scope, batch, sampler, steps, function, repeats):
        for _ in range(warmup):
            function()
        values = []
        for index in range(repeats):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            result = function()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            del result
            values.append(elapsed)
            raw.append({'variant': variant, 'scope': scope, 'batch': batch, 'sampler': sampler,
                'steps': steps, 'iteration': index, 'milliseconds': elapsed})
        row = {'variant': variant, 'scope': scope, 'batch': batch, 'sampler': sampler,
            'steps': steps, **latency_stats(values)}
        summaries.append(row)
        print(row, flush=True)

    for variant, session, resident in [('host_roundtrip', original, False),
            ('resident', original, True), ('resident_optimized', optimized, True)]:
        for batch in (1, 4, 8):
            x = torch.randn(batch, 3, 32, 32, generator=torch.Generator().manual_seed(42))
            t, labels = torch.full((batch,), 500), torch.full((batch,), 2)
            if resident:
                x, t, labels = x.cuda(), t.cuda(), labels.cuda()
                function = lambda: resident_predict(session, x, t, labels)
            else:
                feed = {'image': x.numpy(), 'timestep': t.numpy(), 'class_id': labels.numpy()}
                function = lambda: session.run(['noise'], feed)
            measure(variant, 'unet_call', batch, '', 1, function, component_runs)
        diffusion = Diffusion(config['diffusion_steps'], config['schedule'], 'cuda' if resident else 'cpu')
        for sampler, steps, batch in modes:
            labels = torch.full((batch,), 2, dtype=torch.long, device='cuda' if resident else 'cpu')

            def predict(images, timesteps):
                if resident:
                    return resident_predict(session, images, timesteps, labels)
                feed = {'image': images.numpy(), 'timestep': timesteps.numpy(), 'class_id': labels.numpy()}
                return torch.from_numpy(session.run(['noise'], feed)[0])

            measure(variant, 'sampling', batch, sampler, steps,
                lambda: diffusion.sample(predict, batch, steps, sampler, 42), runs)
    write_csv(output / 'latency_raw.csv', raw)
    write_csv(output / 'latency_summary.csv', summaries)
    candidate = {**metadata, 'source_onnx': str(model_path), 'source_onnx_sha256': sha256(model_path),
        'onnx_sha256': sha256(optimized_path), 'onnx_bytes': optimized_path.stat().st_size,
        'optimization': 'ORT_ENABLE_EXTENDED serialized on CPU; executed with CUDA ORT_ENABLE_ALL',
        'portability': 'ONNX Runtime optimized candidate with possible contrib ops; original export remains reference',
        'max_abs_error': max(row['max_abs_error'] for row in errors if row['variant'] == 'resident_optimized'),
        'benchmark': str(output), 'quantization': 'not applied; FP32'}
    optimized_path.with_suffix('.json').write_text(json.dumps(candidate, indent=2, ensure_ascii=False))
    changed = [path for path, digest in protected.items() if not Path(path).is_file() or sha256(path) != digest]
    (output / 'preservation_check.json').write_text(json.dumps({'checked_files': len(protected),
        'changed': changed, 'passed': not changed}, indent=2))
    if changed:
        raise RuntimeError('За время замера изменились защищённые файлы')
    protocol.update(status='completed', active_providers=original.get_providers(),
        active_provider_options=original.get_provider_options(),
        inputs=describe_values(original.get_inputs()), outputs=describe_values(original.get_outputs()),
        max_abs_error=max(row['max_abs_error'] for row in errors), equivalence_cases=len(errors),
        latency_rows=len(raw), original_onnx_bytes=model_path.stat().st_size,
        optimized_onnx_bytes=optimized_path.stat().st_size, optimized_onnx_sha256=sha256(optimized_path),
        provider_assignment=assignments)
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--optimized-model', required=True)
    parser.add_argument('--runs', type=int, default=100)
    parser.add_argument('--component-runs', type=int, default=300)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    benchmark_gpu(args.model, args.checkpoint, args.output, args.optimized_model,
        args.runs, args.component_runs, args.warmup, args.threads)


if __name__ == '__main__':
    main()
