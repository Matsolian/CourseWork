import pytest
import torch

from src.benchmark_onnx_gpu import require_cuda, resident_predict, save_optimized_graph


def test_gpu_benchmark_rejects_missing_cuda_provider(monkeypatch):
    monkeypatch.setattr('src.benchmark_onnx_gpu.ort.get_available_providers', lambda: ['CPUExecutionProvider'])
    with pytest.raises(RuntimeError, match='CUDAExecutionProvider'):
        require_cuda()


def test_gpu_benchmark_rejects_missing_cuda_device(monkeypatch):
    monkeypatch.setattr('src.benchmark_onnx_gpu.ort.get_available_providers', lambda: ['CUDAExecutionProvider'])
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA'):
        require_cuda()


def test_resident_predict_rejects_cpu_tensor_before_using_session():
    with pytest.raises(ValueError, match='CUDA'):
        resident_predict(None, torch.zeros(1, 3, 32, 32), torch.zeros(1, dtype=torch.long))


def test_serialized_graph_is_valid_without_cuda_copy_nodes(tmp_path):
    import onnx
    from src.export_onnx import export
    from src.model import make_model
    config = {'model': 'unet', 'width': 8, 'num_classes': 3, 'class_ids': [0, 1, 8],
        'attention_8x8': True, 'diffusion_steps': 1000, 'schedule': 'linear'}
    checkpoint = tmp_path / 'model.pt'
    torch.save({'model': make_model(config).state_dict(), 'config': config, 'epoch': 1}, checkpoint)
    original, optimized = tmp_path / 'original.onnx', tmp_path / 'optimized.onnx'
    export(checkpoint, original)
    assert save_optimized_graph(original, optimized)[''] == 17
    assert not any(node.op_type.startswith('Memcpy') for node in onnx.load(optimized).graph.node)
    with pytest.raises(FileExistsError):
        save_optimized_graph(original, optimized)
