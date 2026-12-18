import numpy as np
import pytest

from src.benchmark_onnx import latency_stats, validate_graph
from src.export_onnx import export
from src.model import make_model


def test_latency_stats_uses_milliseconds_and_linear_percentiles():
    result = latency_stats([1, 2, 3, 4, 5])
    assert result['runs'] == 5
    assert result['p50_ms'] == 3
    assert result['p95_ms'] == pytest.approx(4.8)
    assert result['p99_ms'] == pytest.approx(4.96)
    assert result['mean_ms'] == 3


@pytest.mark.parametrize('values', [[], [0], [-1], [np.nan], [np.inf], [[1, 2]]])
def test_latency_stats_rejects_invalid_measurements(values):
    with pytest.raises(ValueError):
        latency_stats(values)


def test_validate_real_export_has_dynamic_batch_and_opset17(tmp_path):
    import torch
    config = {'model': 'unet', 'width': 8, 'num_classes': 3, 'class_ids': [0, 1, 8],
        'attention_8x8': True, 'diffusion_steps': 1000, 'schedule': 'linear'}
    path = tmp_path / 'weights.pt'
    torch.save({'model': make_model(config).state_dict(), 'config': config, 'epoch': 1}, path)
    output = tmp_path / 'model.onnx'
    export(path, output)
    assert validate_graph(output)[''] == 17


@pytest.mark.parametrize('opset,batch,error', [(16, 'batch', 'opset'), (17, 1, 'batch')])
def test_validate_graph_rejects_missing_requirements(tmp_path, opset, batch, error):
    import onnx
    from onnx import TensorProto, helper
    graph = helper.make_graph([helper.make_node('Identity', ['image'], ['noise'])], 'test',
        [helper.make_tensor_value_info('image', TensorProto.FLOAT, [batch, 3, 32, 32])],
        [helper.make_tensor_value_info('noise', TensorProto.FLOAT, [batch, 3, 32, 32])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', opset)])
    path = tmp_path / 'invalid.onnx'
    onnx.save(model, path)
    with pytest.raises(ValueError, match=error):
        validate_graph(path)
