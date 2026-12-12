import json

import pytest
import torch

from src.export_onnx import export
from src.model import SpatialAttention, make_model


def test_attention_starts_as_identity_and_preserves_shared_initialization_and_rng():
    config = {'model': 'unet', 'width': 8, 'num_classes': 3, 'class_ids': [0, 1, 8]}
    torch.manual_seed(42)
    control = make_model(config)
    reference_rng = torch.get_rng_state().clone()
    torch.manual_seed(42)
    candidate = make_model(dict(config, attention_8x8=True))
    assert torch.equal(reference_rng, torch.get_rng_state())
    assert all(torch.equal(value, candidate.state_dict()[key]) for key, value in control.state_dict().items())
    x = torch.randn(2, 3, 32, 32)
    t, labels = torch.tensor([100, 500]), torch.tensor([0, 2])
    assert torch.equal(control(x, t, labels), candidate(x, t, labels))
    assert isinstance(candidate.attention, SpatialAttention)
    assert not any('attention.' in key for key in control.state_dict())


def test_attention_has_finite_gradients_and_changes_output_after_projection_update():
    attention = SpatialAttention(32)
    x = torch.randn(2, 32, 8, 8, requires_grad=True)
    assert torch.equal(attention(x), x)
    with torch.no_grad():
        torch.nn.init.normal_(attention.projection.weight, std=.01)
    result = attention(x)
    assert result.shape == x.shape and not torch.allclose(result, x)
    result.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in attention.parameters())
    assert attention.qkv.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('config', [
    {'model': 'unet', 'width': 8, 'attention_8x8': 'true'},
    {'model': 'cnn', 'width': 8, 'attention_8x8': True},
])
def test_invalid_attention_config_is_rejected(config):
    with pytest.raises(ValueError, match='attention_8x8'):
        make_model(config)


def test_nonidentity_attention_exports_with_dynamic_batch_and_all_classes(tmp_path):
    config = {'model': 'unet', 'width': 8, 'num_classes': 3, 'class_ids': [0, 1, 8],
        'attention_8x8': True, 'schedule': 'linear', 'diffusion_steps': 10}
    model = make_model(config)
    with torch.no_grad():
        torch.nn.init.normal_(model.attention.projection.weight, std=.01)
    checkpoint = tmp_path / 'attention.pt'
    torch.save({'config': config, 'epoch': 0, 'model': model.state_dict()}, checkpoint)
    output = tmp_path / 'attention.onnx'
    export(checkpoint, output)
    metadata = json.loads(output.with_suffix('.json').read_text())
    assert metadata['config']['attention_8x8']
    assert metadata['max_abs_error'] < 1e-3
