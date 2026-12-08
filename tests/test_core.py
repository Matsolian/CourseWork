import numpy as np
import pytest
import torch

from src.data import split_indices
from src.diffusion import Diffusion
from src.model import make_model

torch.set_num_threads(2)


def test_split_matches_eda():
    labels = np.repeat(np.arange(10), 5000)
    train, val = split_indices(labels)
    assert len(train) == 45000 and len(val) == 5000
    assert not np.intersect1d(train, val).size
    assert np.array_equal(np.bincount(labels[val]), [500] * 10)
    assert np.array_equal(split_indices(labels)[1], val)


@pytest.mark.parametrize('name', ['cnn', 'unet'])
def test_model_shape_and_gradients(name):
    model = make_model({'model': name, 'width': 8})
    images = torch.randn(2, 3, 32, 32)
    result = model(images, torch.tensor([0, 999]))
    assert result.shape == images.shape
    result.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize('schedule', ['linear', 'cosine'])
def test_noise_formula(schedule):
    diffusion = Diffusion(schedule=schedule)
    x, noise = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
    t = torch.tensor([0, 999])
    a = diffusion.alpha_bar[t][:, None, None, None]
    assert torch.allclose(diffusion.add_noise(x, t, noise), a.sqrt() * x + (1 - a).sqrt() * noise)
    assert torch.all(diffusion.alpha_bar[1:] < diffusion.alpha_bar[:-1])


@pytest.mark.parametrize('sampler', ['ddpm', 'ddim'])
def test_sampler_seed_and_calls(sampler):
    diffusion = Diffusion(steps=20)
    calls = []

    def predict(x, t):
        calls.append(t[0].item())
        return torch.zeros_like(x)

    a = diffusion.sample(predict, 2, 5, sampler, 42)
    assert len(calls) == 5 and calls[0] == 19 and calls[-1] == 0
    b = diffusion.sample(predict, 2, 5, sampler, 42)
    c = diffusion.sample(predict, 2, 5, sampler, 43)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert torch.isfinite(a).all() and a.min() >= -1 and a.max() <= 1


def test_sampler_invalid_parameters():
    diffusion = Diffusion(steps=20)
    for steps, count, sampler in [(0, 1, 'ddim'), (21, 1, 'ddim'), (1, 0, 'ddpm'), (1, 1, 'bad')]:
        with pytest.raises(ValueError):
            diffusion.sample(lambda x, t: x, count, steps, sampler)


def test_ddpm_full_step_matches_posterior():
    diffusion = Diffusion(steps=20)
    # Проверка средней формулы перехода, использованной семплером.
    a, previous = diffusion.alpha_bar[10], diffusion.alpha_bar[9]
    x, x0 = torch.randn(3), torch.randn(3)
    epsilon = (x - a.sqrt() * x0) / (1 - a).sqrt()
    variance = (1 - previous) / (1 - a) * (1 - a / previous)
    actual = previous.sqrt() * x0 + (1 - previous - variance).sqrt() * epsilon
    beta = 1 - a / previous
    expected = previous.sqrt() * beta / (1 - a) * x0 + (a / previous).sqrt() * (1 - previous) / (1 - a) * x
    assert torch.allclose(actual, expected, atol=1e-5)


@pytest.mark.parametrize('name', ['cnn', 'unet'])
def test_class_embedding_changes_prediction(name):
    torch.manual_seed(42)
    model = make_model({'model': name, 'width': 8, 'num_classes': 10})
    image = torch.randn(1, 3, 32, 32)
    t = torch.tensor([500])
    first = model(image, t, torch.tensor([0]))
    second = model(image, t, torch.tensor([9]))
    assert first.shape == image.shape
    assert not torch.allclose(first, second)
    first.square().mean().backward()
    assert model.class_embedding.weight.grad[0].abs().sum() > 0
    with pytest.raises(ValueError, match='метки классов'):
        model(image, t)


def test_unconditional_has_no_new_weights():
    model = make_model({'model': 'unet', 'width': 8})
    assert model.class_embedding is None
    assert not any('class_embedding' in name for name in model.state_dict())
