
import pytest
import torch
from torch import nn

from a2q.fp16 import (
    apply_fp16_weight_only,
    fake_quantize_fp16_tensor,
)


def test_fake_quantize_fp16_rounding():
    tensor = torch.tensor([1.0004, 0.5, -2.0], dtype=torch.float32)

    quantized, stats = fake_quantize_fp16_tensor(tensor)

    expected = tensor.to(torch.float16).to(torch.float32)

    assert quantized.dtype == torch.float32
    assert torch.equal(quantized, expected)
    assert stats["num_elements"] == 3
    assert stats["overflow_count"] == 0


def test_fake_quantize_fp16_underflow_and_subnormal():
    tensor = torch.tensor([1e-9, 1e-5], dtype=torch.float32)

    quantized, stats = fake_quantize_fp16_tensor(tensor)

    assert quantized[0].item() == 0.0
    assert quantized[1].item() != 0.0
    assert stats["underflow_to_zero_count"] == 1
    assert stats["subnormal_count"] == 1


def test_fake_quantize_fp16_overflow():
    tensor = torch.tensor([70000.0], dtype=torch.float32)

    quantized, stats = fake_quantize_fp16_tensor(tensor)

    assert torch.isinf(quantized).all()
    assert stats["overflow_count"] == 1


def test_fake_quantize_fp16_rejects_non_float():
    with pytest.raises(TypeError, match="floating-point"):
        fake_quantize_fp16_tensor(torch.tensor([1, 2, 3]))


def test_apply_fp16_weight_only_clones_model():
    model = nn.Sequential(nn.Linear(2, 2))
    with torch.no_grad():
        model[0].weight.fill_(1.0004)

    original_weight = model[0].weight.detach().clone()

    quantized_model, rows, overall = apply_fp16_weight_only(model)

    assert torch.equal(model[0].weight, original_weight)
    assert torch.equal(
        quantized_model[0].weight,
        original_weight.to(torch.float16).to(torch.float32),
    )
    assert quantized_model is not model
    assert len(rows) == 1
    assert overall["num_linear_layers"] == 1
    assert overall["num_elements"] == 4
