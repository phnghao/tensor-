
"""FP16 weight-only fake quantization utilities."""

from copy import deepcopy
from typing import Any

import torch
from torch import Tensor, nn


def fake_quantize_fp16_tensor(
    tensor: Tensor,
) -> tuple[Tensor, dict[str, int | float]]:
    """Round a floating-point tensor through FP16 and restore its dtype."""
    if not tensor.is_floating_point():
        raise TypeError("Tensor must have a floating-point dtype")

    if tensor.numel() == 0:
        raise ValueError("Cannot quantize an empty tensor")

    if not torch.isfinite(tensor).all():
        raise ValueError("Input tensor contains NaN or infinite values")

    original = tensor.detach()
    quantized_fp16 = original.to(torch.float16)
    quantized = quantized_fp16.to(dtype=original.dtype)

    original64 = original.to(torch.float64)
    quantized64 = quantized.to(torch.float64)
    error = quantized64 - original64

    original_norm = torch.linalg.vector_norm(original64).item()
    error_norm = torch.linalg.vector_norm(error).item()

    relative_l2_error = (
        error_norm / original_norm
        if original_norm > 0
        else 0.0
    )

    stats: dict[str, int | float] = {
        "num_elements": original.numel(),
        "overflow_count": int(torch.isinf(quantized_fp16).sum().item()),
        "underflow_to_zero_count": int(
            ((original != 0) & (quantized_fp16 == 0)).sum().item()
        ),
        "subnormal_count": int(
            (
                (quantized_fp16 != 0)
                & (quantized_fp16.abs() < torch.finfo(torch.float16).tiny)
            ).sum().item()
        ),
        "mse": error.square().mean().item(),
        "max_abs_error": error.abs().max().item(),
        "relative_l2_error": relative_l2_error,
        "original_l2_norm": original_norm,
        "error_l2_norm": error_norm,
    }

    return quantized, stats


def apply_fp16_weight_only(
    model: nn.Module,
) -> tuple[nn.Module, list[dict[str, Any]], dict[str, int | float]]:
    """Quantize Linear weights on a cloned model and return error statistics.

    Only nn.Linear.weight tensors are quantized. Biases and other parameters
    remain unchanged. The returned model performs inference in its original
    floating-point dtype, normally FP32.
    """
    quantized_model = deepcopy(model)
    quantized_model.eval()

    layer_rows: list[dict[str, Any]] = []
    total_elements = 0
    total_overflow = 0
    total_underflow = 0
    total_subnormal = 0
    total_squared_error = 0.0
    total_original_norm_squared = 0.0
    total_error_norm_squared = 0.0
    max_abs_error = 0.0

    for name, module in quantized_model.named_modules():
        if not isinstance(module, nn.Linear):
            continue

        quantized_weight, stats = fake_quantize_fp16_tensor(
            module.weight
        )

        with torch.no_grad():
            module.weight.copy_(quantized_weight)

        layer_rows.append({
            "layer_name": name,
            "shape": str(tuple(module.weight.shape)),
            **stats,
        })

        total_elements += int(stats["num_elements"])
        total_overflow += int(stats["overflow_count"])
        total_underflow += int(stats["underflow_to_zero_count"])
        total_subnormal += int(stats["subnormal_count"])
        total_squared_error += float(stats["mse"]) * int(
            stats["num_elements"]
        )
        total_original_norm_squared += float(stats["original_l2_norm"]) ** 2
        total_error_norm_squared += float(stats["error_l2_norm"]) ** 2
        max_abs_error = max(
            max_abs_error,
            float(stats["max_abs_error"]),
        )

    if not layer_rows:
        raise ValueError("Model contains no nn.Linear layers")

    total_mse = total_squared_error / total_elements
    original_norm = total_original_norm_squared**0.5
    error_norm = total_error_norm_squared**0.5
    total_relative_l2 = (
        error_norm / original_norm if original_norm > 0 else 0.0
    )

    overall_stats: dict[str, int | float] = {
        "num_linear_layers": len(layer_rows),
        "num_elements": total_elements,
        "overflow_count": total_overflow,
        "underflow_to_zero_count": total_underflow,
        "subnormal_count": total_subnormal,
        "mse": total_mse,
        "max_abs_error": max_abs_error,
        "relative_l2_error": total_relative_l2,
    }

    return quantized_model, layer_rows, overall_stats
