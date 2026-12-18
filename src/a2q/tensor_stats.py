
"""Statistical utilities for analyzing model weight tensors."""

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from a2q.results_io import write_table_csv

DEFAULT_PERCENTILES = (50, 90, 95, 99, 99.9)


def compute_tensor_stats(
    tensor: Tensor,
    percentiles: tuple[float, ...] = DEFAULT_PERCENTILES,
) -> dict[str, int | float]:
    """Compute descriptive statistics for a tensor."""
    if tensor.numel() == 0:
        raise ValueError("Cannot compute statistics for an empty tensor")

    if not tensor.is_floating_point():
        raise TypeError("Tensor must have a floating-point dtype")

    if not torch.isfinite(tensor).all():
        raise ValueError("Tensor contains NaN or infinite values")

    if any(p < 0 or p > 100 for p in percentiles):
        raise ValueError("Percentiles must be between 0 and 100")

    values = tensor.detach().to(dtype=torch.float64).reshape(-1)
    absolute_values = values.abs()

    mean = values.mean()
    centered = values - mean
    variance = centered.square().mean()

    if variance.item() == 0:
        kurtosis_excess = 0.0
    else:
        fourth_moment = centered.pow(4).mean()
        kurtosis_excess = (
            fourth_moment / variance.square()
        ).item() - 3.0

    stats: dict[str, int | float] = {
        "num_elements": values.numel(),
        "mean": mean.item(),
        "std": values.std(unbiased=False).item(),
        "absmax": absolute_values.max().item(),
        "kurtosis_excess": kurtosis_excess,
    }

    for percentile in percentiles:
        value = torch.quantile(
            absolute_values,
            percentile / 100.0,
        ).item()

        stats[f"abs_p{percentile:g}"] = value

    return stats


def collect_linear_weight_stats(
    model: nn.Module,
    percentiles: tuple[float, ...] = DEFAULT_PERCENTILES,
) -> list[dict[str, Any]]:
    """Collect weight statistics from all Linear layers in a model."""
    rows: list[dict[str, Any]] = []

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue

        stats = compute_tensor_stats(
            module.weight,
            percentiles=percentiles,
        )

        rows.append({
            "layer_name": name,
            "tensor_name": "weight",
            "shape": str(tuple(module.weight.shape)),
            **stats,
        })

    return rows


def save_tensor_stats(
    rows: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Save tensor statistics to a CSV file."""
    if not rows:
        raise ValueError("No tensor statistics to save")

    return write_table_csv(rows, output_path)
