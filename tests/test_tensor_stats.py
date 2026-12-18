
import math

import pytest
import torch
from torch import nn

from a2q.tensor_stats import (
    collect_linear_weight_stats,
    compute_tensor_stats,
    save_tensor_stats,
)


def test_compute_tensor_stats_hand_calculation():
    tensor = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])

    stats = compute_tensor_stats(tensor)

    assert stats["num_elements"] == 5
    assert stats["mean"] == pytest.approx(0.0)
    assert stats["std"] == pytest.approx(math.sqrt(2.0))
    assert stats["absmax"] == pytest.approx(2.0)
    assert stats["kurtosis_excess"] == pytest.approx(-1.3)


def test_compute_tensor_stats_percentiles():
    tensor = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

    stats = compute_tensor_stats(
        tensor,
        percentiles=(50, 90),
    )

    assert stats["abs_p50"] == pytest.approx(3.0)
    assert stats["abs_p90"] == pytest.approx(4.6)


def test_compute_tensor_stats_constant_tensor():
    tensor = torch.ones(5)

    stats = compute_tensor_stats(tensor)

    assert stats["std"] == pytest.approx(0.0)
    assert stats["kurtosis_excess"] == pytest.approx(0.0)


def test_compute_tensor_stats_rejects_empty_tensor():
    with pytest.raises(ValueError, match="empty"):
        compute_tensor_stats(torch.tensor([]))


def test_compute_tensor_stats_rejects_non_finite_values():
    tensor = torch.tensor([1.0, float("nan")])

    with pytest.raises(ValueError, match="NaN"):
        compute_tensor_stats(tensor)


def test_collect_linear_weight_stats():
    model = nn.Sequential(
        nn.Linear(3, 2),
        nn.ReLU(),
        nn.Linear(2, 1),
    )

    rows = collect_linear_weight_stats(model)

    assert len(rows) == 2
    assert rows[0]["layer_name"] == "0"
    assert rows[1]["layer_name"] == "2"
    assert rows[0]["tensor_name"] == "weight"


def test_save_tensor_stats(tmp_path):
    model = nn.Linear(2, 2)
    rows = collect_linear_weight_stats(model)

    output = tmp_path / "tensor_stats.csv"
    saved_path = save_tensor_stats(rows, output)

    assert saved_path.is_file()

    content = output.read_text(encoding="utf-8")
    assert "layer_name" in content
    assert "absmax" in content


def test_save_tensor_stats_rejects_empty_rows(tmp_path):
    with pytest.raises(ValueError, match="No tensor"):
        save_tensor_stats([], tmp_path / "empty.csv")
