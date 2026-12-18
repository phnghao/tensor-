
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from a2q.evaluate import (
    benchmark_inference,
    compute_classification_metrics,
    run_inference,
)


class DummyModel(nn.Module):
    """A deterministic model for evaluation tests."""

    def forward(self, input_ids, attention_mask):
        score = input_ids[:, 0].float()

        logits = torch.stack((-score, score), dim=1)

        return SimpleNamespace(logits=logits)


def create_loader():
    samples = [
        {
            "input_ids": torch.tensor([0, 0]),
            "attention_mask": torch.tensor([1, 0]),
            "labels": torch.tensor(0),
            "idx": torch.tensor(0),
        },
        {
            "input_ids": torch.tensor([1, 0]),
            "attention_mask": torch.tensor([1, 0]),
            "labels": torch.tensor(1),
            "idx": torch.tensor(1),
        },
    ]

    return DataLoader(samples, batch_size=2)


def test_run_inference_preserves_outputs_and_order():
    model = DummyModel()
    outputs = run_inference(model, create_loader())

    assert outputs["logits"].shape == (2, 2)
    assert outputs["labels"].tolist() == [0, 1]
    assert outputs["idx"].tolist() == [0, 1]


def test_compute_classification_metrics():
    logits = torch.tensor([
        [2.0, 0.0],
        [0.0, 2.0],
    ])
    labels = torch.tensor([0, 1])

    metrics = compute_classification_metrics(logits, labels)

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["f1_positive"] == pytest.approx(1.0)
    assert metrics["loss"] > 0.0


def test_compute_classification_metrics_rejects_wrong_shape():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    labels = torch.tensor([1])

    with pytest.raises(ValueError, match="shape"):
        compute_classification_metrics(logits, labels)


def test_benchmark_inference():
    model = DummyModel()

    outputs, timing = benchmark_inference(
        model,
        create_loader(),
        warmup_runs=1,
        benchmark_runs=2,
    )

    assert outputs["idx"].tolist() == [0, 1]
    assert timing["mean_s"] > 0
    assert timing["std_s"] >= 0
    assert timing["median_s"] > 0
