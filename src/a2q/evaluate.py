
"""Inference and evaluation utilities for classification models."""

from statistics import mean, median, pstdev
from time import perf_counter

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader


def run_inference(
    model: nn.Module,
    dataloader: DataLoader,
) -> dict[str, Tensor]:
    """Run inference and collect logits, labels, and original indices."""
    model.eval()

    all_logits: list[Tensor] = []
    all_labels: list[Tensor] = []
    all_indices: list[Tensor] = []

    with torch.inference_mode():
        for batch in dataloader:
            model_inputs = {
                key: batch[key]
                for key in ("input_ids", "attention_mask", "token_type_ids")
                if key in batch
            }

            outputs = model(**model_inputs)

            if not hasattr(outputs, "logits"):
                raise ValueError("Model output does not contain logits")

            all_logits.append(outputs.logits.cpu())
            all_labels.append(batch["labels"].cpu())
            all_indices.append(batch["idx"].cpu())

    if not all_logits:
        raise ValueError("Cannot run inference on an empty DataLoader")

    return {
        "logits": torch.cat(all_logits, dim=0),
        "labels": torch.cat(all_labels, dim=0),
        "idx": torch.cat(all_indices, dim=0),
    }


def compute_classification_metrics(
    logits: Tensor,
    labels: Tensor,
) -> dict[str, float]:
    """Compute accuracy, positive-class F1, and cross-entropy loss."""
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError("Expected logits with shape (N, 2)")

    if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
        raise ValueError("Labels must have shape (N,) matching logits")

    if labels.numel() == 0:
        raise ValueError("Cannot evaluate an empty dataset")

    if not torch.isfinite(logits).all():
        raise ValueError("Logits contain NaN or infinite values")

    labels = labels.to(dtype=torch.long)
    predictions = logits.argmax(dim=1)

    accuracy = (predictions == labels).float().mean().item()

    true_positive = (
        (predictions == 1) & (labels == 1)
    ).sum().item()
    false_positive = (
        (predictions == 1) & (labels == 0)
    ).sum().item()
    false_negative = (
        (predictions == 0) & (labels == 1)
    ).sum().item()

    denominator = 2 * true_positive + false_positive + false_negative
    f1_positive = (
        2 * true_positive / denominator
        if denominator > 0
        else 0.0
    )

    loss = F.cross_entropy(logits, labels).item()

    return {
        "accuracy": accuracy,
        "f1_positive": f1_positive,
        "loss": loss,
    }


def benchmark_inference(
    model: nn.Module,
    dataloader: DataLoader,
    warmup_runs: int = 3,
    benchmark_runs: int = 15,
) -> tuple[dict[str, Tensor], dict[str, float]]:
    """Benchmark full validation inference and return its final outputs."""
    if warmup_runs < 0:
        raise ValueError("warmup_runs cannot be negative")

    if benchmark_runs < 1:
        raise ValueError("benchmark_runs must be at least 1")

    for _ in range(warmup_runs):
        run_inference(model, dataloader)

    durations: list[float] = []
    final_outputs: dict[str, Tensor] | None = None

    for _ in range(benchmark_runs):
        start = perf_counter()
        outputs = run_inference(model, dataloader)
        durations.append(perf_counter() - start)
        final_outputs = outputs

    if final_outputs is None:
        raise RuntimeError("Benchmark did not produce inference outputs")

    timing = {
        "mean_s": mean(durations),
        "std_s": pstdev(durations),
        "median_s": median(durations),
    }

    return final_outputs, timing
