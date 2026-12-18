
"""Utilities for loading and manipulating the frozen BERT-Tiny model."""

from copy import deepcopy
from pathlib import Path

import torch
from torch import Tensor, nn
from transformers import AutoModelForSequenceClassification


def load_model(
    checkpoint_dir: str | Path = "data/checkpoints/bert_tiny_sst2_clean",
) -> nn.Module:
    """Load the fine-tuned model from a local checkpoint in offline mode."""
    checkpoint_path = Path(checkpoint_dir)

    if not checkpoint_path.is_dir():
        raise FileNotFoundError(
            f"Checkpoint directory does not exist: {checkpoint_path}"
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(checkpoint_path),
        local_files_only=True,
    )

    model.to("cpu")
    model.eval()

    return model


def clone_model(model: nn.Module) -> nn.Module:
    """Create an independent copy of a model."""
    return deepcopy(model)


def get_linear_weight(layer: nn.Linear) -> Tensor:
    """Return a detached copy of a Linear layer's weight."""
    if not isinstance(layer, nn.Linear):
        raise TypeError("layer must be an instance of torch.nn.Linear")

    return layer.weight.detach().clone()


def set_linear_weight(layer: nn.Linear, weight: Tensor) -> None:
    """Replace a Linear layer's weight without changing its Parameter object."""
    if not isinstance(layer, nn.Linear):
        raise TypeError("layer must be an instance of torch.nn.Linear")

    if not isinstance(weight, Tensor):
        raise TypeError("weight must be a torch.Tensor")

    if weight.shape != layer.weight.shape:
        raise ValueError(
            f"Weight shape mismatch: expected {tuple(layer.weight.shape)}, "
            f"got {tuple(weight.shape)}"
        )

    with torch.no_grad():
        layer.weight.copy_(
            weight.to(
                device=layer.weight.device,
                dtype=layer.weight.dtype,
            )
        )
