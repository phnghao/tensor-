
from pathlib import Path

import pytest
import torch
from torch import nn

from a2q.model_io import (
    clone_model,
    get_linear_weight,
    load_model,
    set_linear_weight,
)


def test_clone_model_is_independent() -> None:
    model = nn.Linear(3, 2)
    cloned = clone_model(model)

    original_weight = get_linear_weight(model)
    new_weight = torch.ones_like(original_weight)

    set_linear_weight(cloned, new_weight)

    assert torch.equal(model.weight, original_weight)
    assert torch.equal(cloned.weight, new_weight)


def test_get_linear_weight_returns_copy() -> None:
    layer = nn.Linear(3, 2)
    weight = get_linear_weight(layer)

    weight.zero_()

    assert not torch.equal(layer.weight, weight)


def test_set_linear_weight() -> None:
    layer = nn.Linear(3, 2)
    new_weight = torch.ones_like(layer.weight)

    set_linear_weight(layer, new_weight)

    assert torch.equal(layer.weight, new_weight)


def test_set_linear_weight_rejects_wrong_shape() -> None:
    layer = nn.Linear(3, 2)
    wrong_weight = torch.ones(4, 4)

    with pytest.raises(ValueError):
        set_linear_weight(layer, wrong_weight)



@pytest.mark.skipif(
    not Path("data/checkpoints/bert_tiny_sst2_clean").is_dir(),
    reason="Checkpoint not prepared",
)
def test_load_model_from_local_checkpoint() -> None:
    model = load_model()

    assert isinstance(model, nn.Module)
    assert not model.training
    assert model.config.num_labels == 2

