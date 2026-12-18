
"""Offline SST-2 validation data loading and tokenization utilities."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase


@dataclass(frozen=True)
class SST2Example:
    """One SST-2 validation example."""

    idx: int
    sentence: str
    label: int


class SST2TensorDataset(Dataset):
    """Tokenized SST-2 dataset with original sample indices."""

    def __init__(self, tensors: dict[str, Tensor]) -> None:
        self.tensors = tensors

        lengths = {tensor.size(0) for tensor in tensors.values()}
        if len(lengths) != 1:
            raise ValueError("All dataset tensors must have the same length")

    def __len__(self) -> int:
        return self.tensors["labels"].size(0)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {
            key: tensor[index]
            for key, tensor in self.tensors.items()
        }


def load_validation_examples(
    jsonl_path: str | Path,
    expected_samples: int = 872,
) -> list[SST2Example]:
    """Load validation examples and verify their order and labels."""
    path = Path(jsonl_path)

    if not path.is_file():
        raise FileNotFoundError(f"Validation file not found: {path}")

    examples: list[SST2Example] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
                example = SST2Example(
                    idx=int(row["idx"]),
                    sentence=str(row["sentence"]),
                    label=int(row["label"]),
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid validation data at line {line_number}"
                ) from exc

            if example.label not in (0, 1):
                raise ValueError(
                    f"Invalid label at line {line_number}: {example.label}"
                )

            examples.append(example)

    if len(examples) != expected_samples:
        raise ValueError(
            f"Expected {expected_samples} samples, got {len(examples)}"
        )

    expected_indices = list(range(expected_samples))
    actual_indices = [example.idx for example in examples]

    if actual_indices != expected_indices:
        raise ValueError(
            "Validation sample indices must be consecutive and in order"
        )

    return examples


def load_tokenizer(
    checkpoint_dir: str | Path = "data/checkpoints/bert_tiny_sst2_clean",
) -> PreTrainedTokenizerBase:
    """Load the tokenizer from the local checkpoint without internet access."""
    path = Path(checkpoint_dir)

    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {path}")

    return AutoTokenizer.from_pretrained(
        str(path),
        local_files_only=True,
    )


def tokenize_examples(
    examples: list[SST2Example],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
) -> dict[str, Tensor]:
    """Tokenize examples deterministically with fixed-length padding."""
    if not examples:
        raise ValueError("Cannot tokenize an empty dataset")

    if max_length < 1:
        raise ValueError("max_length must be positive")

    encoded = tokenizer(
        [example.sentence for example in examples],
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    tensors: dict[str, Tensor] = {
        key: value.cpu()
        for key, value in encoded.items()
        if key in ("input_ids", "attention_mask", "token_type_ids")
    }

    tensors["labels"] = torch.tensor(
        [example.label for example in examples],
        dtype=torch.long,
    )
    tensors["idx"] = torch.tensor(
        [example.idx for example in examples],
        dtype=torch.long,
    )

    return tensors


def _cache_fingerprint(
    jsonl_path: Path,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> str:
    """Create a fingerprint to prevent using an outdated tokenization cache."""
    digest = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()

    cache_info = {
        "data_sha256": digest,
        "tokenizer_name": tokenizer.name_or_path,
        "vocab_size": tokenizer.vocab_size,
        "max_length": max_length,
    }

    content = json.dumps(cache_info, sort_keys=True)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def load_tokenized_dataset(
    jsonl_path: str | Path,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
    cache_path: str | Path | None = "data/cache/sst2_validation_tokenized.pt",
    expected_samples: int = 872,
) -> SST2TensorDataset:
    """Load tokenized data from cache or tokenize and save it."""
    path = Path(jsonl_path)
    examples = load_validation_examples(path, expected_samples)
    fingerprint = _cache_fingerprint(path, tokenizer, max_length)

    if cache_path is not None:
        cache_file = Path(cache_path)

        if cache_file.is_file():
            try:
                cached: Any = torch.load(
                    cache_file,
                    map_location="cpu",
                    weights_only=True,
                )
                if (
                    isinstance(cached, dict)
                    and cached.get("fingerprint") == fingerprint
                    and isinstance(cached.get("tensors"), dict)
                ):
                    return SST2TensorDataset(cached["tensors"])
            except (OSError, RuntimeError, ValueError, EOFError):
                pass

    tensors = tokenize_examples(examples, tokenizer, max_length)

    if cache_path is not None:
        cache_file = Path(cache_path)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"fingerprint": fingerprint, "tensors": tensors},
            cache_file,
        )

    return SST2TensorDataset(tensors)


def create_validation_dataloader(
    dataset: SST2TensorDataset,
    batch_size: int = 32,
    seed: int = 42,
) -> DataLoader:
    """Create a deterministic validation DataLoader without shuffling."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        generator=generator,
    )
