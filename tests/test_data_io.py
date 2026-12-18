
import json

import pytest
import torch

from a2q.data_io import (
    SST2Example,
    SST2TensorDataset,
    create_validation_dataloader,
    load_tokenized_dataset,
    load_validation_examples,
    tokenize_examples,
)


class FakeTokenizer:
    """Small tokenizer for unit tests without downloading a model."""

    name_or_path = "fake-tokenizer"
    vocab_size = 100

    def __call__(
        self,
        sentences,
        padding,
        truncation,
        max_length,
        return_tensors,
    ):
        assert padding == "max_length"
        assert truncation is True
        assert return_tensors == "pt"

        input_ids = torch.zeros(
            (len(sentences), max_length),
            dtype=torch.long,
        )
        attention_mask = torch.zeros_like(input_ids)

        for i, sentence in enumerate(sentences):
            length = min(len(sentence.split()), max_length)
            input_ids[i, :length] = 1
            attention_mask[i, :length] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }


def write_jsonl(path, count=2):
    rows = [
        {
            "idx": i,
            "sentence": f"sample sentence {i}",
            "label": i % 2,
        }
        for i in range(count)
    ]

    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_load_validation_examples_preserves_order(tmp_path):
    path = tmp_path / "validation.jsonl"
    write_jsonl(path)

    examples = load_validation_examples(path, expected_samples=2)

    assert len(examples) == 2
    assert [item.idx for item in examples] == [0, 1]
    assert [item.label for item in examples] == [0, 1]


def test_load_validation_examples_rejects_wrong_count(tmp_path):
    path = tmp_path / "validation.jsonl"
    write_jsonl(path)

    with pytest.raises(ValueError, match="Expected"):
        load_validation_examples(path, expected_samples=872)


def test_load_validation_examples_rejects_wrong_order(tmp_path):
    path = tmp_path / "validation.jsonl"
    rows = [
        {"idx": 1, "sentence": "second", "label": 1},
        {"idx": 0, "sentence": "first", "label": 0},
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="indices"):
        load_validation_examples(path, expected_samples=2)


def test_tokenize_examples():
    examples = [
        SST2Example(0, "good movie", 1),
        SST2Example(1, "bad movie", 0),
    ]

    tensors = tokenize_examples(examples, FakeTokenizer(), max_length=8)

    assert tensors["input_ids"].shape == (2, 8)
    assert tensors["labels"].tolist() == [1, 0]
    assert tensors["idx"].tolist() == [0, 1]


def test_tokenized_dataset_cache(tmp_path):
    path = tmp_path / "validation.jsonl"
    cache = tmp_path / "cache" / "validation.pt"
    write_jsonl(path)

    tokenizer = FakeTokenizer()

    first = load_tokenized_dataset(
        path,
        tokenizer,
        max_length=8,
        cache_path=cache,
        expected_samples=2,
    )
    second = load_tokenized_dataset(
        path,
        tokenizer,
        max_length=8,
        cache_path=cache,
        expected_samples=2,
    )

    assert len(first) == 2
    assert len(second) == 2
    assert torch.equal(first[0]["input_ids"], second[0]["input_ids"])
    assert cache.is_file()


def test_validation_dataloader_keeps_order():
    tensors = {
        "input_ids": torch.arange(20).reshape(10, 2),
        "labels": torch.arange(10),
        "idx": torch.arange(10),
    }
    dataset = SST2TensorDataset(tensors)

    loader = create_validation_dataloader(dataset, batch_size=4)

    indices = torch.cat([batch["idx"] for batch in loader])

    assert indices.tolist() == list(range(10))
