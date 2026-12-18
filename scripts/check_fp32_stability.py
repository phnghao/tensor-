
"""Check reproducibility of clean FP32 inference."""

import torch

from a2q.config import ConfigLoader
from a2q.data_io import (
    create_validation_dataloader,
    load_tokenized_dataset,
    load_tokenizer,
)
from a2q.evaluate import run_inference
from a2q.model_io import load_model
from a2q.results_io import write_json
from a2q.seeding import set_deterministic_env


def main() -> None:
    config = ConfigLoader().load()

    set_deterministic_env(
        seed=config.settings.seed,
        num_threads=config.settings.cpu_threads,
        offline_mode=config.settings.offline_mode,
    )

    model = load_model(config.paths.checkpoint_dir)
    tokenizer = load_tokenizer(config.paths.checkpoint_dir)

    dataset = load_tokenized_dataset(
        jsonl_path=config.paths.dataset_path,
        tokenizer=tokenizer,
        max_length=config.inference.max_length,
        expected_samples=872,
    )

    dataloader = create_validation_dataloader(
        dataset,
        batch_size=config.inference.batch_size,
        seed=config.settings.seed,
    )

    print("Running FP32 inference 3 times...")

    outputs = [
        run_inference(model, dataloader)
        for _ in range(3)
    ]

    reference = outputs[0]

    logits_identical = all(
        torch.equal(reference["logits"], result["logits"])
        for result in outputs[1:]
    )

    predictions = [
        result["logits"].argmax(dim=1)
        for result in outputs
    ]

    predictions_identical = all(
        torch.equal(predictions[0], result)
        for result in predictions[1:]
    )

    max_abs_difference = max(
        (reference["logits"] - result["logits"]).abs().max().item()
        for result in outputs[1:]
    )

    indices_identical = all(
        torch.equal(reference["idx"], result["idx"])
        for result in outputs[1:]
    )

    result = {
        "num_runs": len(outputs),
        "num_samples": len(dataset),
        "logits_identical": logits_identical,
        "predictions_identical": predictions_identical,
        "indices_identical": indices_identical,
        "max_abs_logit_difference": max_abs_difference,
        "stable": (
            logits_identical
            and predictions_identical
            and indices_identical
        ),
    }

    write_json(
        result,
        config.paths.results_dir / "fp32_stability.json",
    )

    print("Logits identical:", logits_identical)
    print("Predictions identical:", predictions_identical)
    print("Sample order identical:", indices_identical)
    print("Maximum absolute logit difference:", max_abs_difference)
    print("Stable:", result["stable"])

    if not result["stable"]:
        raise RuntimeError("FP32 inference stability check failed")


if __name__ == "__main__":
    main()
