
"""Run the clean FP32 baseline on the SST-2 validation dataset."""

import torch

from a2q.config import ConfigLoader
from a2q.data_io import (
    create_validation_dataloader,
    load_tokenized_dataset,
    load_tokenizer,
)
from a2q.evaluate import (
    benchmark_inference,
    compute_classification_metrics,
)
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

    print("Loading clean FP32 model...")
    model = load_model(config.paths.checkpoint_dir)

    print("Loading local tokenizer...")
    tokenizer = load_tokenizer(config.paths.checkpoint_dir)

    print("Loading tokenized SST-2 validation data...")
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

    print("Validation samples:", len(dataset))
    print("Starting FP32 inference benchmark...")

    outputs, timing = benchmark_inference(
        model,
        dataloader,
        warmup_runs=config.evaluation.warmup_runs,
        benchmark_runs=config.evaluation.benchmark_runs,
    )

    metrics = compute_classification_metrics(
        outputs["logits"],
        outputs["labels"],
    )

    num_samples = int(outputs["labels"].numel())

    metrics.update({
        "num_samples": num_samples,
        "warmup_runs": config.evaluation.warmup_runs,
        "benchmark_runs": config.evaluation.benchmark_runs,
        "inference_latency_mean_s": timing["mean_s"],
        "inference_latency_std_s": timing["std_s"],
        "inference_latency_median_s": timing["median_s"],
        "inference_latency_ms_per_sample": (
            timing["mean_s"] * 1000 / num_samples
        ),
    })

    results_dir = config.paths.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        outputs["logits"],
        results_dir / "fp32_logits.pt",
    )

    predictions = outputs["logits"].argmax(dim=1)

    torch.save(
        {
            "idx": outputs["idx"],
            "labels": outputs["labels"],
            "predictions": predictions,
        },
        results_dir / "fp32_predictions.pt",
    )

    write_json(
        metrics,
        results_dir / "fp32_metrics.json",
    )

    print("\nFP32 baseline completed.")
    print("Accuracy:", metrics["accuracy"])
    print("Positive F1:", metrics["f1_positive"])
    print("Validation loss:", metrics["loss"])
    print("Mean inference time (s):", timing["mean_s"])
    print("Saved logits:", results_dir / "fp32_logits.pt")
    print("Saved predictions:", results_dir / "fp32_predictions.pt")
    print("Saved metrics:", results_dir / "fp32_metrics.json")


if __name__ == "__main__":
    main()
