
"""Run FP16 weight-only fake quantization on the clean BERT-Tiny model."""

import torch
import torch.nn.functional as F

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
from a2q.fp16 import apply_fp16_weight_only
from a2q.model_io import load_model
from a2q.results_io import write_json, write_table_csv
from a2q.seeding import set_deterministic_env


def main() -> None:
    config = ConfigLoader().load()

    set_deterministic_env(
        seed=config.settings.seed,
        num_threads=config.settings.cpu_threads,
        offline_mode=config.settings.offline_mode,
    )

    results_dir = config.paths.results_dir
    fp32_logits_path = results_dir / "fp32_logits.pt"

    if not fp32_logits_path.is_file():
        raise FileNotFoundError(
            "FP32 baseline logits not found. "
            "Run scripts/run_fp32_baseline.py first."
        )

    print("Loading clean FP32 model...")
    clean_model = load_model(config.paths.checkpoint_dir)

    print("Creating FP16 weight-only model...")
    fp16_model, layer_stats, weight_stats = apply_fp16_weight_only(
        clean_model
    )

    print("Loading validation data...")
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

    print("Starting FP16 inference benchmark...")
    outputs, timing = benchmark_inference(
        fp16_model,
        dataloader,
        warmup_runs=config.evaluation.warmup_runs,
        benchmark_runs=config.evaluation.benchmark_runs,
    )

    metrics = compute_classification_metrics(
        outputs["logits"],
        outputs["labels"],
    )

    fp32_logits = torch.load(
        fp32_logits_path,
        map_location="cpu",
        weights_only=True,
    )

    if fp32_logits.shape != outputs["logits"].shape:
        raise ValueError("FP16 and FP32 logits have different shapes")

    if not torch.equal(
        outputs["idx"],
        torch.arange(len(dataset)),
    ):
        raise ValueError("FP16 validation sample order is incorrect")

    fp16_logits = outputs["logits"]
    logits_difference = fp16_logits - fp32_logits

    fp32_predictions = fp32_logits.argmax(dim=1)
    fp16_predictions = fp16_logits.argmax(dim=1)

    fp32_logit_norm = torch.linalg.vector_norm(
        fp32_logits.to(torch.float64)
    ).item()
    logit_error_norm = torch.linalg.vector_norm(
        logits_difference.to(torch.float64)
    ).item()

    metrics.update({
        "num_samples": len(dataset),
        "warmup_runs": config.evaluation.warmup_runs,
        "benchmark_runs": config.evaluation.benchmark_runs,
        "inference_latency_mean_s": timing["mean_s"],
        "inference_latency_std_s": timing["std_s"],
        "inference_latency_median_s": timing["median_s"],
        "logits_mse": F.mse_loss(fp16_logits, fp32_logits).item(),
        "logits_relative_l2_error": (
            logit_error_norm / fp32_logit_norm
            if fp32_logit_norm > 0
            else 0.0
        ),
        "prediction_flip_rate": (
            fp16_predictions != fp32_predictions
        ).float().mean().item(),
        "weight_quantization": weight_stats,
    })

    results_dir.mkdir(parents=True, exist_ok=True)

    torch.save(fp16_logits, results_dir / "fp16_logits.pt")

    torch.save(
        {
            "idx": outputs["idx"],
            "labels": outputs["labels"],
            "predictions": fp16_predictions,
        },
        results_dir / "fp16_predictions.pt",
    )

    write_json(metrics, results_dir / "fp16_metrics.json")

    write_table_csv(
        layer_stats,
        results_dir / "fp16_weight_stats.csv",
    )

    print("\nFP16 weight-only evaluation completed.")
    print("Accuracy:", metrics["accuracy"])
    print("Positive F1:", metrics["f1_positive"])
    print("Validation loss:", metrics["loss"])
    print("Logits MSE:", metrics["logits_mse"])
    print("Logits relative L2 error:", metrics["logits_relative_l2_error"])
    print("Prediction flip rate:", metrics["prediction_flip_rate"])
    print("Weight quantization statistics:", weight_stats)
    print("Mean inference time (s):", timing["mean_s"])
    print("Saved results:", results_dir)


if __name__ == "__main__":
    main()
