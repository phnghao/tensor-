
"""Run the clean-model experiments for the A2Q project."""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from a2q.config import AppConfig, ConfigLoader
from a2q.data_io import (
    SST2TensorDataset,
    create_validation_dataloader,
    load_tokenized_dataset,
    load_tokenizer,
)
from a2q.evaluate import (
    benchmark_inference,
    compute_classification_metrics,
    run_inference,
)
from a2q.fp16 import apply_fp16_weight_only
from a2q.model_io import load_model
from a2q.results_io import write_json, write_table_csv
from a2q.seeding import set_deterministic_env
from a2q.tensor_stats import (
    collect_linear_weight_stats,
    save_tensor_stats,
)


def _check_artifacts(config: AppConfig) -> None:
    """Check that local model and validation data are prepared."""
    if not config.paths.checkpoint_dir.is_dir():
        raise FileNotFoundError(
            "Model checkpoint is missing. "
            "Run scripts/prepare_artifacts.py first."
        )

    if not config.paths.dataset_path.is_file():
        raise FileNotFoundError(
            "SST-2 validation data is missing. "
            "Run scripts/prepare_artifacts.py first."
        )


def _load_validation_data(
    config: AppConfig,
) -> tuple[SST2TensorDataset, DataLoader]:
    """Load the frozen validation dataset and create its DataLoader."""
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

    return dataset, dataloader


def run_tensor_statistics(config: AppConfig) -> None:
    """Collect statistics of the clean model's Linear weights."""
    print("\n=== Clean tensor statistics ===")

    model = load_model(config.paths.checkpoint_dir)
    rows = collect_linear_weight_stats(model)

    output_path = config.paths.results_dir / "tensor_stats_clean.csv"
    save_tensor_stats(rows, output_path)

    print("Number of Linear layers:", len(rows))
    print("Saved:", output_path)


def run_fp32_baseline(config: AppConfig) -> None:
    """Run and save the clean FP32 baseline."""
    print("\n=== FP32 baseline ===")

    model = load_model(config.paths.checkpoint_dir)
    dataset, dataloader = _load_validation_data(config)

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

    num_samples = len(dataset)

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

    torch.save(
        {
            "idx": outputs["idx"],
            "labels": outputs["labels"],
            "predictions": outputs["logits"].argmax(dim=1),
        },
        results_dir / "fp32_predictions.pt",
    )

    write_json(metrics, results_dir / "fp32_metrics.json")

    print("Validation samples:", num_samples)
    print("Accuracy:", metrics["accuracy"])
    print("Positive F1:", metrics["f1_positive"])
    print("Validation loss:", metrics["loss"])
    print("Mean inference time (s):", timing["mean_s"])


def run_fp32_stability(config: AppConfig) -> None:
    """Check that repeated FP32 inference produces identical results."""
    print("\n=== FP32 stability check ===")

    model = load_model(config.paths.checkpoint_dir)
    dataset, dataloader = _load_validation_data(config)

    outputs = [
        run_inference(model, dataloader)
        for _ in range(3)
    ]

    reference = outputs[0]

    logits_identical = all(
        torch.equal(reference["logits"], item["logits"])
        for item in outputs[1:]
    )

    predictions = [
        item["logits"].argmax(dim=1)
        for item in outputs
    ]

    predictions_identical = all(
        torch.equal(predictions[0], item)
        for item in predictions[1:]
    )

    indices_identical = all(
        torch.equal(reference["idx"], item["idx"])
        for item in outputs[1:]
    )

    max_abs_difference = max(
        (
            reference["logits"] - item["logits"]
        ).abs().max().item()
        for item in outputs[1:]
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
    print("Maximum absolute difference:", max_abs_difference)
    print("Stable:", result["stable"])

    if not result["stable"]:
        raise RuntimeError("FP32 stability check failed")


def run_fp16_experiment(config: AppConfig) -> None:
    """Run FP16 weight-only fake quantization and evaluate its errors."""
    print("\n=== FP16 weight-only experiment ===")

    results_dir = config.paths.results_dir
    fp32_logits_path = results_dir / "fp32_logits.pt"

    if not fp32_logits_path.is_file():
        raise FileNotFoundError(
            "FP32 baseline is missing. Run the full pipeline first."
        )

    clean_model = load_model(config.paths.checkpoint_dir)

    fp16_model, layer_stats, weight_stats = apply_fp16_weight_only(
        clean_model
    )

    dataset, dataloader = _load_validation_data(config)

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

    fp16_logits = outputs["logits"]

    if fp32_logits.shape != fp16_logits.shape:
        raise ValueError("FP16 and FP32 logits have different shapes")

    expected_indices = torch.arange(len(dataset))
    if not torch.equal(outputs["idx"], expected_indices):
        raise ValueError("FP16 validation sample order is incorrect")

    logits_difference = fp16_logits - fp32_logits
    fp32_logit_norm = torch.linalg.vector_norm(
        fp32_logits.to(torch.float64)
    ).item()
    logit_error_norm = torch.linalg.vector_norm(
        logits_difference.to(torch.float64)
    ).item()

    fp32_predictions = fp32_logits.argmax(dim=1)
    fp16_predictions = fp16_logits.argmax(dim=1)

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

    print("Accuracy:", metrics["accuracy"])
    print("Positive F1:", metrics["f1_positive"])
    print("Validation loss:", metrics["loss"])
    print("Logits MSE:", metrics["logits_mse"])
    print("Logits relative L2 error:", metrics["logits_relative_l2_error"])
    print("Prediction flip rate:", metrics["prediction_flip_rate"])
    print("Weight statistics:", weight_stats)
    print("Mean inference time (s):", timing["mean_s"])


def run_all() -> None:
    """Execute all clean-model experiments using frozen local artifacts."""
    config = ConfigLoader().load()

    set_deterministic_env(
        seed=config.settings.seed,
        num_threads=config.settings.cpu_threads,
        offline_mode=config.settings.offline_mode,
    )

    _check_artifacts(config)
    config.paths.results_dir.mkdir(parents=True, exist_ok=True)

    run_tensor_statistics(config)
    run_fp32_baseline(config)
    run_fp32_stability(config)
    run_fp16_experiment(config)

    print("\nAll clean-model experiments completed.")
