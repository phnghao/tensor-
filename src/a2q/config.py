from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

PositiveFloat = Annotated[float, Field(gt=0.0)]
PositiveInt = Annotated[int, Field(ge=1)]

class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectConfig(StrictBaseModel):
    name: str = Field(min_length=1)


class SettingsConfig(StrictBaseModel):
    seed: int = Field(ge=0)
    cpu_threads: int = Field(ge=1, le=32)
    offline_mode: bool = True


class PathsConfig(StrictBaseModel):
    checkpoint_dir: Path
    dataset_path: Path
    manifest_path: Path
    results_dir: Path

    @field_validator("*")
    @classmethod
    def must_be_relative_path(cls, v: Path) -> Path:
        if v.is_absolute() or bool(v.root) or str(v).startswith("~"):
            raise ValueError("Paths must be relative")
        return v


class InferenceConfig(StrictBaseModel):
    batch_size: int = Field(ge=1)
    max_length: int = Field(ge=8, le=512)  # Đã chỉnh từ 522 về 512 chuẩn Transformer


class OutliersConfig(StrictBaseModel):
    target_layers: list[str] = Field(min_length=1)
    kappa_values: list[PositiveFloat] = Field(min_length=1)
    patterns: list[
        Literal["single", "row_concentrated", "spread_rows", "same_column"]
    ] = Field(min_length=1)
    num_outliers: int = Field(ge=1)
    spread_row_counts: list[PositiveInt] = Field(min_length=1)


class QuantizationConfig(StrictBaseModel):
    methods: list[
        Literal["fp32", "fp16", "int8_pt", "int8_pc", "int8_pt_clip", "int8_pc_axis1"]
    ] = Field(min_length=1)
    num_bits: int = Field(default=8, ge=2, le=16)
    clip_percentile: float = Field(gt=0.0, le=1.0)


class EvaluationConfig(StrictBaseModel):
    warmup_runs: int = Field(ge=1)
    benchmark_runs: int = Field(ge=5)
    bootstrap_samples: int = Field(ge=100)
    confidence_level: float = Field(gt=0.5, lt=1.0)


class ArtifactsConfig(StrictBaseModel):
    model_id: str
    model_revision: str
    dataset_id: str
    dataset_config: str
    dataset_revision: str
    train_split: str
    validation_split: str


class TrainingConfig(StrictBaseModel):
    epochs: int = Field(ge=1)
    learning_rate: PositiveFloat
    weight_decay: float = Field(ge=0)


class AppConfig(StrictBaseModel):
    project: ProjectConfig
    settings: SettingsConfig
    paths: PathsConfig
    inference: InferenceConfig
    outliers: OutliersConfig
    quantization: QuantizationConfig
    evaluation: EvaluationConfig
    artifacts: ArtifactsConfig
    training: TrainingConfig


class ConfigLoader:
    def __init__(self, config_path: str | Path = "config.yaml") -> None:
        self.config_path = Path(config_path)

    def load(self) -> AppConfig:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file {self.config_path} not found")

        with self.config_path.open("r", encoding="utf-8") as f:
            raw_data = yaml.safe_load(f)

        if raw_data is None:
            raise ValueError(f"Config file is empty: {self.config_path}")

        if not isinstance(raw_data, dict):
            raise TypeError(f"Config file must contain a YAML mapping: {self.config_path}")

        return AppConfig.model_validate(raw_data)

