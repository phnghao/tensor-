# This is a sample file - need to config before run experiment

from pathlib import Path
import yaml
from pydantic import BaseModel, ConfigDict, Field

class SeedConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    global_seed: int = Field(alias="global")
    inject: int
    bootstrap: int
    synthetic: int

    # Continue declare 

class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    seed: SeedConfig
    # Continue declare paths, cpu, model, outliers, quantization...

def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f)
    return ExperimentConfig.model_validate(raw_data)