from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from a2q.config import AppConfig, ConfigLoader


def test_load_default_config_yaml() -> None:
    """Verify that the project's default config.yaml loads and validates successfully."""
    cfg = ConfigLoader("config.yaml").load()
    assert isinstance(cfg, AppConfig)
    assert cfg.settings.seed == 42
    assert cfg.quantization.num_bits == 8
    assert not cfg.paths.checkpoint_dir.is_absolute()


def test_config_file_not_found(tmp_path: Path) -> None:
    """Raise FileNotFoundError when the config file path does not exist."""
    missing = tmp_path / "missing.yaml"
    with pytest.raises(FileNotFoundError):
        ConfigLoader(missing).load()


def test_reject_unknown_key(tmp_path: Path) -> None:
    """Reject unknown configuration keys via extra='forbid'."""
    with Path("config.yaml").open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    data["settings"]["unknown_param"] = 123
    bad_cfg = tmp_path / "bad_key.yaml"
    bad_cfg.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValidationError):
        ConfigLoader(bad_cfg).load()


@pytest.mark.parametrize("bad_path", ["/tmp/checkpoint", "~/data/checkpoint"])
def test_reject_non_relative_paths(tmp_path: Path, bad_path: str) -> None:
    """Reject absolute paths or paths starting with '~'."""
    with Path("config.yaml").open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    data["paths"]["checkpoint_dir"] = bad_path
    bad_cfg = tmp_path / "bad_path.yaml"
    bad_cfg.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValidationError):
        ConfigLoader(bad_cfg).load()


def test_reject_negative_seed(tmp_path: Path) -> None:
    """Reject negative seed values (seed < 0)."""
    with Path("config.yaml").open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    data["settings"]["seed"] = -1
    bad_cfg = tmp_path / "bad_seed.yaml"
    bad_cfg.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValidationError):
        ConfigLoader(bad_cfg).load()
