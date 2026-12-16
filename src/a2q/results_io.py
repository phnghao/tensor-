import csv
import json
import platform
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pydantic
import torch
import transformers

KET_QUA_COLUMNS: tuple[str, ...] = (
    "phuong_an",
    "bai_toan",
    "kich_co",
    "sai_so",
    "thoi_gian_s",
    "bo_nho_byte",
    "ghi_chu",
)

@dataclass(frozen=True)
class KetQuaRow:
    """A measured row normalize for results/ket_qua.csv."""

    phuong_an: str
    bai_toan: str
    kich_co: str | int | float
    sai_so: float | str
    thoi_gian_s: float | str
    bo_nho_byte: int | str
    ghi_chu: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def write_results_csv(rows: list[KetQuaRow], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(KET_QUA_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())

    return path

def write_table_csv(
    rows: list[dict[str, Any]],
    output_path: str | Path,
    fieldnames: list[str] | None = None,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows and not fieldnames:
        raise ValueError("Need to provide data or column name to writing CSV")

    cols = fieldnames if fieldnames is not None else list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    return path

def write_json(data: Any, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return path

def build_run_meta(
    seed: int,
    cpu_threads: int,
    phase_durations_s: dict[str, float] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tạo nội dung chuẩn cho results/run_meta.json."""
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "cpu_threads": cpu_threads,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "transformers": transformers.__version__,
            "pydantic": pydantic.__version__,
        },
        "phase_durations_s": phase_durations_s or {},
    }
    if extra:
        meta["extra"] = extra
    return meta
