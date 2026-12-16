import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from a2q.results_io import (
    KET_QUA_COLUMNS,
    KetQuaRow,
    build_run_meta,
    write_json,
    write_results_csv,
)
from a2q.seeding import set_deterministic_env


def test_deterministic_seeding() -> None:
    """Ensure the same seed generates identical random sequences across all libraries."""
    set_deterministic_env(seed=123, num_threads=2, offline_mode=True)
    r1 = random.random()
    n1 = np.random.rand(4)
    t1 = torch.randn(4)

    set_deterministic_env(seed=123, num_threads=2, offline_mode=True)
    r2 = random.random()
    n2 = np.random.rand(4)
    t2 = torch.randn(4)

    assert r1 == r2
    assert np.array_equal(n1, n2)
    assert torch.equal(t1, t2)
    assert torch.get_num_threads() == 2
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"


def test_write_results_csv_columns(tmp_path: Path) -> None:
    """Verify that ket_qua.csv contains the exact 7 required columns."""
    rows = [
        KetQuaRow(
            phuong_an="FP32",
            bai_toan="sst2_validation",
            kich_co=872,
            sai_so=0.0,
            thoi_gian_s=1.23,
            bo_nho_byte=17543210,
            ghi_chu="owner=M1; seed=42",
        ),
        KetQuaRow(
            phuong_an="INT8-PT",
            bai_toan="sst2_validation",
            kich_co=872,
            sai_so=0.0045,
            thoi_gian_s=1.25,
            bo_nho_byte="",
            ghi_chu="owner=M2; kappa=10",
        ),
    ]

    csv_path = write_results_csv(rows, tmp_path / "ket_qua.csv")
    assert csv_path.exists()

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = tuple(next(reader))
        data_rows = list(reader)

    assert header == KET_QUA_COLUMNS
    assert len(header) == 7
    assert len(data_rows) == 2
    assert data_rows[0][0] == "FP32"
    assert data_rows[1][5] == ""


def test_build_and_write_run_meta(tmp_path: Path) -> None:
    """Verify valid creation and serialization of run_meta.json."""
    meta = build_run_meta(seed=42, cpu_threads=4, phase_durations_s={"fp32": 1.5})
    json_path = write_json(meta, tmp_path / "run_meta.json")

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["seed"] == 42
    assert loaded["cpu_threads"] == 4
    assert "torch" in loaded["environment"]
    assert loaded["phase_durations_s"]["fp32"] == 1.5
