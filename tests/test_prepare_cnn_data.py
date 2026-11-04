"""Daily source mapping and per-stock preparation regressions."""
from pathlib import Path
import runpy

import numpy as np


def test_preparation_uses_daily_files_and_preserves_existing_outputs(tmp_path, monkeypatch):
    script = runpy.run_path(str(Path("scripts/prepare_cnn_data.py")))
    daily_path, prepare = script["daily_path"], script["prepare_files"]
    assert daily_path(tmp_path, "ZScore", 6).name == "Test_Dst_NoAuction_ZScore_CF_5.txt"
    assert daily_path(tmp_path, "ZScore", 1).name == "Train_Dst_NoAuction_ZScore_CF_1.txt"
    reference = np.zeros((149, 5000))
    reference[[0, 2]] = np.repeat([0.1, 0.2, 0.4, 0.8, 1.6], 1000)
    reference[144:] = np.arange(5000) % 3 + 1
    normalized = reference.copy()
    normalized[:144] = -2
    for day in (6, 7):
        for variant in ("ZScore", "DecPre"):
            path = daily_path(tmp_path / "source", variant, day)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    loadtxt = np.loadtxt
    calls = []
    def read(path, **kwargs):
        calls.append(Path(path).name)
        return reference if "DecPre" in str(path) else normalized
    monkeypatch.setattr(np, "loadtxt", read)
    output = tmp_path / "stocks"
    records = prepare(tmp_path / "source", output, train_day=6, test_days=(7,), stocks=(2,))
    assert len(records) == 2
    assert all(record["start"] == 1000 and record["end"] == 2000 for record in records)
    assert all(name.startswith("Test_") for name in calls)
    target = output / "Training/Day 6/stock2.txt"
    np.testing.assert_array_equal(loadtxt(target), normalized[:, 1000:2000])
    target.write_text("existing user data", encoding="utf-8")
    assert prepare(tmp_path / "source", output, train_day=6, test_days=(7,), stocks=(2,)) == []
    assert target.read_text(encoding="utf-8") == "existing user data"
