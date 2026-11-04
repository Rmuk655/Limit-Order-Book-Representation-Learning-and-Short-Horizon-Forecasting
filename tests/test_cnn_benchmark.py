"""Verify the common protocol with small, explicit per-stock fixtures."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from lobrl.cnn_benchmark import (
    BenchmarkConfig, RESULT_COLUMNS, StockWindows, evaluation_metrics,
    load_stock_day, make_loss, prepare_stock, run_experiments, save_results,
)


def write_inputs(cfg, n=9):
    for stock in cfg.stocks:
        for split, days in (("Training", (cfg.train_day,)), ("Testing", cfg.test_days)):
            for day in days:
                folder = Path(cfg.data_dir) / split / f"Day {day}"
                folder.mkdir(parents=True, exist_ok=True)
                raw = np.zeros((149, n))
                raw[:144] = np.arange(144)[:, None] + np.arange(n) / 10 + day
                for h in range(5):
                    raw[144 + h] = (np.arange(n) + h) % 3 + 1
                np.savetxt(folder / f"stock{stock}.txt", raw)


def test_selected_features_horizon_transpose_and_window_alignment(tmp_path):
    cfg = BenchmarkConfig(data_dir=tmp_path, stocks=(1,), feature_rows=(50, 0, 143), horizon=30, lookback=4)
    write_inputs(cfg)
    x, y = load_stock_day(cfg, "Training", 6, 1)
    np.testing.assert_allclose(x[0], [56, 6, 149])
    np.testing.assert_array_equal(y, (np.arange(9) + 2) % 3)
    path = tmp_path / "Training/Day 6/stock1.txt"
    np.savetxt(path, np.loadtxt(path).T)
    np.testing.assert_array_equal(load_stock_day(cfg, "Training", 6, 1)[0], x)
    train, tests = prepare_stock(cfg, 1)
    assert [len(ds) for ds in [train, *tests]] == [6, 6, 6]
    for i in range(len(train)):
        np.testing.assert_array_equal(train[i][0], x[i:i + 4])
        assert train[i][1] == y[i + 3]


def test_metric_definitions_and_missing_classes():
    # Actual Up: Up, Stationary, Down; actual Down: Stationary, Down.
    y = np.array([0, 0, 0, 1, 2, 2])
    p = np.eye(3)[[0, 1, 2, 1, 1, 2]] * 0.8 + 0.2 / 3
    metrics, cm = evaluation_metrics(y, p)
    assert metrics["Accuracy (%)"] == 50
    assert metrics["Up predicted Up (%)"] == pytest.approx(100 / 3)
    assert metrics["Down predicted Down (%)"] == 50
    assert metrics["Up or Stationary / actual Up (%)"] == pytest.approx(200 / 3)
    assert metrics["Down or Stationary / actual Down (%)"] == 100
    np.testing.assert_array_equal(cm, [[1, 1, 1], [0, 1, 0], [0, 1, 1]])
    missing, cm = evaluation_metrics(np.array([1, 1]), np.array([[0.1, 0.8, 0.1]] * 2))
    assert cm.shape == (3, 3)
    assert np.isnan(missing["ROC-AUC (macro OvR)"])
    assert np.isnan(missing["Directional ROC-AUC"])
    assert np.isnan(missing["Up predicted Up (%)"])
    perfect, _ = evaluation_metrics(np.array([0, 1, 2]), np.eye(3))
    assert perfect["ROC-AUC (macro OvR)"] == perfect["Directional ROC-AUC"] == 1


def test_weights_use_training_targets_and_handle_absent_class():
    cfg = BenchmarkConfig(weight_alpha=0.5)
    labels = np.array([0, 0, 0, 1])
    loss = make_loss("Weighted CE", labels, cfg)
    np.testing.assert_allclose(loss.weight.numpy(), [(4 / 9)**0.5, (4 / 3)**0.5, 0])
    assert torch.isfinite(loss(torch.zeros(4, 3), torch.from_numpy(labels)))
    assert make_loss("Standard CE", labels, cfg).weight is None


def test_independent_models_and_common_test_samples(tmp_path, monkeypatch):
    import lobrl.cnn_benchmark as benchmark
    cfg = BenchmarkConfig(data_dir=tmp_path, output_dir=tmp_path / "out", stocks=(1, 2),
                          feature_rows=(0, 40), lookback=3, epochs=1, channels=4, batch_size=16, device="cpu")
    write_inputs(cfg)
    original = benchmark.train_model
    models, test_ids = [], []
    def train(config, dataset, loss_name):
        model = original(config, dataset, loss_name)
        models.append(model)
        return model
    evaluate = benchmark.evaluate_model
    def assess(model, tests, config):
        test_ids.append(tuple(id(ds) for ds in tests))
        return evaluate(model, tests, config)
    monkeypatch.setattr(benchmark, "train_model", train)
    monkeypatch.setattr(benchmark, "evaluate_model", assess)
    results, confusions = run_experiments(cfg)
    assert len({id(m) for m in models}) == 4
    assert test_ids[0] == test_ids[1] and test_ids[2] == test_ids[3]
    assert list(results.columns) == RESULT_COLUMNS
    assert results["Loss"].tolist() == ["Standard CE", "Weighted CE"] * 2
    assert all(cm.sum() == 14 for cm in confusions.values())
    output = save_results(results, confusions, cfg)
    assert len(list(output.glob("*.csv"))) == 5
    assert pd.read_csv(output / "evaluation_metrics_all_stocks.csv").shape == (4, 13)


def test_notebook_executes_all_sections_with_tiny_fixture(tmp_path):
    cfg = BenchmarkConfig(data_dir=tmp_path / "data", output_dir=tmp_path / "out", stocks=(1,),
                          feature_rows=(0, 40), lookback=3, epochs=1, channels=4, batch_size=16, device="cpu")
    write_inputs(cfg)
    notebook = json.loads(Path("notebooks/train_cnn.ipynb").read_text(encoding="utf-8"))
    headings = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown"]
    assert sum(h.startswith("## ") for h in headings) == 9
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith("# RQ1 configuration"):
            break  # RQ1 has its own fixture and execution test below.
        if "CFG = BenchmarkConfig(" in source:
            namespace["CFG"] = cfg
            continue
        exec(compile(source, "train_cnn.ipynb", "exec"), namespace)
    assert namespace["results"].shape == (2, 13)
    assert (cfg.output_dir / "evaluation_metrics_all_stocks.csv").is_file()


def test_common_lookback_aligns_train_test_targets_and_feature_selection(tmp_path):
    cfg = BenchmarkConfig(data_dir=tmp_path, stocks=(1,), feature_rows=tuple(range(8)),
                          lookback=4, common_lookback=4)
    write_inputs(cfg)
    reference, reference_tests = prepare_stock(cfg, 1)
    for history in (1, 2, 4):
        train, tests = prepare_stock(replace(cfg, lookback=history), 1)
        for short, full in zip([train, *tests], [reference, *reference_tests]):
            assert len(short) == len(full) == 6
            np.testing.assert_array_equal(short.targets, full.targets)
            for index in range(len(short)):
                np.testing.assert_array_equal(short[index][0], full[index][0][-history:])
                assert short[index][1] == full[index][1]
    with pytest.raises(ValueError, match="common_lookback"):
        replace(cfg, lookback=5)
    with pytest.raises(ValueError, match="required history"):
        StockWindows(np.zeros((3, 8), dtype=np.float32), np.zeros(3, dtype=np.int64), 1, 4)


def test_notebook_rq1_cells_train_small_sweeps_and_preserve_baseline(tmp_path):
    cfg = BenchmarkConfig(data_dir=tmp_path / "data", output_dir=tmp_path / "original", stocks=(1,),
                          epochs=1, channels=4, batch_size=16, device="cpu")
    write_inputs(cfg)
    cfg.output_dir.mkdir()
    baseline = cfg.output_dir / "evaluation_metrics_all_stocks.csv"
    baseline.write_text("original results", encoding="utf-8")
    notebook = json.loads(Path("notebooks/train_cnn.ipynb").read_text(encoding="utf-8"))
    namespace = {"CFG": cfg, "ROOT": tmp_path, "display": lambda *args: None}
    started = False
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith("# RQ1 configuration"):
            started = True
            source = (source.replace("RUN_RQ1 = False", "RUN_RQ1 = True")
                      .replace("RQ1_LEVELS = (1, 2, 5, 10)", "RQ1_LEVELS = (1, 2)")
                      .replace("RQ1_HISTORIES = (1, 10, 20, 50, 100)", "RQ1_HISTORIES = (1, 4)")
                      .replace("RQ1_FIXED_LEVELS = 10", "RQ1_FIXED_LEVELS = 2")
                      .replace("RQ1_FIXED_HISTORY = 100", "RQ1_FIXED_HISTORY = 4"))
        if started:
            exec(compile(source, "train_cnn.ipynb:RQ1", "exec"), namespace)
    results = namespace["rq1_results"]
    assert results.shape[0] == 6  # three unique conditions, two independent losses
    assert set(zip(results.Levels, results.Lookback)) == {(1, 4), (2, 1), (2, 4)}
    assert results.groupby(["Levels", "Lookback"]).size().eq(2).all()
    output = tmp_path / "cnn_rq1_results"
    assert len(list(output.glob("L*/config.json"))) == 3
    for path in output.glob("L*/stock*_confusion.csv"):
        assert pd.read_csv(path, index_col=0).to_numpy().sum() == 12
    assert (output / "summary_equal_stock_weight.csv").is_file()
    assert baseline.read_text(encoding="utf-8") == "original results"
