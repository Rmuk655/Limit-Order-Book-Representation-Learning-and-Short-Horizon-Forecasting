"""Figure exports must work from saved aggregates and optional raw scores."""
from dataclasses import replace
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lobrl.cnn import CNNConfig
from lobrl.cnn_plots import class_scores, plot_cnn_report
from lobrl.metrics import classification_scores


def test_class_scores_handle_missing_predictions():
    precision, recall, f1 = class_scores([[0, 2, 0], [0, 3, 0], [0, 1, 0]])
    np.testing.assert_allclose(precision, [0, .5, 0])
    np.testing.assert_allclose(recall, [0, 1, 0])
    np.testing.assert_allclose(f1, [0, 2/3, 0])


def test_report_exports_saved_metrics_and_optional_probability_figures(tmp_path):
    targets = np.tile(np.arange(3), 4)
    predictions = targets.copy()
    predictions[0] = 1
    scores = classification_scores(targets, predictions)
    majority = classification_scores(targets, np.ones(12, dtype=int))
    history = [dict(epoch=1, train_loss=.8, val_loss=.7, train_accuracy=.6,
                    val_raw_accuracy=.7, val_accuracy=.8, val_raw_macro_f1=.65,
                    val_macro_f1=.75, lr=.001, stationary_bias=1., epoch_seconds=3.,
                    val_recall_per_class=[.6, .9, .7], val_prediction_counts=[3, 6, 3])]
    run = dict(output=tmp_path, cfg=replace(CNNConfig(), history=20), best_epoch=1,
               transform=SimpleNamespace(mean=np.zeros(144)), history=history,
               validation_baselines={"majority": majority})
    report = {"day9": dict(windows=12, majority=majority, last_move=scores,
                            cnn_raw=scores, cnn=scores)}
    logits = np.zeros((12, 3))
    logits[np.arange(12), predictions] = 2
    np.savez(tmp_path / 'predictions_day9.npz', logits=logits, targets=targets)
    figures_before = plt.get_fignums()
    files = plot_cnn_report(run, report, show=False)
    assert len(files) == 14 and all(f.exists() and f.stat().st_size > 100 for f in files)
    assert plt.get_fignums() == figures_before
    table = pd.read_csv(tmp_path / 'figures/test_scores.csv')
    assert table.loc[table.model == 'cnn', 'accuracy'].item() == scores['accuracy']
    np.testing.assert_array_equal(logits.argmax(1), predictions)
