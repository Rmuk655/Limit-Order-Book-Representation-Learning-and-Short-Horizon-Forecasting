"""Report figures from recorded CNN results; plotting never trains or selects models."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

CLASSES = ("Up", "Stationary", "Down")
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")
MODELS = ("majority", "last_move", "cnn_raw", "cnn")
LABELS = ("Majority", "Last move", "CNN raw", "CNN adjusted")


def class_scores(cm):
    cm = np.asarray(cm, dtype=float)
    tp = cm.diagonal()
    precision = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) != 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) != 0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(3), where=precision+recall != 0)
    return precision, recall, f1


def _percent(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(0, 1.06)


def _bars(ax, values, labels, series, ylabel, percentage=True):
    x = np.arange(len(labels))
    width = .8 / len(series)
    for i, name in enumerate(series):
        bars = ax.bar(x + (i-(len(series)-1)/2)*width, values[i], width,
                      label=name, color=COLORS[i % len(COLORS)])
        ax.bar_label(bars, labels=[f"{100*v:.1f}" if percentage else f"{v:.2f}" for v in values[i]],
                     padding=3, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    if percentage:
        _percent(ax)
    ax.legend(fontsize=8)


def _confusion(ax, cm, normalize, title):
    counts = np.asarray(cm)
    values = counts.astype(float)
    if normalize:
        values = np.divide(values, values.sum(1, keepdims=True), out=np.zeros_like(values),
                           where=values.sum(1, keepdims=True) != 0)
    ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalize else max(counts.max(), 1))
    for i in range(3):
        for j in range(3):
            text = f"{values[i,j]:.1%}" if normalize else f"{counts[i,j]:,}"
            ax.text(j, i, text, ha="center", va="center",
                    color="white" if values[i,j] > .55*(1 if normalize else counts.max()) else "black")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted class", ylabel="True class", title=title)
    ax.grid(False)


def _probability_figure(y, logits, title):
    """Raw softmax diagnostics; samples are overlapping windows, not independent trials."""
    shifted = logits - logits.max(1, keepdims=True)
    p = np.exp(shifted)
    p /= p.sum(1, keepdims=True)
    pred, confidence = p.argmax(1), p.max(1)
    correct = pred == y
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    ax = axes[0, 0]
    edges = np.linspace(0, 1, 11)
    mean_conf, accuracy, sizes = [], [], []
    for i in range(10):
        mask = (confidence >= edges[i]) & (confidence < edges[i+1] if i < 9 else confidence <= 1)
        if mask.any():
            mean_conf.append(confidence[mask].mean())
            accuracy.append(correct[mask].mean())
            sizes.append(mask.sum())
    ece = np.sum(np.asarray(sizes)*np.abs(np.asarray(mean_conf)-accuracy))/len(y)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect reliability")
    ax.scatter(mean_conf, accuracy, s=25 + 200*np.asarray(sizes)/len(y), color=COLORS[0])
    ax.plot(mean_conf, accuracy, color=COLORS[0], label=f"Raw CNN; ECE={ece:.3f}")
    ax.set(xlabel="Mean predicted confidence", ylabel="Observed accuracy", title="Reliability (10 fixed bins)", xlim=(0, 1))
    _percent(ax)
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for mask, label, color in ((correct, "Correct", COLORS[2]), (~correct, "Incorrect", COLORS[3])):
        # Counts retain the relative frequency of correct vs incorrect predictions.
        ax.hist(confidence[mask], bins=edges, alpha=.65, color=color, label=f"{label} (n={mask.sum():,})")
    ax.set(xlabel="Raw CNN confidence", ylabel="Window count", title="Confidence and errors")
    ax.legend(fontsize=8)
    for k, name in enumerate(CLASSES):
        target = y == k
        if not target.any() or target.all():
            continue
        precision, recall, _ = precision_recall_curve(target, p[:, k])
        axes[1, 0].plot(recall, precision, color=COLORS[k],
                        label=f"{name}: AP={average_precision_score(target, p[:, k]):.3f}")
        axes[1, 0].axhline(target.mean(), color=COLORS[k], linestyle=":", alpha=.6)
        fpr, tpr, _ = roc_curve(target, p[:, k])
        axes[1, 1].plot(fpr, tpr, color=COLORS[k], label=f"{name}: AUC={roc_auc_score(target, p[:, k]):.3f}")
    axes[1, 0].set(xlabel="Recall", ylabel="Precision", title="One-vs-rest precision–recall; dotted = prevalence")
    axes[1, 1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1, 1].set(xlabel="False positive rate", ylabel="True positive rate", title="One-vs-rest ROC")
    for ax in axes[1]:
        ax.set_xlim(0, 1)
        _percent(ax)
        ax.legend(fontsize=8)
    fig.suptitle(title + " | raw-score diagnostics", fontsize=14)
    return fig


def plot_cnn_report(run, test_report=None, show=True):
    """Export PNG (300 dpi), vector PDF, and metric CSVs under run/output/figures.

    Pass the existing test_report to avoid reevaluating held-out data. Optional
    probability figures use prediction files recorded by evaluate_test.
    """
    import pandas as pd

    output = Path(run["output"]) / "figures"
    output.mkdir(parents=True, exist_ok=True)
    history = pd.DataFrame(run["history"])
    history.to_csv(output / "training_history.csv", index=False)
    cfg = run["cfg"]
    inputs = len(run["transform"].mean)
    context = f"FI-2010 | h={cfg.horizon} events | history={cfg.history} | inputs={inputs} | seed={cfg.seed}"
    files = []

    def save(fig, name):
        for ext in ("png", "pdf"):
            path = output / f"{name}.{ext}"
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
            files.append(path)
        if show:
            plt.show()
        plt.close(fig)

    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18, "pdf.fonttype": 42,
                         "axes.prop_cycle": plt.cycler(color=COLORS)}):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), layout="constrained")
        plots = [(("train_loss", "val_loss"), ("Train (online)", "Validation"), "Weighted cross-entropy"),
                 (("train_accuracy", "val_raw_accuracy", "val_accuracy"),
                  ("Train raw (online)", "Validation raw", "Validation adjusted"), "Accuracy"),
                 (("val_raw_macro_f1", "val_macro_f1"), ("Validation raw", "Validation adjusted"), "Macro-F1")]
        for ax, (columns, labels, title) in zip(axes, plots):
            for col, label in zip(columns, labels):
                ax.plot(history.epoch, history[col], marker="o", markersize=4, label=label)
            ax.axvline(run["best_epoch"], color="gray", linestyle="--", label="Selected epoch")
            ax.set(xlabel="Epoch", title=title)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend(fontsize=8)
        for name, scores in run.get("validation_baselines", {}).items():
            axes[1].axhline(scores["accuracy"], linestyle=":", alpha=.7, label=name.replace("_", " "))
        axes[1].legend(fontsize=7)
        _percent(axes[1]); _percent(axes[2])
        accuracy_values = history[["train_accuracy", "val_raw_accuracy", "val_accuracy"]].to_numpy().ravel().tolist()
        accuracy_values += [s["accuracy"] for s in run.get("validation_baselines", {}).values()]
        axes[1].set_ylim(max(0, min(accuracy_values)-.03), min(1, max(accuracy_values)+.03))
        f1_values = history[["val_raw_macro_f1", "val_macro_f1"]].to_numpy()
        axes[2].set_ylim(max(0, f1_values.min()-.01), min(1, f1_values.max()+.01))
        fig.suptitle(context + "\nTraining and model selection", fontsize=14)
        save(fig, "01_learning_curves")

        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        if "val_recall_per_class" in history:
            values = np.asarray(history.val_recall_per_class.tolist())
            for k, name in enumerate(CLASSES):
                axes[0, 0].plot(history.epoch, values[:, k], marker="o", label=name)
            axes[0, 0].legend()
        axes[0, 0].set(title="Validation recall by class (adjusted)", ylabel="Recall")
        _percent(axes[0, 0])
        if "val_prediction_counts" in history:
            counts = np.asarray(history.val_prediction_counts.tolist(), dtype=float)
            fractions = counts / counts.sum(1, keepdims=True)
            axes[0, 1].stackplot(history.epoch, fractions.T, labels=CLASSES, colors=COLORS[:3], alpha=.85)
            axes[0, 1].legend(loc="lower right", fontsize=8)
        axes[0, 1].set(title="Validation prediction mix (adjusted)", ylabel="Fraction of windows")
        _percent(axes[0, 1])
        axes[1, 0].step(history.epoch, history.lr, where="post", label="LR used by next epoch")
        axes[1, 0].set(title="Learning-rate schedule", ylabel="Learning rate", yscale="log")
        axes[1, 0].legend(fontsize=8)
        if "epoch_seconds" in history:
            axes[1, 1].bar(history.epoch, history.epoch_seconds, color=COLORS[0])
            axes[1, 1].set(title="Time per epoch (training + validation)", ylabel="Seconds")
        else:
            axes[1, 1].plot(history.epoch, history.stationary_bias, marker="o")
            axes[1, 1].set(title="Validation-selected stationary offset", ylabel="Logit offset")
        for ax in axes.flat:
            ax.set_xlabel("Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        fig.suptitle(context + "\nClass behavior and optimization", fontsize=14)
        save(fig, "02_training_diagnostics")

        if test_report:
            days = list(test_report)
            fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
            for ax, metric in zip(axes.flat, ("accuracy", "macro_f1", "macro_recall", "mcc")):
                values = [[test_report[d][m][metric] for d in days] for m in MODELS]
                _bars(ax, values, days, LABELS, metric.replace("_", " ").title(), metric != "mcc")
                if metric == "mcc":
                    ax.set_ylim(-1, 1.15)
                ax.set_title(metric.replace("_", " ").title())
                ax.get_legend().remove()
            fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
            fig.suptitle(context + "\nHeld-out performance; bars are single-run scores", fontsize=14)
            save(fig, "03_baseline_comparison")
            rows = []
            for day, result in test_report.items():
                for model in MODELS:
                    scores = result[model]
                    rows.append(dict(day=day, model=model, windows=result["windows"],
                                     **{k: scores[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "mcc")}))
                fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
                for row, model in enumerate(("cnn_raw", "cnn")):
                    for col, normalized in enumerate((False, True)):
                        _confusion(axes[row, col], result[model]["confusion"], normalized,
                                   ("Raw CNN" if row == 0 else "Adjusted CNN") + (" — row %" if normalized else " — counts"))
                fig.suptitle(context + f"\n{day}: confusion matrices (n={result['windows']:,})", fontsize=13)
                save(fig, f"04_confusion_{day}")

                fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
                for k, (ax, metric) in enumerate(zip(axes, ("Precision", "Recall", "F1"))):
                    values = [class_scores(result[m]["confusion"])[k] for m in MODELS]
                    _bars(ax, values, CLASSES, LABELS, metric)
                    ax.set_title(metric + " by class")
                    ax.get_legend().remove()
                fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
                fig.suptitle(context + f"\n{day}: directional performance", fontsize=13)
                save(fig, f"05_per_class_{day}")

                fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
                cm = np.asarray(result["cnn"]["confusion"])
                true_fraction = cm.sum(1) / cm.sum()
                fractions = [true_fraction] + [np.asarray(result[m]["confusion"]).sum(0)/cm.sum()
                                               for m in ("cnn_raw", "cnn")]
                _bars(axes[0], fractions, CLASSES, ("Actual", "CNN raw", "CNN adjusted"), "Fraction of windows")
                axes[0].set_title("Actual and predicted class balance")
                gain = [100*(result["cnn"]["accuracy"]-result[m]["accuracy"]) for m in ("majority", "last_move", "cnn_raw")]
                bars = axes[1].bar(("vs majority", "vs last move", "vs raw CNN"), gain, color=COLORS[:3])
                axes[1].bar_label(bars, fmt="%+.2f", padding=4)
                axes[1].axhline(0, color="gray", linewidth=1)
                axes[1].margins(y=.3)
                axes[1].set(title="Adjusted CNN accuracy difference", ylabel="Percentage points")
                fig.suptitle(context + f"\n{day}: prediction balance and accuracy gains", fontsize=13)
                save(fig, f"06_balance_and_gains_{day}")
                prediction_path = Path(run["output"]) / f"predictions_{day}.npz"
                if prediction_path.exists():
                    with np.load(prediction_path) as z:
                        fig = _probability_figure(z["targets"], z["logits"], context + f"\n{day}")
                    save(fig, f"07_probability_diagnostics_{day}")
            pd.DataFrame(rows).to_csv(output / "test_scores.csv", index=False)
    (output / "README.txt").write_text(
        context + "\nPNG: 300 dpi; PDF: vector export.\n"
        "Raw and adjusted predictions share model weights; stationary offset is fitted on validation.\n"
        "Training curves are online minibatch scores; validation scores use end-of-epoch weights.\n"
        "Single-run plots have no uncertainty bars. Overlapping windows are not independent samples.\n"
        "Probability diagnostics require saved predictions and describe raw softmax scores.\n"
        "Released-label alignment limitations remain; see results/data_audit.md.\n", encoding="utf-8")
    return files
