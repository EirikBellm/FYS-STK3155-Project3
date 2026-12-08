"""Regenerate the report's figures and tables from the archived experiments."""

# LLM-assisted: Codex adapted the study's original figure generator and table code.
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import DATA, MODELS, confusion, load_predictions, per_letter_curves, read_json, verify_results

ROOT = Path(__file__).resolve().parents[2]
MAIN_MODELS = ("cnn", "boosting", "ffnn")
COLORS = dict(zip(MODELS, ("#2878b5", "#d95f02", "#2a9d8f", "#6a4c93")))
BOOSTING_SETTINGS = (
    "31 leaves (reference)", "15 leaves", "Maximum depth 8", "120 stages",
    "50% of features", "Learning rate 0.05",
)


def save(figure, output, name):
    """Save and release a figure. LLM-assisted: Codex consolidated the save calls."""
    figure.savefig(output / f"{name}.pdf")
    plt.close(figure)


def plot_data(output, classes):
    """Draw the development counts and examples. LLM-assisted: Codex adapted the original plots."""
    with np.load(DATA / "development-examples.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["classes"], classes)
        counts, pixels = data["counts"], data["pixels"]
    assert counts.sum() == 159053
    fig, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
    ax.bar(classes, counts, color="#52796f")
    ax.tick_params(axis="x", rotation=60, labelsize=9)
    ax.set(ylabel="Development images", title="Class balance in the development split")
    save(fig, output, "class_balance")

    fig, axes = plt.subplots(4, 6, figsize=(10, 6))
    for ax, letter, example in zip(axes.flat, classes, pixels, strict=True):
        ax.imshow(example, cmap="gray")
        ax.set_title(letter, fontsize=9)
        ax.axis("off")
    fig.suptitle("One development image per letter (first path in sorted manifest order)")
    fig.tight_layout()
    save(fig, output, "development_examples")


def search_inputs():
    """Read and check fold-level tuning results. LLM-assisted: Codex consolidated result validation."""
    search = read_json("search-results.json")
    ffnn = search["original"]["ffnn"]
    for trial in ffnn:
        scores = [fold["macro_f1"] for fold in trial["folds"]]
        assert len(scores) == 5
        np.testing.assert_allclose(np.mean(scores), trial["mean_macro_f1"], atol=1e-12, rtol=0)
    grid = search["follow_up_grid"]
    expanded = {}
    for name in ("cnn", "boosting"):
        trials = search["follow_up"][name]["trials"]
        assert [trial["config"] for trial in trials] == grid[name]
        for trial in trials:
            scores = trial["fold_macro_f1"]
            assert len(scores) == 5
            np.testing.assert_allclose(
                [np.mean(scores), np.std(scores, ddof=1)], [trial["mean"], trial["sd"]],
                atol=1e-12, rtol=0,
            )
        expanded[name] = trials
    frozen = read_json("frozen-selection.json")["models"]
    assert max(ffnn, key=lambda trial: trial["mean_macro_f1"])["config"] == frozen["ffnn"]["config"]
    assert expanded["cnn"][1]["config"] == {**frozen["cnn"]["config"], "weight_decay": 0}
    assert expanded["boosting"][0]["config"] == {
        **frozen["boosting"]["config"], "max_iter": frozen["boosting"]["epochs"],
        "max_depth": None, "max_features": 1.0, "learning_rate": .1,
    }
    return ffnn, expanded


def plot_searches(output, ffnn, expanded):
    """Draw validation macro-F1 and fold SD. LLM-assisted: Codex adapted the original search plots."""
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    ax.errorbar(
        [trial["config"]["id"].removeprefix("trial_") for trial in ffnn],
        [trial["mean_macro_f1"] for trial in ffnn],
        yerr=[np.std([fold["macro_f1"] for fold in trial["folds"]], ddof=1) for trial in ffnn],
        color=COLORS["ffnn"], fmt="o", capsize=3,
    )
    ax.set(xlabel="Saved trial ID (Appendix B)", ylabel="Validation macro-F1", title="FFNN")
    save(fig, output, "search_ffnn")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3), layout="constrained")
    cnn_labels = [f"{t['config']['lr']:g} / {t['config']['weight_decay']:g}" for t in expanded["cnn"]]
    for axis, model, labels, reference in zip(
        axes, ("cnn", "boosting"), (cnn_labels, BOOSTING_SETTINGS), (1, 0), strict=True,
    ):
        for index, trial in enumerate(expanded[model]):
            color = COLORS[model]
            axis.errorbar(
                trial["mean"], index, xerr=trial["sd"], capsize=3, color=color,
                fmt="s" if index == reference else "o",
                markerfacecolor="white" if index == reference else color,
            )
        axis.set(title=MODELS[model], xlabel="Validation macro-F1")
        axis.set_yticks(range(len(labels)), labels)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=.22)
        axis.margins(x=.15, y=.16)
    axes[0].set_ylabel("Learning rate / weight decay")
    save(fig, output, "search")


def plot_confusions(output, evaluation, classes):
    """Normalise confusion rows by true letter. LLM-assisted: Codex adapted the original heatmaps."""
    fig, axes = plt.subplots(2, 2, figsize=(8, 8), layout="constrained")
    axes.flat[-1].axis("off")
    for ax, name in zip(axes.flat, MAIN_MODELS):
        matrix = np.asarray(evaluation["models"][name]["confusion"], float)
        image = ax.imshow(matrix / matrix.sum(axis=1, keepdims=True), vmin=0, vmax=1, cmap="Blues")
        ax.set(title=MODELS[name], xlabel="Predicted", ylabel="Assigned")
        ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
        ax.set_yticks(range(len(classes)), classes, fontsize=7)
    fig.colorbar(image, ax=list(axes.flat), label="Fraction within assigned class", shrink=.7)
    save(fig, output, "confusions")


def plot_errors(output, labels, classes, predictions):
    """Draw the archived examples from frequent confusions. LLM-assisted: Codex adapted the original grid."""
    fig, axes = plt.subplots(4, 3, figsize=(8, 7))
    for column, name in enumerate(MAIN_MODELS):
        model = predictions[name]
        indices, examples = model["examples"]
        matrix = confusion(labels, model["predicted"], len(classes))
        np.fill_diagonal(matrix, 0)
        frequent = sorted(zip(*np.nonzero(matrix)), key=lambda pair: (-matrix[pair], pair))[:4]
        assert frequent == list(zip(labels[indices], model["predicted"][indices]))
        for row, (axis, index, pixels) in enumerate(zip(axes[:, column], indices, examples, strict=True)):
            assigned, predicted = classes[labels[index]], classes[model["predicted"][index]]
            assert assigned != predicted
            axis.imshow(pixels.reshape(28, 28), cmap="gray")
            axis.axis("off")
            heading = f"{MODELS[name]}\n" if row == 0 else ""
            axis.set_title(f"{heading}{assigned} → {predicted}", fontsize=9)
    fig.suptitle("Examples from the four most frequent confusion pairs per model")
    fig.tight_layout()
    save(fig, output, "error_examples")


def plot_rankings(output, labels, classes, predictions):
    """Draw macro ROC and cumulative gains. LLM-assisted: Codex reused the original ranking formulas."""
    grid = np.linspace(0, 1, 201)
    fraction = np.arange(1, len(labels) + 1) / len(labels)
    roc_fig, roc_ax = plt.subplots(figsize=(6.2, 3.2), layout="constrained")
    gain_fig, gain_ax = plt.subplots(figsize=(6.2, 3.2), layout="constrained")
    curves = {}
    for name, model in predictions.items():
        scores = model["scores"]
        curves[name] = per_letter_curves(labels, scores, len(classes))
        if name not in MAIN_MODELS:
            continue
        roc = [np.interp(grid, *curve) for curve in curves[name]]
        gains = []
        for index in range(len(classes)):
            order = np.argsort(-scores[:, index], kind="stable")
            positives = np.cumsum(labels[order] == index)
            gains.append(np.interp(grid, fraction, positives / positives[-1], left=0.0))
        for axis, values in ((roc_ax, roc), (gain_ax, gains)):
            axis.plot(grid, np.mean(values, axis=0), label=MODELS[name], color=COLORS[name])
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate")
    gain_ax.set(xlabel="Fraction of test images ranked", ylabel="Mean class gain")
    for axis in (roc_ax, gain_ax):
        axis.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=.7)
        axis.legend(loc="lower right")
        axis.grid(alpha=.2)
    save(roc_fig, output, "roc_macro")
    save(gain_fig, output, "gains_macro")

    with PdfPages(output / "roc_per_class.pdf") as pdf:
        for start in range(0, len(classes), 8):
            fig, axes = plt.subplots(4, 2, figsize=(8, 10), sharex=True, sharey=True)
            for index, ax in enumerate(axes.flat, start):
                for name in MODELS:
                    ax.plot(*curves[name][index], color=COLORS[name], label=MODELS[name])
                ax.plot([0, 1], [0, 1], "--", color="gray", lw=.6)
                ax.set_title(classes[index])
                ax.legend(fontsize=7, loc="lower right")
            fig.supxlabel("False positive rate")
            fig.supylabel("True positive rate")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def plot_diagnostics(output):
    """Plot frozen CNN filters and boosting gain. LLM-assisted: Codex adapted the original diagnostics."""
    with np.load(DATA / "diagnostics.npz", allow_pickle=False) as archive:
        filters, gains = archive["cnn_filters"], archive["boosting_split_gain"]
    fig, axes = plt.subplots(4, 4, figsize=(6.5, 6.5))
    for ax, kernel in zip(axes.flat, filters, strict=True):
        bound = float(np.max(np.abs(kernel)))
        ax.imshow(kernel[0], cmap="RdBu_r", vmin=-bound, vmax=bound)
        ax.axis("off")
    fig.suptitle("CNN first-layer filters (frozen weights)")
    fig.tight_layout()
    save(fig, output, "cnn_filters")
    fig, ax = plt.subplots(figsize=(5, 4.6), layout="constrained")
    heatmap = ax.imshow(gains.reshape(28, 28), cmap="magma")
    fig.colorbar(heatmap, ax=ax, label="Total training split gain")
    ax.set(xlabel="Pixel column", ylabel="Pixel row", title="Boosting training split gain")
    save(fig, output, "boosting_gain")


def write_result_tables(output, evaluation):
    """Export per-letter scores and the historical confusion counts.

    LLM-assisted: Codex replaced LaTeX snippets with the inspection CSVs.
    """
    letters = evaluation["classes"]
    models = evaluation["models"]
    with (output / "per_letter_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "letter", "test_images", "precision", "recall", "f1", "roc_auc"))
        for name, model in models.items():
            for letter in letters:
                scores = model["per_class"][letter]
                writer.writerow((
                    MODELS[name], letter, int(scores["support"]), scores["precision"],
                    scores["recall"], scores["f1-score"], model["auc"][letter],
                ))

    historical = models["logistic_historical"]["confusion"]
    with (output / "logistic_confusion_counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("assigned_letter", *letters))
        writer.writerows((letter, *row) for letter, row in zip(letters, historical, strict=True))


def main():
    """Verify the saved inputs and regenerate the report assets. LLM-assisted: Codex wired the entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "figures")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    evaluation = verify_results()
    labels, classes, _, predictions = load_predictions()
    ffnn, expanded = search_inputs()
    plot_data(output, classes)
    plot_searches(output, ffnn, expanded)
    plot_confusions(output, evaluation, classes)
    plot_errors(output, labels, classes, predictions)
    plot_rankings(output, labels, classes, predictions)
    plot_diagnostics(output)
    write_result_tables(output, evaluation)
    print(f"Verified four models, 24 letters and paired bootstrap intervals. Wrote assets to {output}.")


if __name__ == "__main__":
    main()
