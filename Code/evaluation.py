"""Score the frozen test predictions and verify their publication bootstrap."""

# LLM-assisted: Codex adapted evaluation and bootstrap code from the study runner.
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, roc_curve, auc


DATA = Path(__file__).resolve().parent / "reproduction" / "data"
MODELS = {
    "cnn": "CNN",
    "boosting": "Boosting",
    "ffnn": "FFNN",
    "logistic_historical": "Project 2 logistic",
}
SEED = 2026


def read_json(filename):
    """Load one saved JSON input. LLM-assisted: Codex supplied this loader."""
    return json.loads((DATA / filename).read_text(encoding="utf-8"))


def load_predictions():
    """Check image order and class order against the archived manifest.

    LLM-assisted: Codex adapted the study's prediction-alignment checks.
    """
    with np.load(DATA / "assessment-order.npz", allow_pickle=False) as values:
        ids, labels, classes, groups = (values[key] for key in ("ids", "y", "classes", "groups"))
    if len(np.unique(ids)) != len(ids) or labels.shape != ids.shape or groups.shape != ids.shape:
        raise ValueError("Invalid assessment manifest")
    models = {}
    for name in MODELS:
        with np.load(DATA / f"{name}-predictions.npz", allow_pickle=False) as archive:
            for key, expected in (("ids", ids), ("y", labels), ("classes", classes)):
                np.testing.assert_array_equal(archive[key], expected, err_msg=f"{name}: {key}")
            scores = archive["probabilities"]
            examples = archive["example_indices"], archive["examples"]
        if scores.shape != (len(labels), len(classes)) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid scores for {name}")
        if not ((0 <= scores) & (scores <= 1)).all():
            raise ValueError(f"Scores outside [0, 1] for {name}")
        np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6, rtol=0)
        models[name] = {"scores": scores, "predicted": scores.argmax(axis=1), "examples": examples}
    return labels, classes.tolist(), groups, models


def confusion(labels, predicted, n_classes):
    """Count assigned-by-predicted pairs. LLM-assisted: Codex supplied this function."""
    return np.bincount(labels * n_classes + predicted, minlength=n_classes**2).reshape(
        n_classes, n_classes
    )


def per_letter_curves(labels, scores, n_classes):
    """Compute one-vs-rest ROC curves. LLM-assisted: Codex adapted the plotting script."""
    return [roc_curve(labels == index, scores[:, index])[:2] for index in range(n_classes)]


def bootstrap_scores(labels, predicted, group_indices, draws, n_classes):
    """Score the same whole-publication resamples for each model.

    LLM-assisted: Codex adapted the count-based bootstrap in the study runner.
    """
    # Count each publication's assigned-by-predicted class pairs.
    indices = (group_indices * n_classes + labels) * n_classes + predicted
    grouped = np.bincount(indices, minlength=draws.shape[1] * n_classes**2)
    # Float64 matrix multiplication preserves these integer counts exactly.
    samples = (draws @ grouped.reshape(draws.shape[1], -1)).reshape(-1, n_classes, n_classes)
    true_positive = np.diagonal(samples, axis1=1, axis2=2)
    denominators = samples.sum(axis=1) + samples.sum(axis=2)
    f1 = np.divide(
        2 * true_positive, denominators, out=np.zeros_like(true_positive), where=denominators != 0
    )
    return {
        "accuracy": true_positive.sum(axis=1) / samples.sum(axis=(1, 2)),
        "macro_f1": f1.mean(axis=1),
    }


def verify_model_metrics(labels, classes, prediction, saved):
    """Check overall scores and per-letter results.

    LLM-assisted: Codex separated the point estimates from the bootstrap checks.
    """
    n_classes = len(classes)
    predicted = prediction["predicted"]
    matrix = confusion(labels, predicted, n_classes)
    np.testing.assert_array_equal(matrix, saved["confusion"])

    report = classification_report(
        labels, predicted, labels=range(n_classes), target_names=classes,
        zero_division=0, output_dict=True,
    )
    np.testing.assert_allclose(
        [np.mean(labels == predicted), report["macro avg"]["f1-score"]],
        [saved["accuracy"], saved["macro_f1"]], atol=1e-12, rtol=0,
    )

    metrics = ("precision", "recall", "f1-score", "support")
    np.testing.assert_allclose(
        [[report[letter][metric] for metric in metrics] for letter in classes],
        [[saved["per_class"][letter][metric] for metric in metrics] for letter in classes],
        atol=1e-12, rtol=0,
    )
    curves = per_letter_curves(labels, prediction["scores"], n_classes)
    np.testing.assert_allclose(
        [auc(*curve) for curve in curves], [saved["auc"][letter] for letter in classes],
        atol=1e-12, rtol=0,
    )


def verify_bootstrap(labels, groups, predictions, saved):
    """Check accuracy standard errors and paired score intervals.

    LLM-assisted: Codex extracted the publication-bootstrap checks.
    """
    _, group_indices = np.unique(groups, return_inverse=True)
    n_groups = int(group_indices.max()) + 1
    assert n_groups == saved["bootstrap_publications"] == 284
    n_classes = len(saved["classes"])

    # Share each publication draw across models to keep score differences paired.
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=2000).astype(float)
    resamples = {}
    for name, prediction in predictions.items():
        scores = bootstrap_scores(labels, prediction["predicted"], group_indices, draws, n_classes)
        resamples[name] = scores
        np.testing.assert_allclose(
            scores["accuracy"].std(ddof=1), saved["models"][name]["accuracy_se"],
            atol=1e-12, rtol=0,
        )

    for pair, intervals in saved["pairwise_intervals"].items():
        first, second = pair.split(" minus ")
        for metric, expected in intervals.items():
            difference = resamples[first][metric] - resamples[second][metric]
            np.testing.assert_allclose(
                np.quantile(difference, [.025, .975]), expected, atol=1e-12, rtol=0,
            )


def verify_results():
    """Check the archived files and reproduce the reported test results.

    LLM-assisted: Codex adapted the study's numerical verification.
    """
    for filename, expected in read_json("SHA256.json").items():
        with (DATA / filename).open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Evidence hash differs for {filename}")

    labels, classes, groups, predictions = load_predictions()
    saved = read_json("evaluation.json")
    assert (len(labels), len(classes)) == (46723, 24)
    assert saved["classes"] == classes
    for name, prediction in predictions.items():
        verify_model_metrics(labels, classes, prediction, saved["models"][name])
    verify_bootstrap(labels, groups, predictions, saved)
    return saved
