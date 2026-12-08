"""Optionally repeat development-only fitting with the original Project 2 inputs."""

# LLM-assisted: Codex adapted grouped selection and final refitting from the study runner.
import argparse
import csv
from hashlib import file_digest
import importlib
import json
from math import ceil
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import read_json
from models import fit_boosting, fit_cnn, fit_ffnn, predict_boosting, predict_cnn, predict_ffnn

P2_RESULTS = Path("results/classification_part_e")
P2_IMAGES = Path("data/alpub_v2/processed_part_e/development_uint8.npy")


def development(project2, use_ffnn):
    """Load the authenticated development inputs. LLM-assisted: Codex adapted the original input checks."""
    checks = read_json("development-verification.json")["development_inputs"]
    inputs = [P2_RESULTS / "reconstructed_manifest.csv", P2_RESULTS / "shared_folds.npz", P2_IMAGES]
    if use_ffnn:
        inputs += [Path("Code") / file for file in ("part_e_classification.py", "reused_network.py", "reused_project1.py")]
    for relative in inputs:
        with (project2 / relative).open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != checks[relative.as_posix()]:
                raise ValueError(f"Input differs from the archived Project 2 source: {relative}")
    with (project2 / inputs[0]).open(newline="", encoding="utf-8") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if row["status"] == "kept" and row["split"] == "development"
        ]
    classes = read_json("frozen-selection.json")["classes"]
    indices = {name: index for index, name in enumerate(classes)}
    labels = np.array([indices[row["label"]] for row in rows], dtype=np.int64)
    pixels = np.load(project2 / P2_IMAGES, mmap_mode="r", allow_pickle=False)
    with np.load(project2 / inputs[1], allow_pickle=False) as folds:
        membership = [
            tuple(folds[f"{part}_{fold}"] for part in ("fit", "monitor", "validation"))
            for fold in range(5)
        ]
    trainer = None
    if use_ffnn:
        sys.path.insert(0, str(project2 / "Code"))
        trainer = importlib.import_module("part_e_classification")
        if list(trainer.NAMES) != classes:
            raise ValueError("Project 2 letter order differs from the archived order")
    return pixels, labels, membership, trainer


def fit(name, config, pixels, labels, rows, monitor, trainer, epochs=None):
    """Fit one candidate using the recorded estimator. LLM-assisted: Codex extracted the dispatch."""
    if name == "ffnn":
        return fit_ffnn(trainer, pixels, labels, rows, monitor, config, epochs or 100)
    if name == "cnn":
        count = epochs or 12
        return fit_cnn(pixels, labels, rows, learning_rate=config["lr"],
                       weight_decay=config.get("weight_decay", 0), epochs=count), count
    config = {**config, "max_iter": epochs or config.get("max_iter", 80)}
    return fit_boosting(pixels, labels, rows, **config), config["max_iter"]


def compare(name, configs, pixels, labels, folds, trainer):
    """Score candidates on the five grouped validation folds. LLM-assisted: Codex adapted the original loop."""
    trials = []
    for config in configs:
        records = []
        for fold, (rows, monitor, validation) in enumerate(folds):
            start = monotonic()
            model, best = fit(name, config, pixels, labels, rows, monitor, trainer)
            seconds = monotonic() - start
            if name == "cnn":
                probabilities = predict_cnn(model, pixels, validation)
            elif name == "boosting":
                probabilities = predict_boosting(model, pixels, validation)
            else:
                probabilities = predict_ffnn(trainer, model, config, pixels, labels, validation)
            score = f1_score(labels[validation], probabilities.argmax(axis=1), labels=range(24),
                             average="macro", zero_division=0)
            records.append({"macro_f1": float(score), "seconds": seconds,
                            "best_epoch": int(best), "fit_rows": len(rows)})
            print(f"{name} fold {fold + 1}: {score:.4f}", flush=True)
        trials.append({"config": config, "folds": records,
                       "mean_macro_f1": float(np.mean([record["macro_f1"] for record in records]))})
    return trials


def save_model(name, model, trainer, output):
    """Save an optional development fit. LLM-assisted: Codex adapted the original checkpoint writers."""
    if name == "ffnn":
        trainer.save_weights(output / "ffnn.npz", model)
    elif name == "cnn":
        import torch
        torch.save(model.state_dict(), output / "cnn.pt")
    else:
        import joblib
        joblib.dump(model, output / "boosting.joblib")


def main():
    """Select a development run. LLM-assisted: Codex wired the reproducibility entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project2", type=Path, help="Original Project 2 checkout with prepared data")
    parser.add_argument("output", type=Path, help="A new directory for this run")
    parser.add_argument("--model", choices=("cnn", "boosting", "ffnn"), required=True)
    parser.add_argument("--mode", choices=("frozen-fit", "original-search", "follow-up"), default="frozen-fit")
    args = parser.parse_args()
    if args.mode == "follow-up" and args.model == "ffnn":
        parser.error("The follow-up search covered CNN and boosting")
    if args.output.exists():
        parser.error("Choose a new output directory")
    try:
        pixels, labels, folds, trainer = development(args.project2.resolve(), args.model == "ffnn")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not load the archived Project 2 inputs: {exc}\n")
    args.output.mkdir(parents=True)
    fixed = read_json("frozen-selection.json")["models"][args.model]
    config, epochs = fixed["config"], fixed["epochs"]
    with threadpool_limits(limits=4):
        if args.mode != "frozen-fit":
            search = read_json("search-results.json")
            if args.mode == "original-search":
                configs = [row["config"] for row in search["original"][args.model]]
            else:
                configs = search["follow_up_grid"][args.model]
            trials = compare(args.model, configs, pixels, labels, folds, trainer)
            (args.output / "search.json").write_text(json.dumps(trials, indent=2) + "\n")
            if args.mode == "follow-up":
                return
            winner = max(trials, key=lambda trial: trial["mean_macro_f1"])
            config = winner["config"]
            if args.model == "ffnn":
                budgets = [fold["best_epoch"] * fold["fit_rows"] for fold in winner["folds"]]
                epochs = max(1, ceil(np.median(budgets) / len(labels)))
        start = monotonic()
        model, _ = fit(args.model, config, pixels, labels, np.arange(len(labels)), None, trainer, epochs)
        seconds = monotonic() - start
    save_model(args.model, model, trainer, args.output)
    record = {"config": config, "epochs": int(epochs), "seconds": seconds}
    (args.output / "fit.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
