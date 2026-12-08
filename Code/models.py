"""Model fitting used by the Project 3 comparison."""

# LLM-assisted: Codex separated the original study runner into model functions.
import numpy as np

from evaluation import SEED


def prepared_pixels(cache, rows):
    """Invert and scale the archived uint8 crops. LLM-assisted: Codex extracted the original transform."""
    return 1.0 - cache[rows].astype(np.float32) / 255.0


def cnn_model():
    """Construct the two convolution blocks. LLM-assisted: Codex adapted the original constructor."""
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 24),
    )


def fit_cnn(cache, labels, fit_rows, *, learning_rate, weight_decay=0, epochs=12):
    """Fit the CPU CNN with shuffled batches of 128. LLM-assisted: Codex extracted the original loop."""
    import os
    import torch

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = cnn_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    for _ in range(epochs):
        order = rng.permutation(fit_rows)
        for start in range(0, len(order), 128):
            batch = order[start:start + 128]
            pixels = torch.from_numpy(prepared_pixels(cache, batch).reshape(-1, 1, 28, 28))
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(pixels), torch.from_numpy(labels[batch]))
            loss.backward()
            optimizer.step()
    return model


def predict_cnn(model, cache, rows):
    """Predict in bounded batches. LLM-assisted: Codex extracted the original inference loop."""
    import torch

    model.eval()
    chunks = np.array_split(rows, (len(rows) + 511) // 512)
    with torch.no_grad():
        return np.concatenate([
            model(torch.from_numpy(prepared_pixels(cache, chunk).reshape(-1, 1, 28, 28)))
            .softmax(dim=1).numpy()
            for chunk in chunks
        ])


def fit_boosting(cache, labels, fit_rows, *, max_iter=80, max_leaf_nodes=31,
                 max_depth=None, max_features=1.0, learning_rate=.1):
    """Fit histogram gradient boosting. LLM-assisted: Codex extracted the original settings."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    model = HistGradientBoostingClassifier(
        max_iter=max_iter, max_leaf_nodes=max_leaf_nodes, max_depth=max_depth,
        max_features=max_features, learning_rate=learning_rate,
        early_stopping=False, random_state=SEED,
    )
    return model.fit(prepared_pixels(cache, fit_rows), labels[fit_rows])


def predict_boosting(model, cache, rows):
    """Return probabilities in the fixed letter order. LLM-assisted: Codex extracted the original mapping."""
    probabilities = np.zeros((len(rows), 24))
    probabilities[:, model.classes_] = model.predict_proba(prepared_pixels(cache, rows))
    return probabilities


def fit_ffnn(trainer, cache, labels, fit_rows, monitor_rows, config, epochs):
    """Call the reused Project 2 manual trainer. LLM-assisted: Codex extracted this adapter."""
    layers, _, _, info = trainer.train_classifier(
        cache, labels, fit_rows, monitor_rows, config, epochs=epochs, patience=10,
    )
    return layers, info["best_epoch"]


def predict_ffnn(trainer, layers, config, cache, labels, rows):
    """Score with the reused Project 2 implementation. LLM-assisted: Codex extracted this adapter."""
    activations = [config["activation"]] * len(config["hidden"]) + ["softmax"]
    return trainer.score(cache, labels, rows, layers, activations, return_prob=True)[1]
