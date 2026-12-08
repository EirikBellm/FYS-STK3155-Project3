# Project 3 — Classifying Ancient Greek Letters Across Publications

**Eirik Bell-Mathiesen · FYS-STK3155 · University of Oslo**

[Report](report.pdf) · [Study notebook](Code/study.ipynb)

The study compares an FFNN, a CNN and histogram gradient boosting on cropped
Greek letters from AL-PUB v2. The Project 2 logistic model provides the
historical baseline. The study keeps publications together when splitting
the data and uses seed 2026.

## Study code

The notebook has saved outputs for the split, model selection, test scores and
rare-letter comparison. [Model fitting](Code/models.py) shows the estimators.
[Evaluation](Code/evaluation.py) checks the archived predictions and bootstrap.

## Detailed results

- [Per-letter metrics](Code/reproduction/results/per_letter_metrics.csv)
  gives test support, precision, recall, F1 and one-vs-rest AUC for each
  of the 24 letters and all four models.
- [Per-letter ROC curves](Code/reproduction/results/roc_per_class.pdf)
  plots each letter's one-vs-rest comparison.
- [Logistic baseline confusion counts](Code/reproduction/results/logistic_confusion_counts.csv)
  gives assigned letters in rows and predicted letters in columns.
  The three Project 3 matrices are in Figure 5 of the report.

## Reproduction

Use Python 3.12. Open the study notebook with this environment as its kernel.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r Code/requirements.txt

<details>
<summary>Regenerate figures and detailed result CSVs</summary>

    python Code/reproduction/reproduce.py

Outputs go to `build/figures/`. The [saved inputs](Code/reproduction/data/)
contain the frozen predictions, the aligned image and publication order,
and the [combined validation records](Code/reproduction/data/search-results.json). The script uses 2,000
shared publication resamples to check the test estimates.

The [gradient-check record](Code/reproduction/data/gradient_checks.csv)
and [receipt](Code/reproduction/data/project2-gradient-verification.json)
document the inherited FFNN check. The [logistic verification receipt](Code/reproduction/data/logistic-verification.json)
links the historical baseline to the Project 2 checkpoint and the test
label and image order.

</details>

<details>
<summary>Repeat development fitting</summary>

[The refitter](Code/reproduction/refit.py) uses the original prepared Project 2
checkout with the development cache, split manifest, grouped folds and
reused FFNN source. The original source and data hashes are in the
[development record](Code/reproduction/data/development-verification.json).

    python -m pip install torch==2.15.0
    python Code/reproduction/refit.py /path/to/project2 build/cnn --model cnn

The default fits the recorded configuration. Use `--mode original-search`
to repeat model selection or `--mode follow-up` for the CNN or boosting
development comparisons. The FFNN uses the Project 2 checkout's dependencies.

</details>

[AL-PUB v2 dataset](https://www.kaggle.com/datasets/miswindall/al-pub-v2)
