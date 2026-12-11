"""Leave-one-country-out (LOCO) validation for the 2-class and 3-class AMR models.

A separate script from amr_risk_model.py - imports from it the same way
train_both_models.py and leave_one_city_out.py do, and does not modify it.

For each of the 5 countries in turn, trains a fresh build_pipeline() on the
other 4 countries' rows (60 rows) and predicts all of the held-out country's
rows (15 rows), for both the 2-class (median split, 66.7) and 3-class
(tertiles 41.1 / 83.3) targets.

Both Country and City are kept IN the predictors throughout, as instructed.
Unlike leave_one_city_out.py, holding out a whole country also removes every
one of its cities from training at the same time (each country has exactly
3 cities, all unique to it) - so this is a cleaner test than the city-level
version, which left 2 of a held-out city's 3 same-country cities in training
and could lean on Country as a stand-in for the missing City signal. Here
neither is available for the held-out rows; both become unseen categories
that fold, handled by handle_unknown="ignore".

    python leave_one_country_out.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from amr_risk_model import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_SOURCE_COLUMN,
    build_pipeline,
    load_data,
    make_binary_risk_labels,
    make_risk_labels,
)

DATA_PATH = "data/country_data.csv"
PREDICTOR_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REPORT_FIGURES_DIR = Path("report_figures")

# Light-mode chart chrome, green (not blue) for these confusion matrices,
# matching leave_one_city_out.py's choice - same reasoning: visually set
# leave-one-group-out results apart from the standard-CV figures.
CHART_SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
GREEN_STEPS = ["#f4faf1", "#dcf0d2", "#b9e2a6", "#8fce79", "#64b44f", "#3f9430", "#236b17"]


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 12,
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": INK_PRIMARY,
        "text.color": INK_PRIMARY,
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
        "figure.facecolor": CHART_SURFACE,
        "axes.facecolor": CHART_SURFACE,
        "savefig.facecolor": CHART_SURFACE,
    })


def save_green_confusion_matrix(cm: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    cmap = LinearSegmentedColormap.from_list("loco_green", GREEN_STEPS)
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=150)
    ax.imshow(cm, cmap=cmap, vmin=0)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_yticklabels(labels, fontsize=12)
    ax.set_xlabel("Predicted label", fontsize=13, labelpad=10)
    ax.set_ylabel("True label", fontsize=13, labelpad=10)
    ax.set_title(title, fontsize=13, pad=14)

    vmax = cm.max()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            ax.text(
                j, i, str(value), ha="center", va="center",
                fontsize=18, fontweight="bold",
                color=INK_PRIMARY if value < vmax * 0.6 else "#ffffff",
            )

    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color=CHART_SURFACE, linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.spines[:].set_visible(False)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def leave_one_country_out(X: pd.DataFrame, y: pd.Series, countries: pd.Series, positive_label: str | None = None):
    """Run leave-one-country-out CV. Returns (predicted_class, confidence, positive_class_proba).

    positive_class_proba is P(positive_label) per row, looked up by name in
    each fold's own classes_ (sklearn sorts classes alphabetically, so a
    fixed index would silently grab the wrong class - same fix applied in
    leave_one_city_out.py). None when positive_label is None (3-class case).
    """
    predicted_class = pd.Series(index=X.index, dtype=object)
    confidence = pd.Series(index=X.index, dtype=float)
    positive_proba = pd.Series(index=X.index, dtype=float) if positive_label is not None else None

    for country in sorted(countries.unique()):
        test_mask = (countries == country).to_numpy()
        train_mask = ~test_mask

        pipeline = build_pipeline()
        pipeline.fit(X.loc[train_mask], y.loc[train_mask])

        proba = pipeline.predict_proba(X.loc[test_mask])
        classes = list(pipeline.named_steps["forest"].classes_)
        pred_idx = np.argmax(proba, axis=1)

        test_index = X.index[test_mask]
        predicted_class.loc[test_index] = [classes[i] for i in pred_idx]
        confidence.loc[test_index] = proba[np.arange(len(pred_idx)), pred_idx]
        if positive_label is not None:
            pos_idx = classes.index(positive_label)
            positive_proba.loc[test_index] = proba[:, pos_idx]

    return predicted_class, confidence, positive_proba


def run_target(
    df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, labels: list[str],
    target_name: str, csv_path: str, cm_fig_path: Path, is_binary: bool,
) -> None:
    countries = df["Country"]
    positive_label = labels[-1] if is_binary else None  # "High risk" for the 2-class target
    predicted_class, confidence, positive_proba = leave_one_country_out(
        X, y, countries, positive_label=positive_label
    )

    actual = y.astype(str)
    predicted = predicted_class.astype(str)
    correct = actual == predicted

    out = pd.DataFrame({
        "City": df["City"],
        "Country": df["Country"],
        "Organism_Tested": df["Organism_Tested"],
        "Antibiotic_Class": df["Antibiotic_Class"],
        "actual_prevalence_pct": df[TARGET_SOURCE_COLUMN],
        "actual_class": actual,
        "predicted_class": predicted,
        "confidence": confidence.round(4),
        "correct": correct,
    })
    out.to_csv(csv_path, index=False)

    acc = accuracy_score(actual, predicted)
    macro_f1 = f1_score(actual, predicted, average="macro")
    chance_baseline = actual.value_counts(normalize=True).max()
    cm = confusion_matrix(actual, predicted, labels=labels)
    per_country_acc = out.groupby("Country")["correct"].mean().sort_values(ascending=False)

    print(f"=== {target_name}: leave-one-country-out results ===")
    print(f"  overall accuracy : {acc:.3f}")
    print(f"  macro-F1         : {macro_f1:.3f}")
    if is_binary:
        auc = roc_auc_score((actual == labels[-1]).astype(int), positive_proba.astype(float))
        print(f"  ROC-AUC          : {auc:.3f}")
    print(f"  chance baseline  : {chance_baseline:.3f}  (majority class share, {actual.value_counts().idxmax()})")
    print()

    print(f"=== {target_name}: confusion matrix (leave-one-country-out) ===")
    header = "true\\pred".ljust(10) + "".join(l.rjust(10) for l in labels)
    print(header)
    for true_label, row in zip(labels, cm):
        print(true_label.ljust(10) + "".join(str(v).rjust(10) for v in row))
    print()

    print(f"=== {target_name}: accuracy per country ===")
    for country, country_acc in per_country_acc.items():
        n = int((out["Country"] == country).sum())
        print(f"  {country:<12s} {country_acc:.3f}  (n={n})")
    print()

    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()
    n_classes = len(labels)
    save_green_confusion_matrix(
        cm, labels,
        f"Confusion matrix — {n_classes}-class AMR risk model\n(leave-one-country-out)",
        cm_fig_path,
    )
    print(f"Saved {cm_fig_path}")
    print()


def main() -> None:
    df = load_data(DATA_PATH)
    prevalence = df[TARGET_SOURCE_COLUMN].astype(float)
    X = df[PREDICTOR_COLUMNS]

    print("#" * 70)
    print("# 2-CLASS: LEAVE-ONE-COUNTRY-OUT")
    print("#" * 70)
    print()
    y2, _ = make_binary_risk_labels(prevalence)
    run_target(
        df, X, y2, labels=["Low risk", "High risk"], target_name="2-class",
        csv_path="predictions_loco_country_2class.csv",
        cm_fig_path=REPORT_FIGURES_DIR / "confusion_matrix_loco_country_2class.png",
        is_binary=True,
    )

    print("#" * 70)
    print("# 3-CLASS: LEAVE-ONE-COUNTRY-OUT")
    print("#" * 70)
    print()
    y3, _ = make_risk_labels(prevalence)
    run_target(
        df, X, y3, labels=["Low", "Medium", "High"], target_name="3-class",
        csv_path="predictions_loco_country_3class.csv",
        cm_fig_path=REPORT_FIGURES_DIR / "confusion_matrix_loco_country_3class.png",
        is_binary=False,
    )


if __name__ == "__main__":
    main()
