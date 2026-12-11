"""Leave-one-city-out (LOCO) validation for the 2-class and 3-class AMR models.

A separate script from amr_risk_model.py - imports from it the same way
train_both_models.py does, and does not modify it.

For each of the 15 cities in turn, trains a fresh build_pipeline() on the
other 14 cities' 70 rows and predicts the held-out city's 5 rows, for both
the 2-class (median split, 66.7) and 3-class (tertiles 41.1 / 83.3) targets.
This is a much harder test than the 5-fold stratified CV in amr_risk_model.py:
there, rows from the same city can land on both sides of a split; here, every
prediction is for a city the model never saw a single row of.

The City column is kept IN the predictors throughout, exactly as instructed -
NOT dropped for this analysis. A held-out city is simply a category that
fold's OneHotEncoder never saw during fit(), which handle_unknown="ignore"
turns into an all-zero row across every City_* column for that city's rows,
rather than raising an error. See the "NOTE ON KEEPING CITY IN THE PREDICTORS"
printed at the end for what this does, and does not, actually test - it is
not a bug, but it is not a full test of location-independence either, since
Country (and other non-grouped features) are never held out alongside City.

    python leave_one_city_out.py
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

# The 5-fold stratified CV accuracy figures amr_risk_model.py itself prints
# (run_cross_validation, default forest hyperparameters) - reproduced here
# only as fixed reference numbers for the comparison line, not recomputed.
PRIOR_CV_ACCURACY = {"2-class": 0.813, "3-class": 0.640}

# Light-mode chart chrome, matching amr_risk_model.py's palette choices,
# but green (not blue) for these two confusion matrices specifically, as
# requested, to visually set LOCO results apart from the standard-CV figures.
CHART_SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRIDLINE = "#e1e0d9"
AXIS_LINE = "#c3c2b7"
SERIES_BLUE = "#2a78d6"
GREEN_STEPS = ["#f4faf1", "#dcf0d2", "#b9e2a6", "#8fce79", "#64b44f", "#3f9430", "#236b17"]


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 12,
        "axes.edgecolor": AXIS_LINE,
        "axes.labelcolor": INK_PRIMARY,
        "text.color": INK_PRIMARY,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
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


def save_city_accuracy_chart(per_city: pd.Series, path: Path) -> None:
    ordered = per_city.sort_values(ascending=True)  # ascending so .sort then plot puts highest at top (barh)
    names = ordered.index.tolist()
    values = ordered.to_numpy()

    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)
    bars = ax.barh(names, values, color=SERIES_BLUE, height=0.62)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() + 0.015, bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}", va="center", ha="left", fontsize=10, color=INK_SECONDARY,
        )

    ax.set_xlabel("Accuracy (5 held-out rows per city)", fontsize=12, labelpad=8)
    ax.set_title(
        "Leave-one-city-out accuracy per city — 2-class AMR risk model",
        fontsize=13, pad=14,
    )
    ax.set_xlim(0, 1.12)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(axis="x", color=GRIDLINE, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_LINE)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def leave_one_city_out(X: pd.DataFrame, y: pd.Series, cities: pd.Series, positive_label: str | None = None):
    """Run LOCO CV. Returns (predicted_class, confidence, positive_class_proba).

    positive_class_proba is P(positive_label) per row, looked up by name in
    each fold's own pipeline.named_steps["forest"].classes_ rather than
    assumed to sit at a fixed index - sklearn sorts classes alphabetically,
    so for ["Low risk", "High risk"] that order is actually
    ["High risk", "Low risk"], and grabbing a fixed index without checking
    would silently score the wrong class. None (for the 3-class target,
    which has no single "positive" class) when positive_label is None.
    """
    predicted_class = pd.Series(index=X.index, dtype=object)
    confidence = pd.Series(index=X.index, dtype=float)
    positive_proba = pd.Series(index=X.index, dtype=float) if positive_label is not None else None

    for city in sorted(cities.unique()):
        test_mask = (cities == city).to_numpy()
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
) -> pd.Series:
    cities = df["City"]
    positive_label = labels[-1] if is_binary else None  # "High risk" for the 2-class target
    predicted_class, confidence, positive_proba = leave_one_city_out(X, y, cities, positive_label=positive_label)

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
    per_city_acc = out.groupby("City")["correct"].mean().sort_values(ascending=False)

    print(f"=== {target_name}: leave-one-city-out results ===")
    print(f"  overall accuracy : {acc:.3f}")
    print(f"  macro-F1         : {macro_f1:.3f}")
    if is_binary:
        auc = roc_auc_score((actual == labels[-1]).astype(int), positive_proba.astype(float))
        print(f"  ROC-AUC          : {auc:.3f}")
    print(f"  chance baseline  : {chance_baseline:.3f}  (majority class share, {actual.value_counts().idxmax()})")
    prior = PRIOR_CV_ACCURACY[target_name]
    print(f"  vs 5-fold stratified CV accuracy ({prior:.3f}): {acc - prior:+.3f}")
    print()

    print(f"=== {target_name}: confusion matrix (leave-one-city-out) ===")
    header = "true\\pred".ljust(10) + "".join(l.rjust(10) for l in labels)
    print(header)
    for true_label, row in zip(labels, cm):
        print(true_label.ljust(10) + "".join(str(v).rjust(10) for v in row))
    print()

    print(f"=== {target_name}: accuracy per city ===")
    for city, city_acc in per_city_acc.items():
        print(f"  {city:<30s} {city_acc:.2f}")
    print()

    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()
    n_classes = len(labels)
    save_green_confusion_matrix(
        cm, labels,
        f"Confusion matrix — {n_classes}-class AMR risk model\n(leave-one-city-out)",
        cm_fig_path,
    )
    print(f"Saved {cm_fig_path}")
    print()

    return per_city_acc


def main() -> None:
    df = load_data(DATA_PATH)
    prevalence = df[TARGET_SOURCE_COLUMN].astype(float)
    X = df[PREDICTOR_COLUMNS]

    print("#" * 70)
    print("# 2-CLASS: LEAVE-ONE-CITY-OUT")
    print("#" * 70)
    print()
    y2, _ = make_binary_risk_labels(prevalence)
    per_city_acc_2class = run_target(
        df, X, y2, labels=["Low risk", "High risk"], target_name="2-class",
        csv_path="predictions_loco_2class.csv",
        cm_fig_path=REPORT_FIGURES_DIR / "confusion_matrix_loco_2class.png",
        is_binary=True,
    )
    save_city_accuracy_chart(per_city_acc_2class, REPORT_FIGURES_DIR / "accuracy_per_city_loco_2class.png")
    print(f"Saved {REPORT_FIGURES_DIR / 'accuracy_per_city_loco_2class.png'}")
    print()

    print("#" * 70)
    print("# 3-CLASS: LEAVE-ONE-CITY-OUT")
    print("#" * 70)
    print()
    y3, _ = make_risk_labels(prevalence)
    run_target(
        df, X, y3, labels=["Low", "Medium", "High"], target_name="3-class",
        csv_path="predictions_loco_3class.csv",
        cm_fig_path=REPORT_FIGURES_DIR / "confusion_matrix_loco_3class.png",
        is_binary=False,
    )

    print("#" * 70)
    print("NOTE ON KEEPING CITY IN THE PREDICTORS")
    print("#" * 70)
    print("""
City was kept in the predictor set for every fold, as instructed - not
dropped. Mechanically this caused no error: handle_unknown="ignore" makes
the held-out city's City_<name> column simply absent from that fold's
fitted OneHotEncoder, so the held-out city's 5 rows get an all-zero vector
across every City_* column, same as any other unrecognized category. No
crash, no NaN, no silent misalignment - confirmed by predict_proba running
to completion for all 15 folds of both targets.

The real issue is methodological, not mechanical: Country is NOT held out
alongside City. Each of the 5 countries has exactly 3 cities in this
dataset, so leaving out one city still leaves the other 2 cities from the
same country in the training set. If Country (or anything correlated with
it) carries resistance signal, the model can still partly identify "this
sample is probably from Country X" even for a city it never saw a single
row of - which is a weaker test than true unseen-location generalization.
This is the same caveat documented elsewhere in this project for
hospital/collection-level leakage.
""")


if __name__ == "__main__":
    main()
