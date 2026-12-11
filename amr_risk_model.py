"""Random Forest risk classifier for data/country_data.csv.

FINAL MODEL used for the IRIS submission, trained on data/country_data.csv:
2-class (Low risk / High risk, median split of AMR_Prevalence_Pct), run by
main(). The earlier 3-class (Low/Medium/High) version is kept for reference
in comparison_analysis() — it does not run by default; pass --compare-3-class
to include it — and is not part of the submitted model.

Running this script saves the fitted pipeline to final_amr_model.joblib, and
saves three report figures (confusion matrix, feature importance, per-fold
accuracy) as PNGs under report_figures/.
Use predict_new_sample.py to score a new water sample against the saved model.

Separate from the TB pipeline (amr.py / predict_resistance.py) — this file is
environmental AMR surveillance data (river/wastewater E. coli, not TB patient
isolates) and shares no sample ID with the rest of the project.

RESEARCH ONLY. 75 rows total; treat every number here as a rough estimate,
not a validated result.
"""

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless-safe: this script has no display, only saves PNGs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_FEATURES = [
    "Water_Temperature_C",
    "Daily_Mean_Air_Temperature_C",
    "Precipitation_Sampling_Day_mm",
    "Precipitation_Prev_7d_mm",
    "Population_Density_people_km2",
    "Land_Use_Builtup_Pct",
    "Distance_To_Nearest_WWTP_km",
    "Hospital_Proximity_Nearest_km",
    "Hospital_Density_5km_Buffer",
]

CATEGORICAL_FEATURES = [
    "Country",
    "City",
    "Organism_Tested",
    "Antibiotic_Class",
    "Season",
    "Agricultural_Pressure",
    "Industrial_Pressure",
]

TARGET_SOURCE_COLUMN = "AMR_Prevalence_Pct"
N_FOLDS = 5
RANDOM_STATE = 42
MODEL_PATH = Path("final_amr_model.joblib")

# Grid for tune_hyperparameters(). class_weight and random_state are left out
# on purpose - those are fixed design choices (imbalance handling,
# reproducibility), not knobs to optimize accuracy against.
PARAM_GRID = {
    "forest__n_estimators": [100, 300, 500],
    "forest__max_depth": [None, 5, 10, 20],
    "forest__min_samples_leaf": [1, 2, 4],
    "forest__max_features": ["sqrt", "log2", None],
}

REPORT_FIGURES_DIR = Path("report_figures")

# Static, light-mode-only palette for generate_report_figures(). These PNGs go
# into a written report rather than an interactive page, so there's no dark
# mode or hover layer to design for - just the light chart chrome and the
# single-hue sequential blue ramp from this repo's dataviz palette reference.
CHART_SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRIDLINE = "#e1e0d9"
AXIS_LINE = "#c3c2b7"
SERIES_BLUE = "#2a78d6"  # categorical slot 1 - used for every single-series bar chart here
SEQUENTIAL_BLUE_STEPS = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def load_data(path: Path) -> pd.DataFrame:
    # Row 1 is a free-text title ("IRIS_Master Database- Aarna"), row 2 is the
    # real header, so the real table starts one row later than usual.
    return pd.read_csv(path, header=1)


def describe_target_distribution(prevalence: pd.Series) -> None:
    print("=== AMR_Prevalence_Pct distribution (n=%d) ===" % len(prevalence))
    print(prevalence.describe().to_string())
    print()
    print("Decile spread:")
    for p in (10, 25, 33, 50, 67, 75, 90):
        print(f"  p{p:<3} = {np.percentile(prevalence, p):.1f}")
    print()


def make_risk_labels(prevalence: pd.Series) -> tuple[pd.Series, np.ndarray]:
    """Bin AMR_Prevalence_Pct into Low/Medium/High using data-driven tertiles.

    Fixed round-number cutoffs (e.g. <30/30-70/>70) would be arbitrary here —
    the data is skewed toward high values (a big cluster at 80-89%), so a
    flat 33/33/33 split via tertiles is what actually keeps the three classes
    roughly balanced, which matters for stratified k-fold with only 75 rows.
    """
    labels, edges = pd.qcut(
        prevalence, q=3, labels=["Low", "Medium", "High"], retbins=True
    )
    print("=== Chosen cutoffs (tertiles of the observed data) ===")
    print(f"  Low    : < {edges[1]:.1f}")
    print(f"  Medium : {edges[1]:.1f} - {edges[2]:.1f}")
    print(f"  High   : > {edges[2]:.1f}")
    print()
    print("Resulting class counts:")
    print(labels.value_counts().to_string())
    print()
    return labels, edges


def make_binary_risk_labels(prevalence: pd.Series) -> tuple[pd.Series, np.ndarray]:
    """Bin AMR_Prevalence_Pct into Low risk/High risk at the median (2-class).

    Companion to make_risk_labels' 3-class tertile split. Uses the same
    data-driven quantile approach (q=2 instead of q=3) so the accuracy/
    confusion-matrix comparison between the two isn't confounded by one using
    a computed cutoff and the other a hand-picked one.
    """
    labels, edges = pd.qcut(
        prevalence, q=2, labels=["Low risk", "High risk"], retbins=True
    )
    print("=== Chosen cutoff (median split of the observed data) ===")
    print(f"  Low risk  : < {edges[1]:.1f}")
    print(f"  High risk : > {edges[1]:.1f}")
    print()
    print("Resulting class counts:")
    print(labels.value_counts().to_string())
    print()
    return labels, edges


def build_pipeline() -> Pipeline:
    # Numeric columns: fill any gap with the column median (defensive; this
    # dataset has none, but the pipeline shouldn't break if a future export does).
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
    ])
    # Categorical columns: fill gaps with an explicit placeholder, then one-hot
    # encode. All remaining columns are now genuine low-cardinality categories
    # (5-15 distinct values each), but handle_unknown="ignore" is kept as a
    # defensive default: Agricultural_Pressure still has a few one-off variants
    # (e.g. "Low (Upper Lea)"), and with only 75 rows split across 5 folds a
    # test fold can still land on a value the training folds never saw.
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    prepare = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
    forest = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=2,
    )
    return Pipeline([("prepare", prepare), ("forest", forest)])


def run_cross_validation(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, labels: list[str],
    positive_label: str | None = None,
    confusion_matrix_figure_path: Path | None = None,
) -> float:
    """Cross-validate accuracy, macro-F1, and ROC-AUC on the same folds.

    positive_label, when given, is a single class (e.g. "High risk") to
    report precision/recall for from the aggregated out-of-fold predictions
    below - only meaningful for the binary 2-class call, so the 3-class
    caller leaves it unset and that section is skipped.

    confusion_matrix_figure_path, when given, saves the confusion matrix
    computed below (the same `cm` that gets printed) as a PNG heatmap - the
    existing 2-class caller doesn't pass this (its own figure already comes
    from generate_report_figures), so leaving it unset changes nothing there.
    """
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Binary (2 labels) uses the plain "roc_auc" scorer; 3+ labels needs the
    # one-vs-rest macro-averaged version. Both pull predicted probabilities
    # from the same fitted-per-fold models cross_validate() produces - not a
    # second, differently-configured evaluation.
    roc_auc_scoring = "roc_auc" if len(labels) == 2 else "roc_auc_ovr"
    cv_results = cross_validate(
        pipeline, X, y, cv=cv,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro", "roc_auc": roc_auc_scoring},
    )
    accuracy_scores = cv_results["test_accuracy"]
    f1_scores = cv_results["test_f1_macro"]
    auc_scores = cv_results["test_roc_auc"]

    print("=== Cross-validated accuracy (%d-fold, stratified) ===" % N_FOLDS)
    print("  per fold:", np.round(accuracy_scores, 3).tolist())
    print(f"  mean = {accuracy_scores.mean():.3f}  (+/- {accuracy_scores.std():.3f})")
    print()

    print(f"=== Cross-validated F1 (macro, {N_FOLDS}-fold, same folds as accuracy) ===")
    print("  per fold:", np.round(f1_scores, 3).tolist())
    print(f"  mean = {f1_scores.mean():.3f}  (+/- {f1_scores.std():.3f})")
    print()

    auc_kind = "binary" if len(labels) == 2 else "one-vs-rest macro"
    print(f"=== Cross-validated ROC-AUC ({auc_kind}, {N_FOLDS}-fold, from predicted probabilities) ===")
    print("  per fold:", np.round(auc_scores, 3).tolist())
    print(f"  mean = {auc_scores.mean():.3f}  (+/- {auc_scores.std():.3f})")
    print()

    # cross_val_predict gives one out-of-fold prediction per row (each row is
    # predicted by a model that never saw it during training), so a single
    # confusion matrix built from these covers the whole dataset without the
    # leakage a train-then-evaluate-on-training-data matrix would have.
    y_pred = cross_val_predict(pipeline, X, y, cv=cv)
    cm = confusion_matrix(y, y_pred, labels=labels)
    print("=== Aggregated confusion matrix (out-of-fold predictions) ===")
    header = "true\\pred".ljust(10) + "".join(l.rjust(10) for l in labels)
    print(header)
    for true_label, row in zip(labels, cm):
        print(true_label.ljust(10) + "".join(str(v).rjust(10) for v in row))
    print()
    print(f"Overall out-of-fold accuracy: {accuracy_score(y, y_pred):.3f}")
    print()

    if confusion_matrix_figure_path is not None:
        REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        _apply_report_style()
        title = (
            f"Confusion matrix — {len(labels)}-class AMR risk model\n"
            f"(5-fold stratified CV, out-of-fold predictions)"
        )
        _save_confusion_matrix_heatmap(cm, labels, confusion_matrix_figure_path, title=title)
        print(f"Saved confusion matrix figure to {confusion_matrix_figure_path}")
        print()

    if positive_label is not None:
        precision = precision_score(y, y_pred, pos_label=positive_label)
        recall = recall_score(y, y_pred, pos_label=positive_label)
        print(f"=== Precision / recall for '{positive_label}' (out-of-fold predictions) ===")
        print(f"  precision = {precision:.3f}")
        print(f"  recall    = {recall:.3f}")
        print()

    return float(accuracy_scores.mean())


def report_feature_importance(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, top_n: int = 20) -> None:
    # This fits on ALL 75 rows (not a CV fold) purely to look at which
    # features the forest leaned on. It is not a performance number — that
    # comes from the cross-validation above — and, per amr.py's existing
    # convention in this project, it describes what the model relied on,
    # not a proven causal driver of AMR prevalence.
    pipeline.fit(X, y)
    feature_names = pipeline.named_steps["prepare"].get_feature_names_out()
    importances = pipeline.named_steps["forest"].feature_importances_
    order = np.argsort(importances)[::-1][:top_n]

    print(f"=== Top {top_n} feature importances (fit on all data) ===")
    for i in order:
        print(f"  {feature_names[i]:<55s} {importances[i]:.4f}")
    print()


def save_model(pipeline: Pipeline, path: Path, n_rows: int) -> None:
    # Expects `pipeline` to already be fit (report_feature_importance fits it
    # on all rows as a side effect) — this just persists that fitted state,
    # it does not train anything itself.
    joblib.dump(pipeline, path)
    print(f"Saved fitted pipeline to {path} (trained on all {n_rows} rows; "
          f"see predict_new_sample.py to use it on a new sample).")
    print()


def _readable_feature_name(name: str) -> str:
    # ColumnTransformer prefixes every column with its block name
    # ("numeric__Water_Temperature_C") - fine for the printed report, but not
    # for a chart meant for a research audience.
    return name.split("__", 1)[1] if "__" in name else name


def _apply_report_style() -> None:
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


def _save_confusion_matrix_heatmap(
    cm: np.ndarray, labels: list[str], path: Path,
    title: str = "Confusion matrix — 2-class AMR risk model\n(5-fold stratified CV, out-of-fold predictions)",
) -> None:
    cmap = LinearSegmentedColormap.from_list("sequential_blue", SEQUENTIAL_BLUE_STEPS)
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=150)
    ax.imshow(cm, cmap=cmap, vmin=0)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_yticklabels(labels, fontsize=12)
    ax.set_xlabel("Predicted label", fontsize=13, labelpad=10)
    ax.set_ylabel("True label", fontsize=13, labelpad=10)
    ax.set_title(title, fontsize=13, pad=14)

    # Cell text: dark ink on the pale end of the ramp, white on the dark end,
    # so the count stays readable against whatever shade that cell landed on.
    vmax = cm.max()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            ax.text(
                j, i, str(value), ha="center", va="center",
                fontsize=18, fontweight="bold",
                color=INK_PRIMARY if value < vmax * 0.6 else "#ffffff",
            )

    # Thin surface-color gap between cells (the skill's "surface gap" spacer),
    # done here as minor gridlines drawn in the chart's own background color.
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color=CHART_SURFACE, linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.spines[:].set_visible(False)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _save_importance_barh_chart(
    importances: pd.Series, title: str, xlabel: str, path: Path, top_n: int,
) -> None:
    top = importances.sort_values(ascending=False).head(top_n)
    # Reversed so the largest bar draws at the TOP of the horizontal chart.
    names = top.index.tolist()[::-1]
    values = top.to_numpy(dtype=float)[::-1]

    fig, ax = plt.subplots(figsize=(9, 6.5), dpi=150)
    bars = ax.barh(names, values, color=SERIES_BLUE, height=0.62)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() + values.max() * 0.015, bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}", va="center", ha="left", fontsize=10.5, color=INK_SECONDARY,
        )

    ax.set_xlabel(xlabel, fontsize=12, labelpad=8)
    ax.set_title(title, fontsize=14, pad=14)
    ax.set_xlim(0, values.max() * 1.18)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.grid(axis="x", color=GRIDLINE, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_LINE)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _save_feature_importance_chart(pipeline: Pipeline, path: Path, top_n: int = 15) -> None:
    feature_names = pipeline.named_steps["prepare"].get_feature_names_out()
    importances = pd.Series(
        pipeline.named_steps["forest"].feature_importances_,
        index=[_readable_feature_name(n) for n in feature_names],
    )
    _save_importance_barh_chart(
        importances, f"Top {top_n} feature importances — 2-class AMR risk model",
        "Feature importance (Gini, fit on all rows)", path, top_n,
    )


def grouped_feature_importances(pipeline: Pipeline) -> pd.Series:
    """Collapse one-hot columns back to their source column.

    E.g. categorical__City_Beijing, categorical__City_Berlin, ... all sum
    into "City"; numeric features (already one column each) pass through
    unchanged. Purely a re-aggregation of the fitted model's existing
    feature_importances_ for reporting - doesn't touch the model itself.
    """
    feature_names = pipeline.named_steps["prepare"].get_feature_names_out()
    importances = pipeline.named_steps["forest"].feature_importances_
    grouped: dict[str, float] = {}
    for name, importance in zip(feature_names, importances):
        readable = _readable_feature_name(name)
        if readable in NUMERIC_FEATURES:
            source = readable
        else:
            source = next(c for c in CATEGORICAL_FEATURES if readable.startswith(c + "_"))
        grouped[source] = grouped.get(source, 0.0) + float(importance)
    return pd.Series(grouped).sort_values(ascending=False)


def report_saved_model_feature_importance(model_path: Path, top_n: int = 10) -> None:
    """Report top-N importances from the model file actually saved to disk.

    Loads model_path with joblib.load rather than refitting in memory, so
    this reflects exactly what final_amr_model.joblib contains: the
    default-hyperparameter 2-class pipeline. (The GridSearchCV-tuned
    variant from tune_hyperparameters is never saved to this file - see its
    docstring - so it is not what this function reports on.)
    """
    if not model_path.exists():
        print(f"=== Feature importance from {model_path} ===")
        print("  not found - run amr_risk_model.py first to produce this file.")
        print()
        return

    pipeline = joblib.load(model_path)
    feature_names = pipeline.named_steps["prepare"].get_feature_names_out()
    ungrouped = pd.Series(
        pipeline.named_steps["forest"].feature_importances_,
        index=[_readable_feature_name(n) for n in feature_names],
    ).sort_values(ascending=False)
    grouped = grouped_feature_importances(pipeline)

    print(f"=== Top {top_n} feature importances from {model_path} (ungrouped: one-hot columns separate) ===")
    for name, value in ungrouped.head(top_n).items():
        print(f"  {name:<40s} {value:.4f}")
    print()

    print(f"=== Top {top_n} feature importances from {model_path} (grouped: one-hot columns summed per source) ===")
    for name, value in grouped.head(top_n).items():
        print(f"  {name:<40s} {value:.4f}")
    print()

    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    chart_path = REPORT_FIGURES_DIR / "feature_importance_grouped_top10.png"
    _apply_report_style()
    _save_importance_barh_chart(
        grouped, f"Top {top_n} grouped feature importances\n2-class AMR risk model (saved model)",
        "Feature importance (Gini, summed across one-hot columns)", chart_path, top_n,
    )
    print(f"Saved grouped importance chart to {chart_path}")
    print()


def _save_fold_accuracy_chart(fold_scores: np.ndarray, path: Path) -> None:
    fold_labels = [f"Fold {i}" for i in range(1, len(fold_scores) + 1)]
    mean = float(fold_scores.mean())

    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=150)
    bars = ax.bar(fold_labels, fold_scores, color=SERIES_BLUE, width=0.55)

    for bar, value in zip(bars, fold_scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}",
            ha="center", va="bottom", fontsize=11, color=INK_SECONDARY,
        )

    ax.axhline(mean, color=INK_SECONDARY, linestyle="--", linewidth=2)
    # Anchored at the left edge, below the line: every bar's own value label
    # sits above its bar, and the lowest bar (fold 3) is well below the mean
    # line at this edge, so this placement can't collide with any of them.
    ax.text(
        -0.42, mean - 0.035, f"mean = {mean:.3f}",
        ha="left", va="top", fontsize=11, color=INK_SECONDARY, fontstyle="italic",
    )

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy", fontsize=12, labelpad=8)
    ax.set_title(
        "Cross-validated accuracy per fold — 2-class AMR risk model\n(5-fold stratified CV)",
        fontsize=14, pad=14,
    )
    ax.grid(axis="y", color=GRIDLINE, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_LINE)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def generate_report_figures(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, labels: list[str],
    out_dir: Path = REPORT_FIGURES_DIR,
) -> None:
    """Save three presentation-ready PNGs for the final 2-class model.

    `pipeline` must already be fit on all rows (report_feature_importance does
    this as a side effect) — that fitted state is what the feature-importance
    chart reads. The confusion-matrix and per-fold-accuracy charts independently
    re-run the same StratifiedKFold scheme run_cross_validation uses (same
    N_FOLDS, same RANDOM_STATE), so the numbers plotted here match what was
    printed above rather than being a second, different evaluation.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    _apply_report_style()

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_scores = cross_val_score(build_pipeline(), X, y, cv=cv, scoring="accuracy")
    y_pred = cross_val_predict(build_pipeline(), X, y, cv=cv)
    cm = confusion_matrix(y, y_pred, labels=labels)

    _save_confusion_matrix_heatmap(cm, labels, out_dir / "confusion_matrix.png")
    _save_feature_importance_chart(pipeline, out_dir / "feature_importance.png")
    _save_fold_accuracy_chart(fold_scores, out_dir / "fold_accuracy.png")

    print(f"Saved 3 report figures to {out_dir}/ "
          "(confusion_matrix.png, feature_importance.png, fold_accuracy.png)")
    print()


def tune_hyperparameters(X: pd.DataFrame, y: pd.Series, label: str, baseline_accuracy: float) -> None:
    """Grid search the Random Forest's hyperparameters.

    Reuses the exact same StratifiedKFold split scheme as run_cross_validation
    (same N_FOLDS, same RANDOM_STATE), so GridSearchCV's best_score_ is
    directly comparable to the baseline accuracy above it: both are 5-fold
    stratified CV accuracy on the same rows, just default forest params vs.
    the best of this grid.
    """
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    n_combinations = 1
    for values in PARAM_GRID.values():
        n_combinations *= len(values)

    search = GridSearchCV(
        build_pipeline(), PARAM_GRID, cv=cv, scoring="accuracy", n_jobs=-1
    )
    search.fit(X, y)

    print(f"=== Hyperparameter tuning: {label} ===")
    print(f"  combinations tried : {n_combinations} (x {N_FOLDS} folds = {n_combinations * N_FOLDS} fits)")
    print(f"  best params        : {search.best_params_}")
    print(f"  best CV accuracy   : {search.best_score_:.3f}")
    print(f"  baseline accuracy  : {baseline_accuracy:.3f}  (default forest params: n_estimators=300, "
          f"max_depth=None, min_samples_leaf=2, max_features='sqrt')")
    print(f"  change from tuning : {search.best_score_ - baseline_accuracy:+.3f}")
    print()


def comparison_analysis(prevalence: pd.Series, X: pd.DataFrame) -> None:
    """The retired 3-class (Low/Medium/High) analysis. Reference only.

    Not part of the submitted model and not run by default — pass
    --compare-3-class to include it. The 2-class median split in main()
    replaced this: same features, same CV scheme, but a clear accuracy jump
    (64.0% -> 81.3% before tuning) because "Medium" was never a natural
    category, just the ambiguous middle third of a continuous percentage,
    and it was consistently the hardest class to classify correctly.
    """
    print("#" * 70)
    print("# COMPARISON (not the submitted model): 3-CLASS, tertile split")
    print("#" * 70)
    print()
    y, _ = make_risk_labels(prevalence)
    pipeline = build_pipeline()
    baseline_accuracy = run_cross_validation(
        pipeline, X, y, labels=["Low", "Medium", "High"],
        confusion_matrix_figure_path=REPORT_FIGURES_DIR / "confusion_matrix_3class.png",
    )
    report_feature_importance(pipeline, X, y)
    tune_hyperparameters(X, y, "3-class", baseline_accuracy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/country_data.csv", type=Path)
    parser.add_argument(
        "--compare-3-class", action="store_true",
        help="Also run the retired 3-class analysis (comparison_analysis), for reference only.",
    )
    args = parser.parse_args()

    df = load_data(args.data)

    prevalence = df[TARGET_SOURCE_COLUMN].astype(float)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    describe_target_distribution(prevalence)

    print("#" * 70)
    print("# FINAL MODEL: 2-CLASS  (Low risk / High risk, median split)")
    print("#" * 70)
    print()
    y, _ = make_binary_risk_labels(prevalence)
    pipeline = build_pipeline()
    baseline_accuracy = run_cross_validation(
        pipeline, X, y, labels=["Low risk", "High risk"], positive_label="High risk"
    )
    report_feature_importance(pipeline, X, y)
    save_model(pipeline, MODEL_PATH, n_rows=len(X))
    generate_report_figures(pipeline, X, y, labels=["Low risk", "High risk"])
    report_saved_model_feature_importance(MODEL_PATH, top_n=10)

    print("#" * 70)
    print("# HYPERPARAMETER TUNING  (GridSearchCV, same 5-fold stratified CV)")
    print("#" * 70)
    print()
    tune_hyperparameters(X, y, "2-class", baseline_accuracy)

    if args.compare_3_class:
        comparison_analysis(prevalence, X)


if __name__ == "__main__":
    main()
