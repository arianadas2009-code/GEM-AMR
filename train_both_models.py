"""Train and save standalone 2-class and 3-class AMR risk models.

A separate script from amr_risk_model.py - it does not modify that file,
only imports from it, so "same 16 predictors / same preprocessing pipeline /
same thresholds" is enforced by sharing the actual code (NUMERIC_FEATURES,
CATEGORICAL_FEATURES, build_pipeline, make_binary_risk_labels, make_risk_labels)
rather than by copying it and risking drift.

Produces two self-contained files:
  model_2class.joblib  - Low risk / High risk, median split of AMR_Prevalence_Pct
  model_3class.joblib  - Low / Medium / High, tertile split

Each file holds a dict: {"pipeline", "thresholds", "predictor_columns", "labels"}
- not just the bare pipeline amr_risk_model.py's final_amr_model.joblib holds -
so a prediction script can read the thresholds and column list back out
without needing to re-derive them.

    python train_both_models.py
"""

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

from amr_risk_model import (
    CATEGORICAL_FEATURES,
    N_FOLDS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_SOURCE_COLUMN,
    build_pipeline,
    load_data,
    make_binary_risk_labels,
    make_risk_labels,
)

DATA_PATH = "data/country_data.csv"
PREDICTOR_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def cross_validated_accuracy(X, y) -> np.ndarray:
    # Same StratifiedKFold settings (N_FOLDS, RANDOM_STATE) and the same
    # build_pipeline() amr_risk_model.py's own run_cross_validation uses -
    # a fresh, unfit pipeline instance, so this CV run is independent of
    # (and doesn't disturb) the one fit on all rows below for saving.
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_score(build_pipeline(), X, y, cv=cv, scoring="accuracy")


def train_and_save(X, y, thresholds: dict, labels: list[str], path: str) -> None:
    scores = cross_validated_accuracy(X, y)
    print(f"5-fold stratified CV accuracy: per fold {np.round(scores, 3).tolist()}, "
          f"mean = {scores.mean():.3f}  (+/- {scores.std():.3f})")
    print()

    pipeline = build_pipeline()
    pipeline.fit(X, y)

    joblib.dump({
        "pipeline": pipeline,
        "thresholds": thresholds,
        "predictor_columns": PREDICTOR_COLUMNS,
        "labels": labels,
    }, path)
    print(f"Saved {path} (pipeline fit on all {len(X)} rows; "
          "also holds thresholds and predictor_columns for a prediction script to read back).")
    print()


def main() -> None:
    df = load_data(DATA_PATH)
    prevalence = df[TARGET_SOURCE_COLUMN].astype(float)
    X = df[PREDICTOR_COLUMNS]

    print("#" * 70)
    print("# 2-CLASS MODEL  (Low risk / High risk, median split)")
    print("#" * 70)
    print()
    y2, edges2 = make_binary_risk_labels(prevalence)  # prints threshold + class counts
    train_and_save(
        X, y2,
        thresholds={"median": round(float(edges2[1]), 1)},
        labels=["Low risk", "High risk"],
        path="model_2class.joblib",
    )

    print("#" * 70)
    print("# 3-CLASS MODEL  (Low / Medium / High, tertile split)")
    print("#" * 70)
    print()
    y3, edges3 = make_risk_labels(prevalence)  # prints thresholds + class counts
    train_and_save(
        X, y3,
        thresholds={"tertile_1": round(float(edges3[1]), 1), "tertile_2": round(float(edges3[2]), 1)},
        labels=["Low", "Medium", "High"],
        path="model_3class.joblib",
    )


if __name__ == "__main__":
    main()
