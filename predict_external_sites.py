"""Score external (unsampled) sites against the saved 2-class and 3-class models.

Reads data/external_sites.csv (title row 1, real header row 2, same pattern
as data/country_data.csv). Does not retrain anything and does not modify
any existing file - loads model_2class.joblib and model_3class.joblib the
same way demo_both_models.py does.

    python predict_external_sites.py
"""

import joblib
import numpy as np
import pandas as pd

from amr_risk_model import CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_data

EXTERNAL_PATH = "data/external_sites.csv"
TRAINING_PATH = "data/country_data.csv"
MODEL_2CLASS_PATH = "model_2class.joblib"
MODEL_3CLASS_PATH = "model_3class.joblib"
RESULTS_CSV_PATH = "external_predictions.csv"

PREDICTOR_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_missing_predictor_columns(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in PREDICTOR_COLUMNS if c not in df.columns]
    print(f"=== Missing predictor columns (added as NaN; median imputation fills them) ===")
    if missing:
        for c in missing:
            df[c] = np.nan
            print(f"  {c}")
    else:
        print("  none")
    print()
    return df


def report_unseen_categories(external_df: pd.DataFrame, training_df: pd.DataFrame) -> None:
    print("=== Categorical values in external_sites.csv not seen in training (exact, case-sensitive) ===")
    any_unseen = False
    for col in CATEGORICAL_FEATURES:
        if col not in external_df.columns:
            continue  # already reported as missing above; nothing to compare
        known = set(training_df[col].astype(str))
        seen_values = external_df[col].dropna().astype(str)
        unseen = sorted(set(seen_values) - known)
        if unseen:
            any_unseen = True
            print(f"  {col}:")
            for value in unseen:
                print(f"    {value!r}")
    if not any_unseen:
        print("  none")
    print()


def normalize_country(df: pd.DataFrame) -> pd.DataFrame:
    # One targeted fix: "United Kingdom" -> "UK", nothing else touched. Runs
    # after report_unseen_categories() so that report still reflects exactly
    # what is in the raw file; this only affects the copy used for prediction
    # below, not data/external_sites.csv itself.
    mask = df["Country"] == "United Kingdom"
    count = int(mask.sum())
    df.loc[mask, "Country"] = "UK"
    print("=== Normalization ===")
    print(f"  Country: 'United Kingdom' -> 'UK'  ({count} row{'s' if count != 1 else ''} changed)")
    print()
    return df


def predict_one(model: dict, row: pd.DataFrame) -> tuple[str, dict[str, float]]:
    ordered = row[model["predictor_columns"]]
    proba = model["pipeline"].predict_proba(ordered)[0]
    classes = list(model["pipeline"].named_steps["forest"].classes_)  # sklearn sorts alphabetically
    by_class = dict(zip(classes, proba))
    predicted = max(by_class, key=by_class.get)
    return predicted, by_class


def main() -> None:
    external = load_data(EXTERNAL_PATH)
    training = load_data(TRAINING_PATH)

    external = add_missing_predictor_columns(external)
    report_unseen_categories(external, training)
    external = normalize_country(external)

    model_2class = joblib.load(MODEL_2CLASS_PATH)
    model_3class = joblib.load(MODEL_3CLASS_PATH)

    results = []
    for _, site in external.iterrows():
        row = pd.DataFrame([site[PREDICTOR_COLUMNS]])

        pred_2, proba_2 = predict_one(model_2class, row)
        pred_3, proba_3 = predict_one(model_3class, row)

        print(f"--- {site['Master_Observation_ID']} ({site['City']}, {site['Country']}) ---")
        print(f"  2-class -> {pred_2}  (P[High risk] = {proba_2['High risk']:.3f})")
        print(f"  3-class -> {pred_3}  (P[Low]={proba_3['Low']:.3f}  "
              f"P[Medium]={proba_3['Medium']:.3f}  P[High]={proba_3['High']:.3f})")
        print()

        results.append({
            "Master_Observation_ID": site["Master_Observation_ID"],
            "City": site["City"],
            "Country": site["Country"],
            "2class_prediction": pred_2,
            "2class_P_High_risk": round(proba_2["High risk"], 4),
            "3class_prediction": pred_3,
            "3class_P_Low": round(proba_3["Low"], 4),
            "3class_P_Medium": round(proba_3["Medium"], 4),
            "3class_P_High": round(proba_3["High"], 4),
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_CSV_PATH, index=False)
    print(f"Saved {RESULTS_CSV_PATH} ({len(results_df)} sites)")


if __name__ == "__main__":
    main()
