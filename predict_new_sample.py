"""Score one new water sample against the saved AMR risk model.

Loads final_amr_model.joblib (produced by amr_risk_model.py), prompts for
each feature the model was trained on, and prints a Low risk / High risk
call with a confidence score.

    python predict_new_sample.py

RESEARCH ONLY. This model was cross-validated at ~81% accuracy on 75 rows
from 15 cities in 5 countries (see amr_risk_model.py / RESULTS discussion).
It is not a validated environmental health assessment tool, and a single
sample's score should not be treated as a precise probability.

Run `python predict_new_sample.py --help` for options.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from amr_risk_model import CATEGORICAL_FEATURES, MODEL_PATH, NUMERIC_FEATURES

NOTICE = ("RESEARCH ONLY. Uncalibrated score, not a validated environmental health "
          "assessment. Do not use this to make water safety decisions.")

HIGH_RISK_LABEL = "High risk"


def prompt_numeric(feature: str) -> float:
    while True:
        raw = input(f"  {feature}: ").strip()
        try:
            return float(raw)
        except ValueError:
            print("    Not a number - try again (e.g. 18.4).")


def prompt_categorical(feature: str, known_values: list[str]) -> str:
    print(f"  {feature} - known values from training data:")
    for i, value in enumerate(known_values, start=1):
        print(f"    {i:>2}. {value}")
    while True:
        raw = input(f"  {feature} (number from the list, or type a value): ").strip()
        if not raw:
            print("    Required - try again.")
            continue
        if raw.isdigit() and 1 <= int(raw) <= len(known_values):
            return known_values[int(raw) - 1]
        if raw in known_values:
            return raw
        # handle_unknown="ignore" in the saved encoder means this won't crash,
        # but a value the model never trained on contributes zero signal for
        # this feature - worth an explicit heads-up rather than a silent no-op.
        print(f"    '{raw}' was not seen during training. The model will treat it "
              "as unknown and it won't influence the prediction for this feature.")
        confirm = input("    Use it anyway? [y/N]: ").strip().lower()
        if confirm == "y":
            return raw


def collect_sample_interactively(categorical_options: dict[str, list[str]]) -> dict[str, object]:
    print("Enter values for the new water sample.\n")
    values: dict[str, object] = {}
    for feature in NUMERIC_FEATURES:
        values[feature] = prompt_numeric(feature)
    for feature in CATEGORICAL_FEATURES:
        values[feature] = prompt_categorical(feature, categorical_options[feature])
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_PATH, type=Path)
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(
            f"No saved model at {args.model}. Run amr_risk_model.py first - it "
            "trains the final 2-class pipeline and saves it there."
        )

    print(NOTICE)
    print()

    pipeline = joblib.load(args.model)
    encoder = pipeline.named_steps["prepare"].named_transformers_["categorical"].named_steps["encode"]
    categorical_options = {
        feature: list(categories)
        for feature, categories in zip(CATEGORICAL_FEATURES, encoder.categories_)
    }

    values = collect_sample_interactively(categorical_options)
    row = pd.DataFrame([values], columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES)

    proba = pipeline.predict_proba(row)[0]
    classes = list(pipeline.named_steps["forest"].classes_)
    high_risk_score = float(proba[classes.index(HIGH_RISK_LABEL)])
    call = HIGH_RISK_LABEL if high_risk_score >= 0.5 else "Low risk"

    print()
    print(f"Prediction: {call}")
    print(f"Score (fraction of trees voting '{HIGH_RISK_LABEL}'): {high_risk_score:.3f}")
    print("This is a ranking, not a calibrated probability - 0.90 does not mean "
          "a 90% chance of high risk.")


if __name__ == "__main__":
    main()
