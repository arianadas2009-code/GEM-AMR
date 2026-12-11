"""Run three hypothetical sites through the saved 2-class and 3-class models.

Loads model_2class.joblib and model_3class.joblib (produced by
train_both_models.py - dicts holding "pipeline", "thresholds",
"predictor_columns", "labels"). Does not modify any existing file.

Three scenarios, varying only the environmental variables - everything else
(Country, City, Organism_Tested, Antibiotic_Class, Season) is held identical
across all three so the comparison isolates the effect of the environment:

  A "Rural, low pressure"       - ~p10 density/land-use/hospitals/precip,
                                   far from WWTP and hospital, lowest pressures
  B "Mid-density town"          - median of every numeric variable, medium pressures
  C "Dense urban, high pressure"- ~p90 density/land-use/hospitals/precip,
                                   close to WWTP and hospital, highest pressures

Every numeric value is a real percentile/median computed fresh from
data/country_data.csv at run time (p10/median/p90), not invented. Two
choices were not fully specified by the request and are disclosed rather
than silently picked:
  - Country: all 5 countries have exactly 15 rows each in the training
    data - a genuine tie, no real "most common" exists. UK was picked
    arbitrarily as a neutral default; it is not more representative than
    the other 4.
  - Agricultural_Pressure / Industrial_Pressure "lowest/medium/highest":
    read as the clean bare Low/Medium/High labels (all three exist as
    real category values for both columns), not the single most extreme
    string in the raw data (e.g. Industrial_Pressure also has a "Very
    High" category, but only 1 row out of 75 carries it - an outlier,
    not a usable tier for a clean three-way comparison).

    python demo_both_models.py
"""

import joblib
import pandas as pd

from amr_risk_model import TARGET_SOURCE_COLUMN, load_data

DATA_PATH = "data/country_data.csv"
MODEL_2CLASS_PATH = "model_2class.joblib"
MODEL_3CLASS_PATH = "model_3class.joblib"
RESULTS_CSV_PATH = "demo_results.csv"

FIXED_COUNTRY = "UK"  # arbitrary pick among a genuine 5-way tie - see module docstring
FIXED_CITY = "Demo site"  # intentionally unseen category (handle_unknown="ignore")
NOTICE = "Illustrative hypothetical sites - not validation."


def compute_scenarios(df: pd.DataFrame) -> dict[str, dict]:
    def p(col: str, q: float) -> float:
        return float(df[col].quantile(q))

    def med(col: str) -> float:
        return float(df[col].median())

    water_temp = med("Water_Temperature_C")
    air_temp = med("Daily_Mean_Air_Temperature_C")
    organism = df["Organism_Tested"].mode().iloc[0]
    antibiotic = df["Antibiotic_Class"].mode().iloc[0]
    season = df["Season"].mode().iloc[0]

    shared = {
        "Water_Temperature_C": water_temp,
        "Daily_Mean_Air_Temperature_C": air_temp,
        "Country": FIXED_COUNTRY,
        "City": FIXED_CITY,
        "Organism_Tested": organism,
        "Antibiotic_Class": antibiotic,
        "Season": season,
    }

    scenarios = {
        "A: Rural, low pressure": {
            **shared,
            "Population_Density_people_km2": p("Population_Density_people_km2", 0.10),
            "Land_Use_Builtup_Pct": p("Land_Use_Builtup_Pct", 0.10),
            "Hospital_Density_5km_Buffer": p("Hospital_Density_5km_Buffer", 0.10),
            "Precipitation_Sampling_Day_mm": p("Precipitation_Sampling_Day_mm", 0.10),
            "Precipitation_Prev_7d_mm": p("Precipitation_Prev_7d_mm", 0.10),
            "Distance_To_Nearest_WWTP_km": p("Distance_To_Nearest_WWTP_km", 0.90),  # far
            "Hospital_Proximity_Nearest_km": p("Hospital_Proximity_Nearest_km", 0.90),  # far
            "Agricultural_Pressure": "Low",
            "Industrial_Pressure": "Low",
        },
        "B: Mid-density town": {
            **shared,
            "Population_Density_people_km2": med("Population_Density_people_km2"),
            "Land_Use_Builtup_Pct": med("Land_Use_Builtup_Pct"),
            "Hospital_Density_5km_Buffer": med("Hospital_Density_5km_Buffer"),
            "Precipitation_Sampling_Day_mm": med("Precipitation_Sampling_Day_mm"),
            "Precipitation_Prev_7d_mm": med("Precipitation_Prev_7d_mm"),
            "Distance_To_Nearest_WWTP_km": med("Distance_To_Nearest_WWTP_km"),
            "Hospital_Proximity_Nearest_km": med("Hospital_Proximity_Nearest_km"),
            "Agricultural_Pressure": "Medium",
            "Industrial_Pressure": "Medium",
        },
        "C: Dense urban, high pressure": {
            **shared,
            "Population_Density_people_km2": p("Population_Density_people_km2", 0.90),
            "Land_Use_Builtup_Pct": p("Land_Use_Builtup_Pct", 0.90),
            "Hospital_Density_5km_Buffer": p("Hospital_Density_5km_Buffer", 0.90),
            "Precipitation_Sampling_Day_mm": p("Precipitation_Sampling_Day_mm", 0.90),
            "Precipitation_Prev_7d_mm": p("Precipitation_Prev_7d_mm", 0.90),
            "Distance_To_Nearest_WWTP_km": p("Distance_To_Nearest_WWTP_km", 0.10),  # close
            "Hospital_Proximity_Nearest_km": p("Hospital_Proximity_Nearest_km", 0.10),  # close
            "Agricultural_Pressure": "High",
            "Industrial_Pressure": "High",
        },
    }
    return scenarios


def text_bar(value: float, width: int = 20) -> str:
    filled = round(value * width)
    return "[" + "#" * filled + "." * (width - filled) + "]"


def predict_one(model: dict, row: dict) -> tuple[str, dict[str, float]]:
    ordered = pd.DataFrame([row])[model["predictor_columns"]]
    proba = model["pipeline"].predict_proba(ordered)[0]
    classes = list(model["pipeline"].named_steps["forest"].classes_)
    by_class = dict(zip(classes, proba))
    predicted = max(by_class, key=by_class.get)
    return predicted, by_class


def main() -> None:
    df = load_data(DATA_PATH)
    scenarios = compute_scenarios(df)

    model_2class = joblib.load(MODEL_2CLASS_PATH)
    model_3class = joblib.load(MODEL_3CLASS_PATH)

    summary_rows = []

    for name, row in scenarios.items():
        print("=" * 70)
        print(name)
        print("=" * 70)
        print("Inputs:")
        for col in model_2class["predictor_columns"]:
            value = row[col]
            if isinstance(value, float):
                print(f"  {col:<32s} {value:.2f}")
            else:
                print(f"  {col:<32s} {value}")
        print()

        pred_2, proba_2 = predict_one(model_2class, row)
        print(f"2-class model -> {pred_2}  (probability {proba_2[pred_2]:.3f})")
        for label in model_2class["labels"]:
            print(f"  {label:<10s} {text_bar(proba_2[label])} {proba_2[label]:.3f}")
        print()

        pred_3, proba_3 = predict_one(model_3class, row)
        print(f"3-class model -> {pred_3}  (probability {proba_3[pred_3]:.3f})")
        for label in model_3class["labels"]:
            print(f"  {label:<10s} {text_bar(proba_3[label])} {proba_3[label]:.3f}")
        print()

        summary_rows.append({
            "scenario": name,
            "2class_prediction": pred_2,
            "2class_P_Low_risk": round(proba_2.get("Low risk", float("nan")), 4),
            "2class_P_High_risk": round(proba_2.get("High risk", float("nan")), 4),
            "3class_prediction": pred_3,
            "3class_P_Low": round(proba_3.get("Low", float("nan")), 4),
            "3class_P_Medium": round(proba_3.get("Medium", float("nan")), 4),
            "3class_P_High": round(proba_3.get("High", float("nan")), 4),
        })

    print(NOTICE)
    print()

    summary = pd.DataFrame(summary_rows)
    print("=== Summary: three scenarios side by side ===")
    print(summary.to_string(index=False))
    print()

    summary.to_csv(RESULTS_CSV_PATH, index=False)
    print(f"Saved {RESULTS_CSV_PATH}")


if __name__ == "__main__":
    main()
