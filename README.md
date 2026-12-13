# GEM-AMR

**Geospatial Environmental Modelling of Antimicrobial Resistance**

## Project summary

GEM-AMR is a Random Forest model that classifies freshwater and wastewater-affected sites as **Low risk** or **High risk** for antimicrobial resistance (AMR). It works from data that already exist for a site: water and air temperature, rainfall, population density, built-up land, distance to the nearest wastewater treatment plant and hospital, agricultural and industrial pressure, season, and location. It also uses the organism and antibiotic class you want to assess.

None of the inputs needs a water sample, a culture or sequencing. The aim is to help decide which sites to sample first, not to replace laboratory testing.

> **Research only.** The model was trained on 75 records. Its risk labels are relative to this dataset, not clinical or regulatory thresholds, and it must not be used to make decisions about water safety.

## Data

The training database, **IRIS_MasterDatabase** ([`data/country_data.csv`](data/country_data.csv)), was compiled by the authors from 15 published environmental AMR studies of river, canal, lake, reservoir and estuary water. It holds **75 records** from **15 cities in 5 countries**, with 5 records per city:

| Country | Cities |
|---|---|
| China | Beijing, Shanghai, Guangzhou |
| Germany | Berlin, Dresden / Leipzig, Frankfurt am Main |
| Nepal | Kathmandu, Pokhara, Bharatpur / Chitwan |
| Singapore | Central/Marina, Jurong/Pandan, Kranji/Western |
| UK | London, Oxford, Newcastle upon Tyne |

Each record has 45 fields covering the site, its sampling date and weather, land use, population, wastewater and hospital proximity, the organism and antibiotic tested, the resistance result, and the source study with the table or figure the value came from.

**Harmonising the outcome.** The studies reported resistance in six different units: percentage of isolates resistant (33 records), qPCR gene copies per mL (20) or per 16S rRNA gene (16), integron-to-16S ratios (2), and colony counts per mL or per 100 mL (4). Each result was converted to a single percentage, `AMR_Prevalence_Pct` (0–100), and that percentage was then turned into one risk label (see [Method](#method)). 49 records are flagged `YELLOW` in `Harmonizability_Tier`, meaning their conversion is less directly comparable, and 26 are `GREEN`.

**Reading the file.** Row 1 is a title (`IRIS_Master Database- Aarna`) and row 2 is the header, so load it with `pd.read_csv(path, header=1)`. A spreadsheet has turned some values in `Resistant_Total_Isolates` into dates (for example `May-36` means 5/36 and `10-Dec` means 10/12). `AMR_Prevalence_Pct` is not affected.

The same file is also at the repository root as [`country_data.csv`](country_data.csv). The scripts read the copy in `data/`.

## Data sources

The 15 source studies, by the ID used in the database's `Primary_Source_ID` column:

| Source ID | Country | City | Records | Sampling year | What was measured | Method |
|---|---|---|---|---|---|---|
| SRC-CHN-01 | China | Beijing | 5 | 2013 | sul1, tetA and blaTEM abundance per 16S rRNA gene | qPCR |
| SRC-CHN-02 | China | Shanghai | 5 | 2011 | sul1, sul2 and intI1 copies per mL of river water | qPCR |
| SRC-CHN-03 | China | Guangzhou | 5 | 2011 | sul1 abundance per 16S rRNA gene | qPCR |
| SRC-GER-01 | Germany | Berlin | 5 | 2017 | Cefotaxime and ciprofloxacin resistance in *E. coli*; ESBL-producing *E. coli* | Culture, with qPCR confirmation |
| SRC-GER-03 | Germany | Dresden / Leipzig; Frankfurt am Main | 10 | 2018 | Cefotaxime, ciprofloxacin, ESBL, carbapenem and multidrug resistance in *E. coli* | Culture, with qPCR for some genes |
| SRC-NEP-01 | Nepal | Kathmandu | 4 | 2023 | Ceftriaxone, ESBL and multidrug resistance in *E. coli* | Disk diffusion and PCR |
| SRC-NEP-02 | Nepal | Kathmandu | 1 | 2023 | ESBL producers in *E. coli* | Culture and PCR (blaCTX-M, blaTEM) |
| SRC-NEP-04 | Nepal | Pokhara | 5 | 2019 | Ampicillin, ciprofloxacin, cotrimoxazole and multidrug resistance in coliforms | Culture |
| SRC-NEP-05 | Nepal | Bharatpur / Chitwan | 5 | 2021 | Cefotaxime, ciprofloxacin, ESBL and multidrug resistance in *E. coli* / Enterobacteriaceae | Culture, with PCR for some genes |
| SRC-SIN-01 | Singapore | Central/Marina, Jurong/Pandan, Kranji/Western | 10 | 2017 | sul1, sul2, tetW and blaTEM copies per mL | qPCR |
| SRC-SIN-02 | Singapore | Central/Marina, Jurong/Pandan, Kranji/Western | 5 | 2017 | sul1, sul2 and intI1 copies per mL | qPCR |
| SRC-UK-01 | UK | Oxford | 4 | 2020 | Cefotaxime-resistant *E. coli* counts; sul1 per 16S rRNA gene | Culture and qPCR |
| SRC-UK-02 | UK | Oxford | 1 | 2012 | intI1 per 16S rRNA gene in river sediment | qPCR and culture |
| SRC-UK-03 | UK | Newcastle upon Tyne | 5 | 2009 | sul1, tetW, blaTEM and intI1 per 16S rRNA gene | qPCR |
| SRC-UK-04 | UK | London | 5 | 2018 | Cefotaxime, ciprofloxacin, ESBL and multidrug resistance in *E. coli* | Culture, with blaCTX-M confirmation |

The `Exact_Source_Section` column gives the table, figure or section of the study that each value came from.

### Citations

These citations have been checked against the DOI record for each paper.

**China**

- **SRC-CHN-02**: Jiang L, Hu X, Xu T, Zhang H, Sheng D, Yin D (2013). Prevalence of antibiotic resistance genes and their relationship with antibiotics in the Huangpu River and the drinking water sources, Shanghai, China. *Science of The Total Environment*, 458–460, 267–272. https://doi.org/10.1016/j.scitotenv.2013.04.038

**UK**

- **SRC-UK-01**: Read DS, Gweon HS, Bowes MJ, Anjum MF, Crook DW, Chau KK, Shaw LP, Hubbard A, AbuOun M, Tipper HJ, Hoosdally SJ, Bailey MJ, Walker AS, Stoesser N (2024). Dissemination and persistence of antimicrobial resistance (AMR) along the wastewater-river continuum. *Water Research*, 264, 122204. https://doi.org/10.1016/j.watres.2024.122204
- **SRC-UK-02**: Amos GCA, Gozzard E, Carter CE, Mead A, Bowes MJ, Hawkey PM, Zhang L, Singer AC, Gaze WH, Wellington EMH (2015). Validated predictive modelling of the environmental resistome. *The ISME Journal*, 9(6), 1467–1476. https://doi.org/10.1038/ismej.2014.237

**Citations still to be added:** SRC-CHN-01, SRC-CHN-03, SRC-GER-01, SRC-GER-03, SRC-NEP-01, SRC-NEP-02, SRC-NEP-04, SRC-NEP-05, SRC-SIN-01, SRC-SIN-02, SRC-UK-03 and SRC-UK-04.

### External data

The weather, land-use, population and infrastructure predictors were derived from public datasets, not from the source studies:

- **Weather** (air temperature, sampling-day and previous 7-day precipitation, wind): ERA5-Land reanalysis, retrieved through the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api). Copernicus Climate Change Service (2019). *ERA5-Land hourly data from 1950 to present.* Copernicus Climate Change Service (C3S) Climate Data Store. https://doi.org/10.24381/cds.e2161bac
- **Population, land use, hydrology and infrastructure** (population density, built-up land, river basins, hospital counts, distance to wastewater treatment plants): the [Global Human Settlement Layer](https://ghsl.jrc.ec.europa.eu/) (GHSL R2023A, European Commission Joint Research Centre), Copernicus Global Land Cover (CGLS-LC100, 100 m), [HydroSHEDS / HydroBASINS](https://www.hydrosheds.org/), and hospital locations from [OpenStreetMap](https://www.openstreetmap.org/).

## Method

**Predictors.** 16 of the 45 columns are used:

- **9 numeric:** `Water_Temperature_C`, `Daily_Mean_Air_Temperature_C`, `Precipitation_Sampling_Day_mm`, `Precipitation_Prev_7d_mm`, `Population_Density_people_km2`, `Land_Use_Builtup_Pct`, `Distance_To_Nearest_WWTP_km`, `Hospital_Proximity_Nearest_km`, `Hospital_Density_5km_Buffer`
- **7 categorical:** `Country`, `City`, `Organism_Tested`, `Antibiotic_Class`, `Season`, `Agricultural_Pressure`, `Industrial_Pressure`

The other columns are left out. They are identifiers, coordinates, dates, wind, free text, source tracking, and every column describing how the outcome was measured (method, units, isolate counts). Leaving those out stops the model from reading the answer from how it was recorded.

**Targets.** Two versions of the label are built from `AMR_Prevalence_Pct`, with cut-offs taken from this dataset:

| Model | Classes | Cut-offs | Records per class |
|---|---|---|---|
| **2-class (final model)** | Low risk / High risk | Median, 66.7% | 39 / 36 |
| 3-class (comparison) | Low / Medium / High | Tertiles, 41.1% and 83.3% | 25 / 29 / 21 |

**Model.** A scikit-learn pipeline fills any missing numeric values with the median and missing categories with a placeholder. It then one-hot encodes the categorical columns (categories not seen in training are ignored) and fits a Random Forest. The forest has 300 trees, at least 2 samples per leaf, `class_weight="balanced_subsample"` and `random_state=42`. Both the 2-class and 3-class models use the same pipeline and predictors.

**Validation.** There are too few records for a separate test set, so every figure below comes from one of three resampling schemes:

1. **Stratified 5-fold cross-validation**, shuffled with seed 42.
2. **Leave-one-city-out:** train on 14 cities and predict the 15th, for each city in turn.
3. **Leave-one-country-out:** train on 4 countries and predict the 5th, for each country in turn. This is the strictest test, because both the country and all its cities are unseen.

A grid search over 108 hyperparameter combinations was also run, but the reported results use the untuned settings above.

## Results

| Validation | 2-class accuracy | 2-class macro-F1 | 2-class ROC-AUC | 3-class accuracy |
|---|---|---|---|---|
| Stratified 5-fold CV | **81.3%** (± 5.0) | 0.812 | 0.914 | 64.0% (± 9.0) |
| Leave-one-city-out | 82.7% | 0.827 | 0.833 | 61.3% |
| Leave-one-country-out | **70.7%** | 0.700 | 0.804 | 46.7% |
| Chance (largest class) | 52.0% | | | 38.7% |

- In cross-validation, the 2-class model labelled 61 of 75 records correctly. For High risk, precision was 0.824 and recall 0.778.
- **Leave-one-country-out is the most realistic estimate for a new place.** Leave-one-city-out is not lower than cross-validation because the other two cities from the same country stay in training, so the model still knows the country.
- Accuracy for each withheld country (2-class): UK 80.0%, Germany 73.3%, and China, Nepal and Singapore 66.7% each. With countries withheld, 15 of 36 High-risk records were labelled Low risk.
- The 3-class model is weaker. Most of its errors involve the Medium class, and its leave-one-country-out accuracy is close to chance. That is why the 2-class model is the final one.
- Grouped feature importances, from the saved 2-class model: water temperature 0.122, organism tested 0.120, antibiotic class 0.104, previous 7-day rainfall 0.100, country 0.092. These show what the model relied on, not what causes resistance.
- Tuning raised 2-class CV accuracy to 84.0%. That number was chosen using the same folds it was measured on, so it is likely optimistic and is not reported as the result.

![2-class confusion matrix](report_figures/confusion_matrix.png)

### Predictions for six unsampled sites

The saved models were applied to six sites outside the training data ([`Unsampled Locations Dataset.xlsx`](Unsampled%20Locations%20Dataset.xlsx)). Each site was assessed for 3rd-generation cephalosporin resistance in *E. coli*:

| Site | 2-class | P(High risk) | 3-class |
|---|---|---|---|
| Aji River, Rajkot, India | Low risk | 0.42 | Low |
| Bengaluru, India | Low risk | 0.31 | Medium |
| Salford (Greater Manchester), UK | Low risk | 0.10 | Low |
| Chicago, United States | Low risk | 0.38 | Low |
| Munich, Germany | Low risk | 0.20 | Low |
| Singapore (Central Water Catchment) | Low risk | 0.46 | Low |

**These are predictions only and have not been checked in the field.** Three predictors were not available for these sites: daily mean air temperature, built-up land and hospital density. They were filled with the training median. India and the United States, and all six cities, are outside the training data, so the model has no country or city information for most of them.

## Limitations

- **Small dataset.** 75 records from 15 cities in 5 countries give wide uncertainty around every number above. For example, the 95% interval for the leave-one-country-out accuracy is about 60–80%.
- **Risk is relative.** "High risk" means above this dataset's median of 66.7%. It is not a clinical or regulatory threshold.
- **Mixed measurements.** Culture-based resistance rates and qPCR gene abundances were converted onto one percentage scale. Differences in method and breakpoints add noise, and 49 of 75 records are rated less comparable (`YELLOW`).
- **Location predictors.** `Country` and `City` are inputs, so the model can partly recognise places rather than learn from their environment. This is why accuracy falls from 81.3% to 70.7% when whole countries are withheld.
- **Measurement context.** `Organism_Tested` and `Antibiotic_Class` are among the strongest predictors, so a prediction depends on which organism and antibiotic class you ask about.
- **No field validation.** The predictions for the six unsampled sites have not been compared with measured resistance.
- **Not a calibrated probability.** The score is the share of trees voting High risk. A score of 0.9 does not mean a 90% chance.

## Repository contents

| Path | What it is |
|---|---|
| `data/country_data.csv` | IRIS_MasterDatabase, the training data (75 records, 45 fields). Read by every script. |
| `country_data.csv` | Identical copy of the training database. |
| `Unsampled Locations Dataset.xlsx` | Inputs for the six unsampled sites (sheet `MODEL_INPUT`). |
| `amr_risk_model.py` | Main analysis: cross-validation, feature importance, tuning and figures. Saves the final 2-class model. `--compare-3-class` adds the 3-class comparison. |
| `train_both_models.py` | Trains and saves the 2-class and 3-class models with their thresholds and predictor list. |
| `leave_one_city_out.py` | Leave-one-city-out validation for both models. |
| `leave_one_country_out.py` | Leave-one-country-out validation for both models. |
| `predict_new_sample.py` | Asks for one site's 16 inputs and prints a Low / High risk prediction. |
| `demo_both_models.py` | Scores three hypothetical sites (rural, mid-density, dense urban). |
| `predict_external_sites.py` | Scores the six unsampled sites. |
| `final_amr_model.joblib` | The final 2-class model (fitted pipeline). |
| `model_2class.joblib`, `model_3class.joblib` | 2-class and 3-class models, each saved with its thresholds, predictor columns and labels. |
| `demo_results.csv` | Output of `demo_both_models.py`. |
| `external_predictions.csv` | Output of `predict_external_sites.py`, the final predictions above. |
| `external_predictions_first_run.csv` | An earlier run before "United Kingdom" was matched to the training label "UK". Only the Salford scores differ. |
| `report_figures/` | Confusion matrices, feature importance, per-fold and per-city accuracy charts. |
| `requirements.txt` | Python package versions. |

## How to run

Requires Python 3.11 or newer. Run every command from the repository folder.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Reproduce the results.** These scripts rewrite the saved models, `report_figures/` and the result CSVs with the same values, because the random seed is fixed.

```bash
python amr_risk_model.py                     # 2-class CV, importance, tuning, figures; saves final_amr_model.joblib
python amr_risk_model.py --compare-3-class   # also runs the 3-class comparison
python train_both_models.py                  # saves model_2class.joblib and model_3class.joblib
python leave_one_city_out.py                 # writes predictions_loco_2class.csv / _3class.csv
python leave_one_country_out.py              # writes predictions_loco_country_2class.csv / _3class.csv
```

**Make predictions.** These use the saved models.

```bash
python predict_new_sample.py      # interactive: enter one site's values
python demo_both_models.py        # three hypothetical sites -> demo_results.csv
python predict_external_sites.py  # six unsampled sites -> external_predictions.csv
```

`predict_external_sites.py` reads `data/external_sites.csv`, which is not in the repository. To create it, open `Unsampled Locations Dataset.xlsx` and save the `MODEL_INPUT` sheet as CSV to `data/external_sites.csv`. Keep the title in row 1 and the column names in row 2.

## Context

GEM-AMR was built for the **IRIS National Fair 2026** and entered in the **Conrad Challenge**.

## Credits

- **Ariana Das** and **Aarna Arora**: design, data compilation, modelling and analysis
- **Dr. Shobhit Saxena**: guidance

Code was developed with assistance from Claude Code (AI). Study design, data compilation, model evaluation and interpretation were done by the authors.

## License

Released under the [MIT License](LICENSE). The published studies and external datasets listed in [Data sources](#data-sources) remain under their own terms. Cite the original sources when using values taken from them.
