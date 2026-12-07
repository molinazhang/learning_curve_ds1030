# Predicting AP Participation in U.S. Public High Schools

Team Learning Curve — DATA1030: Hands-on Data Science, Brown University

**Team members:** Seungyeon Jung, Nfamara Dabo, Jiajin Zhang, and Xueyi Huang.

## Project overview

Research Question: How well can school socioeconomic, geographic, and organizational characteristics predict Advanced Placement (AP) participation in U.S. public high schools, and which characteristics are most predictive?

Method Overview: We combine school-level enrollment and directory data to study differences in AP participation. Predictors include free or reduced-price lunch eligibility as a socioeconomic proxy, school size, student–teacher ratio, location, and charter, magnet, and Title I status. The project aims to identify patterns associated with low participation and supports further investigation of barriers to advanced coursework. 

## Data and target

We collect 2021 data through the [Urban Institute Education Data Portal API](https://educationdata.urban.org/):

- **Civil Rights Data Collection (CRDC):** school-level AP enrollment
- **Common Core of Data (CCD) school directory:** school characteristics, location, enrollment, staffing, and lunch eligibility
- **CCD enrollment by grade:** enrollment in grades 9–12, aggregated to construct the participation-rate denominator
  
The cleaned dataset contains **19,416 schools and 20 columns**. The sample includes regular public schools offering grade 12 in the 50 states, Washington, DC, and Puerto Rico; fully virtual schools are excluded.

We define the target as the AP participation rate: AP enrollment divided by enrollment in grades 9–12, modeled for every school in the sample, including the third of schools with no AP enrollment.

Run `src/01_data_collection.ipynb` to download the raw files, then `src/02_data_cleaning.ipynb` to create `data/ap_clean_2021.csv`. API access requires an internet connection, and a future download may reflect revisions to the source data. `data/data_description.txt` describes every column.

## Analysis workflow

1. `01_data_collection.ipynb` downloads the three 2021 tables from the Urban Institute API to `data/`.
2. `02_data_cleaning.ipynb` builds `data/ap_clean_2021.csv`: 19,416 regular public high schools, the target and 13 predictors.
3. `03_exploratory_data_analysis.ipynb` saves the EDA figures.
4. `04_data_preprocessing.ipynb` defines the feature types and the district-grouped split and saves `data/processed/04_preprocessing.joblib`, which notebooks 05 to 08 load.
5. `05_missing_value_strategies.ipynb` compares native XGBoost handling, iterative imputation and the reduced-features method on one grouped validation split.
6. `06_model_tuning.ipynb` is the first single-split comparison of the model families; notebook 07 supersedes it.
7. `07_repeated_pipeline_extended_grid_search.ipynb` runs the full pipeline for five random states and writes `results/07_*` and the model figures. `07_repeated_pipeline.ipynb` is the original version of the same code (no outputs); it was first run with a smaller hyperparameter grid, but both notebooks import the grids from `src/pipeline_utils.py`, which now holds the extended grid.
8. `08_interpretability.ipynb` explains the random-state-0 model: permutation importance, mean |SHAP| and one school's waterfall.

## Target and pipeline

The target is the AP participation rate: AP enrollment divided by grade 9 to 12 enrollment, for every school (a third of schools have no AP enrollment, so the target is zero-inflated). Thirteen predictors describe size, staffing, poverty, location and school type. Schools are split by district (LEAID) so that the test set contains districts never seen in training: GroupShuffleSplit 80/20, then 5-fold GroupKFold on the development set. Preprocessing (log1p and standard scaling, one-hot and ordinal encoding) is fitted on the training folds only. Five model families are tuned against a training-mean baseline with RMSE as the metric; XGBoost uses early stopping. The whole pipeline is repeated for random states 0 to 4.

## Results

Mean ± standard deviation across the five random states.

| Model | CV RMSE |
| --- | --- |
| XGBoost | 0.1207 ± 0.0021 |
| Random forest | 0.1223 ± 0.0021 |
| KNN | 0.1249 ± 0.0018 |
| Ridge | 0.1284 ± 0.0024 |
| ElasticNet | 0.1285 ± 0.0024 |
| Baseline (training mean) | 0.1561 ± 0.0019 |

XGBoost (max_depth 30, reg_lambda 1000, learning rate 0.03, 713 to 1,103 trees chosen by early stopping) is the best model in every random state. On the held-out districts its test RMSE is 0.121 ± 0.007 against a baseline of 0.157 ± 0.007, a 23% reduction that holds in all five splits (improvement 0.032 to 0.040). MAE drops from 12.0 to 7.8 percentage points and R² is 0.40 ± 0.03. The test score matches the CV score, so no over-fitting to the validation folds. Weak spots: the model predicts below 5% for most schools with no AP but cannot separate them from low-participation schools, and it under-predicts the 3% of schools with participation above 50%.

Permutation importance and mean |SHAP| agree on the top features: enrollment, share of students eligible for free or reduced-price lunch, locale, number of teachers and state. Larger, lower-poverty, urban or suburban schools get higher predictions; charter and magnet status and the student-teacher ratio matter least. See `figures/` and `results/08_feature_importance.csv`.

## Outlook

- A two-stage model (does the school offer AP; if so, how high is the rate) to handle the zero-inflated target.
- SHAP dependence plots to show the direction and shape of each feature's effect, not only its size.
- More data: state and district policy and funding, AP course offerings, and more years than 2021.

## Reproducibility

- Create the environment from `environment.yml` (Python 3.14.6; versions below). Notebook 08 needs `shap`.
- Run the notebooks in order from `src/`. Notebook 01 needs internet access and a later download may differ if the source data are revised. Notebook 07 takes about three to four hours on a laptop for five random states and the full grid; notebook 08 needs `results/07_best_model_seed0.joblib`, `results/07_test_predictions.csv` and `results/07_test_scores.csv` and asserts that they match.
- Random states 0 to 4 are fixed in the code. Re-running reproduced the fold scores to 1e-14 and the figures byte for byte.
- `data/` is tracked: the three raw CSVs downloaded by notebook 01, `ap_clean_2021.csv` from notebook 02 and `processed/04_preprocessing.joblib` from notebook 04 (about 55 MB in total). These are the exact files the results were computed from, so notebooks 05 to 08 can run without re-downloading. Re-running notebooks 01, 02 and 04 on 2026-12-07 reproduced all five files byte for byte.

## Python and package versions
| Component | Version |
| --- | --- |
| Python | 3.14.6 |
| pandas | 3.0.3 |
| NumPy | 2.4.6 |
| requests | 2.34.2 |
| Matplotlib | 3.11.0 |
| seaborn | 0.13.2 |
| JupyterLab | 4.6.3 |
| ipykernel | 7.3.0 |
| scikit-learn | 1.9.0 |
| XGBoost | 3.2.0 |
| SHAP | 0.52.0 |
| joblib | 1.6.0 |

## Run locally

Install Conda, clone this repository, and run:

```bash
git clone https://github.com/molinazhang/learning_curve_ds1030.git
cd learning_curve_ds1030
conda env create -f environment.yml
conda activate learning-curve-ds1030
python -m ipykernel install --user --name learning-curve-ds1030 --display-name "Python (learning-curve-ds1030)"
mkdir -p data/processed figures results report
cd src
python -m jupyterlab
```

Select the **Python (learning-curve-ds1030)** kernel when Jupyter asks; the notebooks were saved under other kernel names. Run all cells of the notebooks in the order of the analysis workflow above, `01` to `08`. Notebooks `05` and `06` are comparisons that the final results do not depend on. Use `src/` as the working directory because the notebooks refer to `../data/`, `../figures/` and `../results/`.

Expected outputs: the three raw CSVs, `ap_clean_2021.csv` and `processed/04_preprocessing.joblib` in `data/` (already in the repo); the figures listed in `figures/README.md`; and the CSVs and five saved models listed in `results/README.md`.

## Repository organization

```text
learning_curve_ds1030/
├── data/                 # Raw CSVs, cleaned CSV, preprocessing joblib and data_description.txt
├── figures/              # EDA, tuning, evaluation and interpretability figures (see figures/README.md)
├── results/              # CV and test scores, predictions, feature importance and the five saved models (see results/README.md)
├── report/               # Midterm report PDF and final presentation slides
├── src/                  # Notebooks 01 to 08 and the two helper modules
├── .gitignore
├── environment.yml
├── LICENSE
└── README.md
```

## License

Project code is available under the [MIT License](LICENSE).
