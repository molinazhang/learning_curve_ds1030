# Results

Outputs of `src/07_repeated_pipeline_extended_grid_search.ipynb` (five random states, 0 to 4) and `src/08_interpretability.ipynb`.

| File | Contents |
| --- | --- |
| `07_cv_fold_scores.csv` | one row per random state, model, hyperparameter candidate and fold: RMSE, MAE (percentage points) and, for XGBoost, the number of trees from early stopping (5,375 rows) |
| `07_cv_best_per_model.csv` | the best candidate of each model family per random state, with mean and SD of the fold RMSE and its parameters (30 rows) |
| `07_test_scores.csv` | per random state: the selected model, its CV and test RMSE, MAE and R², and the same for the training-mean baseline |
| `07_test_scores_summary.csv` | mean and SD of those scores across the five random states |
| `07_test_predictions.csv` | every test school of every random state: row index into `data/ap_clean_2021.csv`, true rate, prediction, baseline prediction |
| `07_best_model_seed0..4.joblib` | the selected pipeline (preprocessing + XGBoost) refit on the development set of each random state; 48 to 79 MB each |
| `08_feature_importance.csv` | permutation importance and mean absolute SHAP value per feature with ranks, random state 0 |
