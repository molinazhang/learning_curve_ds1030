"""Repeated, leakage-safe modeling pipeline (notebook 07).

One call of ``run_pipeline(seed)`` performs the WHOLE pipeline for one random state:

  1. district-grouped dev/test split           (GroupShuffleSplit, random_state=seed)
  2. 5-fold district-grouped CV on dev          (GroupKFold, shuffle, random_state=seed)
     - preprocessors fit on the training fold only
     - XGBoost: early stopping on an inner district split of the training fold
  3. pick the model + hyperparameters with the lowest mean CV RMSE
  4. refit that pipeline on all of dev, score it once on the test districts
  5. score a training-mean baseline on the same test districts

Repeating it over several seeds measures uncertainty from splitting, from
non-deterministic models (RF, XGBoost) and from the random-forest imputer.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ParameterGrid
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

import preprocessing_utils as pp


def get_models(seed):
    """name -> (estimator, preprocessing strategy, hyperparameter grid).

    Grids follow the DATA1030 lectures and PS8 (see analysis notes):
      Ridge, ElasticNet  alpha log-spaced, l1_ratio linear (lecture 9); values as in PS8
      Random forest      max_depth 1..30 and unlimited, max_features 0.1..0.9 (lecture 15 table)
                         + min_samples_leaf
      XGBoost            max_depth 1..30 (lecture 15); reg_lambda log-spaced 0.01..100000
                         (lecture 15 range 0.01..100, extended until the CV curve turns back up,
                         lecture 9); learning_rate fixed at 0.03 and number of trees chosen by
                         early stopping, not tuned (lecture 19)
      KNN                n_neighbors and weights as in PS8
    """
    return {
        "Training mean": (DummyRegressor(strategy="mean"), "native", {}),
        "Ridge": (Ridge(), "imputed", {"alpha": np.logspace(-3, 3, 13)}),
        "ElasticNet": (ElasticNet(max_iter=10000), "imputed",
                       {"alpha": np.logspace(-3, 2, 11), "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]}),
        "Random forest": (RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1),
                          "native", {"max_depth": [1, 3, 5, 10, 30, None],
                                     "max_features": [0.1, 0.3, 0.5, 0.7, 0.9],
                                     "min_samples_leaf": [1, 5, 20]}),
        "XGBoost": (XGBRegressor(n_estimators=3000, learning_rate=0.03, subsample=0.7,
                                 colsample_bytree=0.7, eval_metric="rmse", random_state=seed, n_jobs=-1),
                    "native", {"max_depth": [1, 3, 5, 10, 30],
                               "reg_lambda": list(np.logspace(-2, 5, 8))}),
        "KNN": (KNeighborsRegressor(), "imputed",
                {"n_neighbors": [1, 3, 5, 10, 20, 30, 50, 100], "weights": ["uniform", "distance"]}),
    }


def make_prep(strategy, columns, seed):
    """Unfitted preprocessor. 'native' keeps continuous NaNs, 'imputed' adds the RF imputer."""
    if strategy == "imputed":
        return pp.build_imputation_preprocessor(*columns, seed=seed,
                                                n_estimators=10, max_iter=12)
    return pp.build_preprocessor(*columns)


def tune(X_dev, y_dev, groups_dev, columns, seed, n_folds=5, verbose=True):
    """Grouped CV over every model and grid point. Returns one row per (model, candidate, fold)."""
    models = get_models(seed)
    cv = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    scores = []
    for fold, (train, valid) in enumerate(cv.split(X_dev, groups=groups_dev), start=1):
        X_train, y_train = X_dev.iloc[train], y_dev.iloc[train]
        X_valid, y_valid = X_dev.iloc[valid], y_dev.iloc[valid]
        assert set(groups_dev.iloc[train]).isdisjoint(groups_dev.iloc[valid])

        # fit each preprocessor once per fold on the training schools only
        matrices = {}
        for strategy in ["native", "imputed"]:
            prep = make_prep(strategy, columns, seed)
            matrices[strategy] = (prep.fit_transform(X_train), prep.transform(X_valid))

        # inner district split of the training fold for XGBoost early stopping
        inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        grow, stop = next(inner.split(X_train, groups=groups_dev.iloc[train]))
        inner_prep = make_prep("native", columns, seed)
        X_grow = inner_prep.fit_transform(X_train.iloc[grow])
        X_stop = inner_prep.transform(X_train.iloc[stop])

        for name, (estimator, strategy, grid) in models.items():
            train_matrix, valid_matrix = matrices[strategy]
            for candidate, params in enumerate(ParameterGrid(grid)):
                model = clone(estimator).set_params(**params)
                trees = None
                if name == "XGBoost":
                    trial = clone(model).set_params(early_stopping_rounds=20)
                    trial.fit(X_grow, y_train.iloc[grow],
                              eval_set=[(X_stop, y_train.iloc[stop])], verbose=False)
                    trees = trial.best_iteration + 1
                    model.set_params(n_estimators=trees)
                model.fit(train_matrix, y_train)
                pred = model.predict(valid_matrix)
                scores.append({"seed": seed, "model": name, "candidate": candidate,
                               "fold": fold, "trees": trees,
                               "rmse": root_mean_squared_error(y_valid, pred),
                               "mae_pp": 100 * mean_absolute_error(y_valid, pred)})
        if verbose:
            print(f"  seed {seed}: fold {fold}/{n_folds} done")
    return pd.DataFrame(scores)


def summarize(fold_scores, seed):
    """Best candidate per model family (by mean CV RMSE), sorted best first."""
    models = get_models(seed)
    ranking = (fold_scores.groupby(["model", "candidate"], as_index=False)
               .agg(cv_rmse=("rmse", "mean"), cv_rmse_sd=("rmse", "std"),
                    cv_mae_pp=("mae_pp", "mean"))
               .sort_values("cv_rmse"))
    leaders = ranking.drop_duplicates("model").reset_index(drop=True)
    leaders["params"] = [ParameterGrid(models[r.model][2])[r.candidate]
                         for r in leaders.itertuples()]
    leaders.insert(0, "seed", seed)
    return leaders


def build_final(leaders, fold_scores, columns, seed):
    """Unfitted pipeline for the overall winner (excluding the baseline)."""
    winner = leaders.query("model != 'Training mean'").iloc[0]
    estimator, strategy, _ = get_models(seed)[winner["model"]]
    final = clone(estimator).set_params(**winner["params"])
    if winner["model"] == "XGBoost":
        chosen = fold_scores.query("model == 'XGBoost' and candidate == @winner.candidate")
        final.set_params(n_estimators=int(chosen["trees"].median()))
    return winner, make_pipeline(make_prep(strategy, columns, seed), final)


def test_scores(y_true, pred):
    return {"test_rmse": root_mean_squared_error(y_true, pred),
            "test_mae_pp": 100 * mean_absolute_error(y_true, pred),
            "test_r2": r2_score(y_true, pred)}


def run_pipeline(X, y, groups, columns, seed, test_size=0.2, verbose=True):
    """Whole pipeline for one random state. Test set is touched only after selection."""
    # 1. grouped dev/test split
    split = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    dev_idx, test_idx = next(split.split(X, groups=groups))
    X_dev, y_dev, g_dev = X.iloc[dev_idx], y.iloc[dev_idx], groups.iloc[dev_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
    assert set(g_dev).isdisjoint(groups.iloc[test_idx])

    # 2-3. CV tuning and model selection on dev only
    fold_scores = tune(X_dev, y_dev, g_dev, columns, seed, verbose=verbose)
    leaders = summarize(fold_scores, seed)
    winner, pipeline = build_final(leaders, fold_scores, columns, seed)

    # 4. refit on all of dev, evaluate once on test
    pipeline.fit(X_dev, y_dev)
    pred = pipeline.predict(X_test)

    # 5. baseline on the same test districts
    baseline = DummyRegressor(strategy="mean").fit(X_dev, y_dev)
    base_pred = baseline.predict(X_test)

    result = {"seed": seed, "best_model": winner["model"], "params": winner["params"],
              "cv_rmse": winner["cv_rmse"], "cv_rmse_sd": winner["cv_rmse_sd"],
              **test_scores(y_test, pred),
              **{f"baseline_{k}": v for k, v in test_scores(y_test, base_pred).items()}}
    predictions = pd.DataFrame({"seed": seed, "row": X_test.index,
                                "y_true": y_test.values, "y_pred": pred,
                                "y_baseline": base_pred})
    return {"result": result, "fold_scores": fold_scores, "leaders": leaders,
            "pipeline": pipeline, "predictions": predictions,
            "X_test": X_test, "y_test": y_test}
