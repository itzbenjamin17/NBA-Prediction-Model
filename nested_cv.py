"""Nested walk-forward cross-validation for NBA game prediction."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from skopt import BayesSearchCV
from skopt.space import Integer, Real


def evaluate_predictions(name: str, y_true, y_prob, threshold: float = 0.5) -> dict:
    """Compute Accuracy, ROC_AUC, LogLoss, and Brier score for probability predictions."""
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "LogLoss": log_loss(y_true, y_prob, labels=[0, 1]),
        "Brier": brier_score_loss(y_true, y_prob),
    }


def default_search_space() -> dict:
    """Return the Bayesian hyperparameter search space matching the training notebook."""
    return {
        "clf__max_depth": Integer(1, 6),
        "clf__learning_rate": Real(0.005, 0.15, prior="log-uniform"),
        "clf__subsample": Real(0.6, 1.0),
        "clf__colsample_bytree": Real(0.6, 1.0),
        "clf__min_child_weight": Real(1.0, 10, prior="log-uniform"),
        "clf__reg_alpha": Real(1e-4, 10.0, prior="log-uniform"),
        "clf__reg_lambda": Real(0.05, 20.0, prior="log-uniform"),
        "clf__gamma": Real(0.0, 10.0),
        "clf__n_estimators": Integer(100, 1000),
    }


def default_tuner_factory(
    scale_pos_weight: float,
    search_space: dict,
    inner_cv,
    n_iter: int,
    random_state: int,
):
    """Build an inner BayesSearchCV tuner over an XGBoost pipeline."""
    pipe = Pipeline([
        (
            "clf",
            xgb.XGBClassifier(
                random_state=random_state,
                eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
                n_jobs=1,
                tree_method="hist",
            ),
        )
    ])
    return BayesSearchCV(
        pipe,
        search_space,
        n_iter=n_iter,
        cv=inner_cv,
        scoring="neg_log_loss",
        random_state=random_state,
        n_jobs=-1,
    )


def run_nested_walk_forward_cv(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    lr_features: list[str] | None = None,
    search_space: dict | None = None,
    n_outer_splits: int = 5,
    n_inner_splits: int = 3,
    n_iter: int = 25,
    random_state: int = 17,
    calibrate: bool = True,
    elo_home_adv: float = 100.0,
    tuner_factory: Callable | None = None,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Run strictly chronological nested walk-forward cross-validation.

    Inside each outer TimeSeriesSplit fold, ``scale_pos_weight``, hyperparameter
    tuning, and optional sigmoid calibration are fit strictly on the outer
    training slice before evaluating on the unseen outer validation slice.
    """
    space = search_space if search_space is not None else default_search_space()
    factory = tuner_factory if tuner_factory is not None else default_tuner_factory
    lr_cols = [c for c in (lr_features or []) if c in X.columns]

    outer_tscv = TimeSeriesSplit(n_splits=n_outer_splits)
    cv_rows: list[dict] = []
    fold_details: list[dict] = []

    for fold_id, (train_idx, valid_idx) in enumerate(outer_tscv.split(X), start=1):
        X_fold_train, X_fold_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_fold_train, y_fold_valid = y.iloc[train_idx], y.iloc[valid_idx]

        pos_count = int(y_fold_train.sum())
        neg_count = int(len(y_fold_train) - pos_count)
        fold_spw = neg_count / pos_count if pos_count > 0 else 1.0

        inner_tscv = TimeSeriesSplit(n_splits=n_inner_splits)
        tuner = factory(
            scale_pos_weight=fold_spw,
            search_space=space,
            inner_cv=inner_tscv,
            n_iter=n_iter,
            random_state=random_state + fold_id,
        )
        tuner.fit(X_fold_train, y_fold_train)

        best_est = tuner.best_estimator_
        fold_prob = best_est.predict_proba(X_fold_valid)[:, 1]
        xgb_metrics = evaluate_predictions("XGBoost (Nested Tuned)", y_fold_valid, fold_prob)
        cv_rows.append({"Fold": fold_id, **xgb_metrics})

        if calibrate:
            cal_cv = TimeSeriesSplit(n_splits=n_inner_splits)
            cal_model = CalibratedClassifierCV(
                clone(best_est), method="sigmoid", cv=cal_cv
            )
            cal_model.fit(X_fold_train, y_fold_train)
            cal_prob = cal_model.predict_proba(X_fold_valid)[:, 1]
            cal_metrics = evaluate_predictions(
                "XGBoost (Nested Tuned + Calibrated)", y_fold_valid, cal_prob
            )
            cv_rows.append({"Fold": fold_id, **cal_metrics})

        best_score = getattr(tuner, "best_score_", np.nan)
        best_params = dict(getattr(tuner, "best_params_", {}))
        fold_details.append(
            {
                "Fold": fold_id,
                "train_size": len(X_fold_train),
                "valid_size": len(X_fold_valid),
                "scale_pos_weight": fold_spw,
                "inner_best_logloss": float(-best_score) if pd.notna(best_score) else np.nan,
                "best_params": best_params,
            }
        )

        # Same-fold baselines (fit strictly on X_fold_train where applicable)
        fold_home_prior = np.repeat(float(y_fold_train.mean()), len(y_fold_valid))
        cv_rows.append(
            {"Fold": fold_id, **evaluate_predictions("Home Prior", y_fold_valid, fold_home_prior)}
        )

        if lr_cols:
            fold_lr = LogisticRegression(max_iter=2000, random_state=random_state)
            fold_lr.fit(X_fold_train[lr_cols], y_fold_train)
            fold_lr_prob = fold_lr.predict_proba(X_fold_valid[lr_cols])[:, 1]
            cv_rows.append(
                {
                    "Fold": fold_id,
                    **evaluate_predictions(
                        "Logistic (Four Factors + Rest)", y_fold_valid, fold_lr_prob
                    ),
                }
            )

        if "ELO_DIFF" in X.columns:
            elo_diff = X_fold_valid["ELO_DIFF"].to_numpy(dtype=float)
            elo_prob = 1.0 / (1.0 + 10.0 ** ((-elo_diff - elo_home_adv) / 400.0))
            cv_rows.append(
                {
                    "Fold": fold_id,
                    **evaluate_predictions("Elo Rating Baseline", y_fold_valid, elo_prob),
                }
            )

        if "WIN_PCT_ADVANTAGE" in X.columns:
            rule_prob = (X_fold_valid["WIN_PCT_ADVANTAGE"] > 0).astype(float)
            cv_rows.append(
                {
                    "Fold": fold_id,
                    **evaluate_predictions("Rule: Win% Advantage > 0", y_fold_valid, rule_prob),
                }
            )

        if verbose:
            print(
                f"Fold {fold_id}/{n_outer_splits}: train={len(X_fold_train)}, valid={len(X_fold_valid)}, "
                f"spw={fold_spw:.3f}, inner_ll={fold_details[-1]['inner_best_logloss']:.4f}, "
                f"outer_acc={xgb_metrics['Accuracy']:.4f}, outer_auc={xgb_metrics['ROC_AUC']:.4f}, "
                f"outer_ll={xgb_metrics['LogLoss']:.4f}"
            )

    cv_df = pd.DataFrame(cv_rows)
    cv_summary = (
        cv_df.groupby("Model")[["Accuracy", "ROC_AUC", "LogLoss", "Brier"]]
        .agg(["mean", "std"])
        .sort_values(("LogLoss", "mean"))
    )
    return cv_df, cv_summary, fold_details
