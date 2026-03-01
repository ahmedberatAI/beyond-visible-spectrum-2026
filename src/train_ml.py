"""
ML model training: XGBoost, CatBoost, LightGBM, ExtraTrees, RF on multiple feature sets.

Trains models on spectral (467), texture (363), spectral+PCA, and combined (830) features.
Each model produces OOF + test probability predictions for stacking.
"""
import os
import numpy as np
from collections import Counter
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from .config import N_FOLDS


# Model configurations
MODEL_CONFIGS = {
    "xgb_d4_s42": (XGBClassifier, {
        "n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
        "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42,
        "eval_metric": "mlogloss", "verbosity": 0,
    }),
    "xgb_d6_s42": (XGBClassifier, {
        "n_estimators": 200, "max_depth": 6, "learning_rate": 0.05,
        "subsample": 0.8, "colsample_bytree": 0.7, "random_state": 42,
        "eval_metric": "mlogloss", "verbosity": 0,
    }),
    "xgb_d4_s123": (XGBClassifier, {
        "n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
        "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 123,
        "eval_metric": "mlogloss", "verbosity": 0,
    }),
    "xgb_d4_s456": (XGBClassifier, {
        "n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
        "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 456,
        "eval_metric": "mlogloss", "verbosity": 0,
    }),
    "cat_d4_s42": (CatBoostClassifier, {
        "iterations": 300, "depth": 4, "learning_rate": 0.05,
        "random_seed": 42, "verbose": 0,
    }),
    "cat_d6_s42": (CatBoostClassifier, {
        "iterations": 200, "depth": 6, "learning_rate": 0.05,
        "random_seed": 42, "verbose": 0,
    }),
    "cat_d4_s123": (CatBoostClassifier, {
        "iterations": 300, "depth": 4, "learning_rate": 0.05,
        "random_seed": 123, "verbose": 0,
    }),
    "lgb_s42": (LGBMClassifier, {
        "n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
        "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42, "verbose": -1,
    }),
    "lgb_s123": (LGBMClassifier, {
        "n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
        "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 123, "verbose": -1,
    }),
    "lgb_d6_s42": (LGBMClassifier, {
        "n_estimators": 200, "max_depth": 6, "learning_rate": 0.05,
        "subsample": 0.8, "colsample_bytree": 0.7, "random_state": 42, "verbose": -1,
    }),
    "et_s42": (ExtraTreesClassifier, {"n_estimators": 500, "max_depth": 8, "random_state": 42}),
    "et_s123": (ExtraTreesClassifier, {"n_estimators": 500, "max_depth": 8, "random_state": 123}),
    "rf_s42": (RandomForestClassifier, {"n_estimators": 500, "max_depth": 8, "random_state": 42}),
    "rf_s123": (RandomForestClassifier, {"n_estimators": 500, "max_depth": 8, "random_state": 123}),
}


def train_single_model(model_cls, params, tr_X, tr_y, ts_X, n_train, n_test):
    """Train one model with 5-fold CV, return OOF and test predictions."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof_proba = np.zeros((n_train, 3))
    tst_probas = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(tr_X, tr_y)):
        model = model_cls(**params)
        model.fit(tr_X[tr_idx], tr_y[tr_idx])

        if hasattr(model, "predict_proba"):
            oof_proba[va_idx] = model.predict_proba(tr_X[va_idx])
            tst_probas.append(model.predict_proba(ts_X))
        else:
            pred = model.predict(tr_X[va_idx])
            p = np.zeros((len(va_idx), 3))
            p[np.arange(len(va_idx)), pred] = 1.0
            oof_proba[va_idx] = p
            pred_ts = model.predict(ts_X)
            p_ts = np.zeros((n_test, 3))
            p_ts[np.arange(n_test), pred_ts] = 1.0
            tst_probas.append(p_ts)

    tst_avg = np.mean(tst_probas, axis=0)
    oof_f1 = f1_score(tr_y, np.argmax(oof_proba, axis=1), average="macro")
    return oof_proba, tst_avg, oof_f1


def train_all_ml(feature_sets, train_y, output_dir):
    """
    Train all ML models across all feature sets.

    Args:
        feature_sets: dict from build_feature_sets() with {name: (train_X, val_X, names)}.
        train_y: training labels array.
        output_dir: directory to save .npy predictions.

    Returns:
        models_dict: {name: (oof_pred, test_pred)} for each model.
    """
    n_train = len(train_y)
    models_dict = {}
    min_f1_threshold = 0.64

    for feat_name, (tr_X, ts_X, feat_names) in feature_sets.items():
        n_test = ts_X.shape[0]
        print(f"\n[ML] Feature set: {feat_name} ({tr_X.shape[1]} features)", flush=True)

        for model_name, (model_cls, params) in MODEL_CONFIGS.items():
            full_name = f"{feat_name}__{model_name}"

            try:
                oof, tst, f1 = train_single_model(
                    model_cls, params, tr_X, train_y, ts_X, n_train, n_test
                )

                if f1 >= min_f1_threshold:
                    models_dict[full_name] = (oof, tst)
                    np.save(os.path.join(output_dir, f"{full_name}_oof.npy"), oof)
                    np.save(os.path.join(output_dir, f"{full_name}_tst.npy"), tst)
                    print(f"  {full_name}: OOF F1={f1:.4f}", flush=True)

            except Exception as e:
                print(f"  {full_name}: FAILED ({str(e)[:60]})")

    print(f"\n[ML] Total models trained: {len(models_dict)}", flush=True)
    return models_dict
