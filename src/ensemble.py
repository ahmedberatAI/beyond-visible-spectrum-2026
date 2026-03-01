"""
OOF probability stacking ensemble: 77 base models -> XGBoost meta-learner.

The stacking approach uses out-of-fold (OOF) predictions from all base models
as features for a meta-learner, achieving OOF F1 = 0.7430.
"""
import os
import glob
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

from .config import N_FOLDS, N_CLASSES


def load_model_predictions(output_dir):
    """
    Load all saved OOF and test prediction .npy files from output directory.

    Returns:
        models: dict of {name: (oof_pred, test_pred)}
    """
    models = {}
    oof_files = sorted(glob.glob(os.path.join(output_dir, "*_oof.npy")))

    for oof_path in oof_files:
        name = os.path.basename(oof_path).replace("_oof.npy", "")
        tst_path = oof_path.replace("_oof.npy", "_tst.npy")
        if os.path.exists(tst_path):
            oof = np.load(oof_path)
            tst = np.load(tst_path)
            if oof.shape[1] == N_CLASSES and tst.shape[1] == N_CLASSES:
                models[name] = (oof, tst)

    print(f"[Ensemble] Loaded {len(models)} model predictions", flush=True)
    return models


def build_stacking_features(models_dict):
    """
    Build stacking feature matrix from model OOF/test predictions.

    Each model contributes 3 probability columns (one per class).

    Returns:
        stack_oof: (n_train, n_models * 3)
        stack_tst: (n_test, n_models * 3)
        model_names: list of model names
    """
    names = sorted(models_dict.keys())
    oof_list = [models_dict[n][0] for n in names]
    tst_list = [models_dict[n][1] for n in names]

    stack_oof = np.hstack(oof_list)
    stack_tst = np.hstack(tst_list)

    print(f"[Ensemble] Stacking features: {stack_oof.shape[1]} "
          f"({len(names)} models x {N_CLASSES} classes)", flush=True)
    return stack_oof, stack_tst, names


def train_stacking_ensemble(stack_oof, stack_tst, train_y, output_dir):
    """
    Train XGBoost meta-learner on stacked OOF predictions.

    Uses 5-fold CV with multiple seeds for robust stacking.

    Returns:
        final_oof: (n_train, 3) stacked OOF predictions
        final_tst: (n_test, 3) stacked test predictions
        oof_f1: OOF macro F1 score
    """
    n_train = len(train_y)
    n_test = stack_tst.shape[0]
    seeds = [42, 123, 456]

    all_oof = []
    all_tst = []

    for seed in seeds:
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        oof = np.zeros((n_train, N_CLASSES))
        tst = np.zeros((n_test, N_CLASSES))

        for fi, (tr_idx, va_idx) in enumerate(skf.split(stack_oof, train_y)):
            meta = XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.7,
                random_state=seed + fi * 10,
                eval_metric="mlogloss", verbosity=0,
            )
            meta.fit(stack_oof[tr_idx], train_y[tr_idx])
            oof[va_idx] = meta.predict_proba(stack_oof[va_idx])
            tst += meta.predict_proba(stack_tst) / N_FOLDS

        f1 = f1_score(train_y, np.argmax(oof, 1), average="macro")
        print(f"  Seed {seed}: OOF F1 = {f1:.4f}", flush=True)
        all_oof.append(oof)
        all_tst.append(tst)

    final_oof = np.mean(all_oof, axis=0)
    final_tst = np.mean(all_tst, axis=0)
    oof_f1 = f1_score(train_y, np.argmax(final_oof, 1), average="macro")

    print(f"\n[Ensemble] Final stacking OOF F1: {oof_f1:.4f}", flush=True)

    np.save(os.path.join(output_dir, "stacking_oof.npy"), final_oof)
    np.save(os.path.join(output_dir, "stacking_tst.npy"), final_tst)

    return final_oof, final_tst, oof_f1
