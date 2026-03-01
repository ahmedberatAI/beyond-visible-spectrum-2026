"""
Neural network training: 3D-CNN and 2D-CNN with 5-fold CV, multiple seeds.

Produces OOF (out-of-fold) and test probability predictions for each model,
which are later combined via stacking ensemble.
"""
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from collections import Counter

from .config import DEVICE, N_FOLDS, SEEDS_CNN, CNN_EPOCHS, CNN_LR, CNN_BATCH_SIZE, EARLY_STOP_PATIENCE
from .models import MultiModal3DCNN, MultiModal2DCNN, PlantDataset3D, PlantDataset2D


def mixup_batch(hs, ms, rgb, y, alpha=0.3):
    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1 - lam)
    idx = torch.randperm(hs.size(0)).to(hs.device)
    return (
        lam * hs + (1 - lam) * hs[idx],
        lam * ms + (1 - lam) * ms[idx],
        lam * rgb + (1 - lam) * rgb[idx],
        y, y[idx], lam,
    )


def tta_predict(model, hs, ms, rgb, is_3d=True):
    """Test-time augmentation with 4 geometric transforms."""
    model.eval()
    preds = []
    flip_dims_spatial = ([4], [3]) if is_3d else ([3], [2])
    rot_dims = ([3, 4],) if is_3d else ([2, 3],)

    with torch.no_grad():
        preds.append(F.softmax(model(hs, ms, rgb), 1))

        preds.append(F.softmax(model(
            torch.flip(hs, flip_dims_spatial[0]),
            torch.flip(ms, [3]),
            torch.flip(rgb, [3]),
        ), 1))

        preds.append(F.softmax(model(
            torch.flip(hs, flip_dims_spatial[1]),
            torch.flip(ms, [2]),
            torch.flip(rgb, [2]),
        ), 1))

        preds.append(F.softmax(model(
            torch.rot90(hs, 2, rot_dims[0]),
            torch.rot90(ms, 2, [2, 3]),
            torch.rot90(rgb, 2, [2, 3]),
        ), 1))

    return torch.stack(preds).mean(0).cpu().numpy()


def train_one_fold(model_fn, train_ds, val_ds, test_ds, y_train, seed, fold_idx,
                   epochs=CNN_EPOCHS, is_3d=True):
    """Train a single fold and return OOF/test predictions."""
    torch.manual_seed(seed + fold_idx * 111)
    np.random.seed(seed + fold_idx * 111)

    tl = DataLoader(train_ds, batch_size=CNN_BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
    vl = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    ttl = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    model = model_fn().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CNN_LR, weight_decay=1e-3)

    warmup_epochs = 5
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / (epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    cc = Counter(y_train.tolist())
    tot = sum(cc.values())
    wts = torch.tensor([tot / (3 * cc.get(i, 1)) for i in range(3)], dtype=torch.float32).to(DEVICE)
    wts[0] *= 1.3  # Extra weight for Health class
    crit = nn.CrossEntropyLoss(weight=wts, label_smoothing=0.1)

    best_f1, best_vp, best_tp, no_imp = 0, None, None, 0

    for ep in range(epochs):
        model.train()
        for batch in tl:
            hs_b, ms_b, rgb_b, lb = [x.to(DEVICE) for x in batch]
            if np.random.random() > 0.3:
                hs_b, ms_b, rgb_b, ya, yb, lam = mixup_batch(hs_b, ms_b, rgb_b, lb)
                out = model(hs_b, ms_b, rgb_b)
                loss = lam * crit(out, ya) + (1 - lam) * crit(out, yb)
            else:
                out = model(hs_b, ms_b, rgb_b)
                loss = crit(out, lb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Validate with TTA
        vps, vts = [], []
        for batch in vl:
            hs_b, ms_b, rgb_b, lb = [x.to(DEVICE) for x in batch]
            vps.append(tta_predict(model, hs_b, ms_b, rgb_b, is_3d=is_3d))
            vts.append(lb.cpu().numpy())
        vp = np.concatenate(vps)
        vt = np.concatenate(vts)
        f1 = f1_score(vt, np.argmax(vp, 1), average="macro")

        if f1 > best_f1:
            best_f1 = f1
            best_vp = vp.copy()
            no_imp = 0
            tps = []
            for batch in ttl:
                hs_b, ms_b, rgb_b, _ = [x.to(DEVICE) for x in batch]
                tps.append(tta_predict(model, hs_b, ms_b, rgb_b, is_3d=is_3d))
            best_tp = np.concatenate(tps)
        else:
            no_imp += 1

        if (ep + 1) % 20 == 0:
            print(f"      Ep {ep+1}: F1={f1:.4f} best={best_f1:.4f}", flush=True)
        if no_imp >= EARLY_STOP_PATIENCE:
            print(f"      Early stop ep {ep+1}", flush=True)
            break

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_vp, best_tp, best_f1


def train_all_nn(train_data, val_data, output_dir):
    """
    Train all neural network models (3D-CNN + 2D-CNN) across multiple seeds.

    Returns:
        models_dict: {name: (oof_pred, test_pred)} for each model.
    """
    import os

    hs_tr, ms_tr, rgb_tr = train_data["hs"], train_data["ms"], train_data["rgb"]
    y = train_data["labels"]
    hs_vl, ms_vl, rgb_vl = val_data["hs"], val_data["ms"], val_data["rgb"]

    from .data import compute_normalization
    hs_p99, ms_p99 = compute_normalization(hs_tr, hs_vl, ms_tr, ms_vl)

    models_dict = {}

    # --- 3D-CNN ---
    print("\n[NN] Training 3D-CNN + Transformer Fusion...", flush=True)
    for si, seed in enumerate(SEEDS_CNN):
        print(f"\n  Seed {seed} ({si+1}/{len(SEEDS_CNN)})", flush=True)
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        oof = np.zeros((len(y), 3))
        tst = np.zeros((len(hs_vl), 3))

        for fi, (tri, vli) in enumerate(skf.split(hs_tr, y)):
            print(f"    Fold {fi+1}/{N_FOLDS}", flush=True)
            train_ds = PlantDataset3D(hs_tr[tri], ms_tr[tri], rgb_tr[tri], hs_p99, ms_p99, y[tri], augment=True)
            val_ds = PlantDataset3D(hs_tr[vli], ms_tr[vli], rgb_tr[vli], hs_p99, ms_p99, y[vli], augment=False)
            test_ds = PlantDataset3D(hs_vl, ms_vl, rgb_vl, hs_p99, ms_p99,
                                     np.zeros(len(hs_vl), dtype=int), augment=False)

            vp, tp, bf = train_one_fold(
                lambda: MultiModal3DCNN(n_classes=3, d_model=128),
                train_ds, val_ds, test_ds, y[tri], seed, fi, is_3d=True,
            )
            oof[vli] = vp
            tst += tp / N_FOLDS

        name = f"cnn3d_s{seed}"
        f1 = f1_score(y, np.argmax(oof, 1), average="macro")
        print(f"  {name} OOF F1: {f1:.4f}", flush=True)
        models_dict[name] = (oof.copy(), tst.copy())
        np.save(os.path.join(output_dir, f"{name}_oof.npy"), oof)
        np.save(os.path.join(output_dir, f"{name}_tst.npy"), tst)

    # --- 2D-CNN ---
    print("\n[NN] Training 2D-CNN...", flush=True)
    for si, seed in enumerate(SEEDS_CNN):
        print(f"\n  Seed {seed} ({si+1}/{len(SEEDS_CNN)})", flush=True)
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        oof = np.zeros((len(y), 3))
        tst = np.zeros((len(hs_vl), 3))

        for fi, (tri, vli) in enumerate(skf.split(hs_tr, y)):
            print(f"    Fold {fi+1}/{N_FOLDS}", flush=True)
            train_ds = PlantDataset2D(hs_tr[tri], ms_tr[tri], rgb_tr[tri], hs_p99, ms_p99, y[tri], augment=True)
            val_ds = PlantDataset2D(hs_tr[vli], ms_tr[vli], rgb_tr[vli], hs_p99, ms_p99, y[vli], augment=False)
            test_ds = PlantDataset2D(hs_vl, ms_vl, rgb_vl, hs_p99, ms_p99,
                                     np.zeros(len(hs_vl), dtype=int), augment=False)

            vp, tp, bf = train_one_fold(
                lambda: MultiModal2DCNN(n_hs=125, n_ms=5, n_classes=3),
                train_ds, val_ds, test_ds, y[tri], seed, fi, is_3d=False,
            )
            oof[vli] = vp
            tst += tp / N_FOLDS

        name = f"cnn2d_s{seed}"
        f1 = f1_score(y, np.argmax(oof, 1), average="macro")
        print(f"  {name} OOF F1: {f1:.4f}", flush=True)
        models_dict[name] = (oof.copy(), tst.copy())
        np.save(os.path.join(output_dir, f"{name}_oof.npy"), oof)
        np.save(os.path.join(output_dir, f"{name}_tst.npy"), tst)

    gc.collect()
    return models_dict
