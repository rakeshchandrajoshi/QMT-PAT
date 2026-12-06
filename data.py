"""Patient bags from the existing fold-specific ViT-B/16 feature caches."""
import math
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from model import (TASKS, TASK_ORDER, LABEL_MAPS, MAX_IMAGES_TRAIN,
                   MAX_IMAGES_EVAL, PATIENT_BATCH, FEAT_DIM)


def read_index(root):
    index = pd.read_csv(Path(root) / "data/image_index.csv")
    folds = pd.read_csv(Path(root) / "data/patient_folds.csv")
    index["patient_id"] = index.patient_id.astype(int)
    folds["Patient_ID"] = folds.Patient_ID.astype(int)
    if not folds.Patient_ID.is_unique or set(folds.fold) != set(range(5)):
        raise ValueError("Expected one assignment per patient and all five folds (0–4).")
    if set(index.patient_id) != set(folds.Patient_ID):
        raise ValueError("Patient IDs in index and fold assignments do not match.")
    for task in TASK_ORDER:
        if not index[task].isin(TASKS[task]).all():
            raise ValueError(f"Invalid class label: {task}")
        if index.groupby("patient_id")[task].nunique().max() != 1:
            raise ValueError(f"Inconsistent labels within patient: {task}")
    return index, folds


def split_patients(folds, test_fold):
    val_fold = (test_fold + 1) % 5
    train = folds.loc[~folds.fold.isin([test_fold, val_fold]), "Patient_ID"].tolist()
    val = folds.loc[folds.fold == val_fold, "Patient_ID"].tolist()
    test = folds.loc[folds.fold == test_fold, "Patient_ID"].tolist()
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    return train, val, test


def load_features(root, fold, index):
    path = Path(root) / "features/vitb16_ft_published" / f"fold{fold}.pt"
    # Load only trusted local artifacts.
    feats = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(feats, dict):
        feats = feats["features"]
    if not isinstance(feats, torch.Tensor) or feats.shape != (len(index), FEAT_DIM):
        raise ValueError(f"Expected features of shape ({len(index)}, {FEAT_DIM})")
    feats = feats.float()
    if not torch.isfinite(feats).all():
        raise ValueError("Nonfinite features")
    return feats


class PatientBags(Dataset):
    def __init__(self, feats, patient_ids, index, training=False):
        self.feats, self.training = feats, training
        sel = index[index.patient_id.isin(set(int(p) for p in patient_ids))]
        self.rows = {int(p): g.index.tolist() for p, g in sel.groupby("patient_id")}
        self.pids = sorted(self.rows)
        self.labels = {p: {t: LABEL_MAPS[t][index.loc[r[0], t]] for t in TASK_ORDER} for p, r in self.rows.items()}

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, i):
        p = self.pids[i]
        rows = self.rows[p]
        if self.training and len(rows) > MAX_IMAGES_TRAIN:
            rows = random.sample(rows, MAX_IMAGES_TRAIN)
        elif not self.training and len(rows) > MAX_IMAGES_EVAL:
            rows = [rows[j] for j in np.linspace(0, len(rows) - 1, MAX_IMAGES_EVAL).round().astype(int)]
        return self.feats[rows].clone(), self.labels[p], p


def pad_bags(batch):
    feats, labels, pids = zip(*batch)
    n = max(f.shape[0] for f in feats)
    x = torch.zeros(len(batch), n, feats[0].shape[1])
    pad = torch.ones(len(batch), n, dtype=torch.bool)       # True = padding
    for i, f in enumerate(feats):
        x[i, :f.shape[0]] = f
        pad[i, :f.shape[0]] = False
    y = {t: torch.tensor([l[t] for l in labels]) for t in TASK_ORDER}
    return x, pad, y, list(pids)


def bag_loader(ds, shuffle=False):
    return DataLoader(ds, batch_size=PATIENT_BATCH, shuffle=shuffle, num_workers=0, collate_fn=pad_bags)


def class_weights(ds):
    w = {}
    for t, cls in TASKS.items():
        counts = pd.Series([ds.labels[p][t] for p in ds.pids]).value_counts()
        k, n = len(cls), len(ds)
        v = torch.ones(k)
        for c in range(k):
            if counts.get(c, 0) > 0:
                v[c] = math.sqrt(n / (k * counts[c]))
        w[t] = torch.clamp(v / v.mean(), 0.70, 1.60)
    return w
