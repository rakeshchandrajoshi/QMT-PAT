"""Evaluation and RNG utilities from the final notebook."""
import random
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, f1_score, roc_auc_score)
from model import TASK_ORDER, TASKS

def task_metrics(y, p, k):
    pred = p.argmax(1)
    r = {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
         "macro_f1": f1_score(y, pred, average="macro", zero_division=0)}
    try:
        if k == 2:
            r["auroc"], r["auprc"] = roc_auc_score(y, p[:, 1]), average_precision_score(y, p[:, 1])
        else:
            oh = np.eye(k)[y]
            r["auroc"] = roc_auc_score(oh, p, average="macro", multi_class="ovr")
            r["auprc"] = average_precision_score(oh, p, average="macro")
    except ValueError:
        r["auroc"] = r["auprc"] = float("nan")
    return r


def all_metrics(y, probs):
    return {t: task_metrics(y[t], probs[t], len(TASKS[t])) for t in TASK_ORDER}


def mean_over_tasks(m, name):
    return float(np.nanmean([m[t][name] for t in TASK_ORDER]))


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def val_score(pred):
    m = all_metrics(pred["y"], pred["p"])
    return mean_over_tasks(m, "balanced_accuracy"), mean_over_tasks(m, "macro_f1")
