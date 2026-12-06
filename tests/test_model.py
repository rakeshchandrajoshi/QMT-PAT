import importlib.util
import math
import numpy as np
import pandas as pd
import pytest
import torch
from model import PatientAttention, QMT_PAT, TASKS, TASK_ORDER, SELECTED_CONFIGS, focal, objective
from data import PatientBags, pad_bags, class_weights, split_patients
from metrics import task_metrics


def test_anchor_and_padding():
    torch.manual_seed(42)
    model = PatientAttention().eval()
    assert sum(p.numel() for p in model.parameters()) == 597643
    x = torch.randn(1, 2, 768)
    e, a = model.forward_with_summary(x, torch.zeros(1, 2, dtype=torch.bool))
    e2, a2 = model.forward_with_summary(torch.cat([x, torch.randn(1, 1, 768)], 1), torch.tensor([[False, False, True]]))
    assert e.shape == (1, 4, 256)
    assert [v.shape[1] for v in a] == [2, 2, 4, 3]
    torch.testing.assert_close(e, e2, atol=1e-5, rtol=1e-5)


def test_classwise_focal():
    logits = torch.tensor([[1., -1., .2, .3]], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([.7, 1., 1.2, 1.6], dtype=torch.float64)
    p = logits.softmax(1)[0]
    targets = [.985, .005, .005, .005]
    expected = -sum(w[c] * targets[c] * (1-p[c])**1.5 * p[c].log() for c in range(4))
    loss = focal(logits, torch.tensor([0]), w)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_bag_sampling_and_weights():
    rows = []
    for pid, size in [(10, 120), (11, 2)]:
        for _ in range(size):
            rows.append({'patient_id': pid, **{t: TASKS[t][0 if pid == 10 else 1] for t in TASK_ORDER}})
    index = pd.DataFrame(rows)
    feats = torch.arange(len(index), dtype=torch.float32).unsqueeze(1).repeat(1, 768)
    train = PatientBags(feats, [10, 11], index, training=True)
    valid = PatientBags(feats, [10, 11], index)
    assert train[0][0].shape[0] == 32
    assert train[0][0][:,0].unique().numel() == 32
    assert valid[0][0].shape[0] == 108
    x, pad, y, pid = pad_bags([valid[0], valid[1]])
    assert x.shape == (2, 108, 768) and pad[1].sum() == 106
    assert not pad[0].any()
    for w in class_weights(train).values():
        assert ((w >= .70) & (w <= 1.60)).all()
    folds = pd.DataFrame({'Patient_ID': range(5), 'fold': range(5)})
    assert split_patients(folds, 4) == ([1,2,3], [0], [4])


def test_selected_protocol():
    assert [SELECTED_CONFIGS[f].core_lr for f in range(5)] == [.003, .0003, .01, .01, .0003]
    assert all(c.warmup == 4 and c.joint_epochs == 24 and c.penalty == .002 for c in SELECTED_CONFIGS.values())


@pytest.mark.skipif(importlib.util.find_spec('pennylane') is None or importlib.util.find_spec('pennylane_lightning') is None,
                    reason='Requires PennyLane and Lightning backend')
def test_quantum_forward_backward():
    torch.manual_seed(42)
    model = QMT_PAT()
    assert sum(p.numel() for p in model.core.parameters()) == 336
    assert sum(p.numel() for p in model.parameters()) == 570886
    e = torch.randn(1, 4, 256)
    a = [torch.randn(1, len(TASKS[t])) for t in TASK_ORDER]
    out = model(e, a)
    z, h, d, obs = out
    assert obs.shape == (1, 48) and torch.isfinite(obs).all()
    assert [v.shape[1] for v in z] == [2, 2, 4, 3]
    for v in d:
        torch.testing.assert_close(v.mean(1), torch.zeros(1), atol=1e-6, rtol=0)
    y = {t: torch.zeros(1, dtype=torch.long) for t in TASK_ORDER}
    weights = {t: torch.ones(len(TASKS[t])) for t in TASK_ORDER}
    objective(out, y, weights, SELECTED_CONFIGS[0], False).backward()
    for p in model.core.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
    assert model.angle[0][1].weight.grad.norm() > 0
