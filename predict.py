"""Predict four diagnostic outputs for one patient from cached ViT features."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from model import PatientAttention, QMT_PAT, TASKS, TASK_ORDER, FEAT_DIM, MAX_IMAGES_EVAL


def load_state(path):
    # Accept plain state_dict or notebook/repository checkpoint dictionaries.
    obj = torch.load(path, map_location='cpu', weights_only=True)
    return obj.get('state_dict', obj.get('model_state_dict', obj))


@torch.no_grad()
def predict_patient(anchor, model, features):
    features = torch.as_tensor(features, dtype=torch.float32, device='cpu')
    if features.ndim != 2 or features.shape[1] != FEAT_DIM or features.shape[0] == 0:
        raise ValueError('Expected a nonempty (number_of_images, 768) feature tensor.')
    if not torch.isfinite(features).all():
        raise ValueError('Features must be finite.')
    if len(features) > MAX_IMAGES_EVAL:
        rows = np.linspace(0, len(features)-1, MAX_IMAGES_EVAL).round().astype(int)
        features = features[rows]
    anchor.eval(); model.eval()
    x = features.unsqueeze(0)
    pad = torch.zeros(x.shape[:2], dtype=torch.bool)
    e, a = anchor.forward_with_summary(x, pad)
    logits, _, _, _ = model(e, a)
    result = {}
    for task, z in zip(TASK_ORDER, logits):
        p = z.softmax(1)[0]
        result[task] = {'prediction': TASKS[task][int(p.argmax())],
                        'probabilities': dict(zip(TASKS[task], p.tolist()))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', required=True, type=Path, help='One patient, .pt tensor or .npy array')
    parser.add_argument('--anchor', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    args = parser.parse_args()
    features = np.load(args.features, allow_pickle=False) if args.features.suffix == '.npy' else torch.load(args.features, map_location='cpu', weights_only=True)
    if isinstance(features, dict):
        features = features['features']
    anchor = PatientAttention().cpu()
    anchor.load_state_dict(load_state(args.anchor), strict=True)
    model = QMT_PAT().cpu()
    model.load_state_dict(load_state(args.checkpoint), strict=True)
    print(json.dumps(predict_patient(anchor, model, features), indent=2))


if __name__ == '__main__':
    main()
