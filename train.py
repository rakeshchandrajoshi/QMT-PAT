"""Train only the final selected QMT-PAT configuration; no comparison branches."""
import argparse
import math
import os
from pathlib import Path
from dataclasses import asdict
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from model import (QMT_PAT, PatientAttention, SELECTED_CONFIGS, objective,
    TASKS, TASK_ORDER, FEAT_DIM, PATIENT_BATCH, ANCHOR_EPOCHS, ANCHOR_PATIENCE,
    ANCHOR_LR, ANCHOR_WD, LABEL_SMOOTHING)
from data import (read_index, split_patients, load_features, PatientBags,
    pad_bags, bag_loader, class_weights)
from metrics import all_metrics, mean_over_tasks, val_score, set_seed

SEEDS = [42, 1042, 2042, 3042, 4042]


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_atomic(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def predict_bags(model, loader, device):
    model.eval()
    pids, labels, probs = [], {t: [] for t in TASK_ORDER}, {t: [] for t in TASK_ORDER}
    for x, pad, y, p in loader:
        out = model(x.to(device), pad.to(device))
        pids += p
        for i, t in enumerate(TASK_ORDER):
            labels[t] += y[t].tolist()
            probs[t].append(torch.softmax(out[i], 1).cpu().numpy())
    order = np.argsort(pids)
    return {"pid": np.asarray(pids)[order],
            "y": {t: np.asarray(labels[t])[order] for t in TASK_ORDER},
            "p": {t: np.concatenate(probs[t])[order] for t in TASK_ORDER}}


def train_anchor(feats, index, folds, fold, seed, device, in_dim=FEAT_DIM):
    train_ids, val_ids, test_ids = split_patients(folds, fold)
    train_ds = PatientBags(feats, train_ids, index, training=True)
    val_dl = bag_loader(PatientBags(feats, val_ids, index))
    weights = {t: w.to(device) for t, w in class_weights(train_ds).items()}

    set_seed(seed + 300 + fold)
    model = PatientAttention(in_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=ANCHOR_LR, weight_decay=ANCHOR_WD)
    train_dl = bag_loader(train_ds, shuffle=True)

    best, best_state, bad, history = (-1, -1), None, 0, []
    for epoch in range(1, ANCHOR_EPOCHS + 1):
        model.train()
        total, n = 0.0, 0
        for x, pad, y, _ in train_dl:
            out = model(x.to(device), pad.to(device))
            loss = torch.stack([nn.functional.cross_entropy(out[i], y[t].to(device), weight=weights[t],
                                                            label_smoothing=LABEL_SMOOTHING)
                                for i, t in enumerate(TASK_ORDER)]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            total += float(loss.detach()) * x.shape[0]
            n += x.shape[0]
        ba, f1 = val_score(predict_bags(model, val_dl, device))
        history.append((epoch, total / n, ba))
        if ba > best[0] + 1e-4 or (abs(ba - best[0]) <= 1e-4 and f1 > best[1] + 1e-4):
            best, bad = (ba, f1), 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= ANCHOR_PATIENCE:
                break
    model.load_state_dict(best_state)
    return {"state_dict": best_state, "best_val_ba": best[0], "epochs": len(history), "history": history}

@torch.no_grad()
def encode(anchor,x,pad):
    device = next(anchor.parameters()).device
    e,a = anchor.forward_with_summary(x.to(device),pad.to(device))
    return e.cpu(), [v.cpu() for v in a]

def loader_for(ds, shuffle, seed):
    return DataLoader(ds,batch_size=PATIENT_BATCH,shuffle=shuffle,num_workers=0,collate_fn=pad_bags,generator=torch.Generator().manual_seed(seed))

@torch.no_grad()
def collect_anchor(anchor, ds):
    es, aa, yy, pp = [], [[] for _ in TASK_ORDER], {t:[] for t in TASK_ORDER}, []
    for x,pad,y,pid in loader_for(ds,False,0):
        e,a=encode(anchor,x,pad); es.append(e); pp.extend(pid)
        for i,t in enumerate(TASK_ORDER): aa[i].append(a[i]); yy[t].append(y[t])
    return torch.cat(es),[torch.cat(v) for v in aa],{t:torch.cat(v) for t,v in yy.items()},np.array(pp)

@torch.no_grad()
def evaluate(model, cached):
    model.eval(); e,a,y,pid=cached
    p={t:[] for t in TASK_ORDER}; h={t:[] for t in TASK_ORDER}; zz=[]; dd=[]
    for start in range(0,len(e),PATIENT_BATCH):
        sl=slice(start,start+PATIENT_BATCH)
        logits,helper,d,obs=model(e[sl],[v[sl] for v in a]); zz.append(obs.cpu()); dd.append(torch.cat(d,dim=1))
        for i,t in enumerate(TASK_ORDER):
            p[t].append(logits[i].softmax(1).numpy()); h[t].append(helper[i].softmax(1).numpy())
    return {"pid":pid,"y":{t:v.numpy() for t,v in y.items()},"p":{t:np.concatenate(v) for t,v in p.items()},
            "helper":{t:np.concatenate(v) for t,v in h.items()},"obs":torch.cat(zz).numpy(),"delta":torch.cat(dd).numpy()}

def grad_rms(params):
    ps=[p for p in params if p.grad is not None]
    return math.sqrt(sum(float(p.grad.detach().square().sum()) for p in ps)/max(1,sum(p.numel() for p in ps)))
def displacement(core,initial):
    state=core.state_dict()
    return math.sqrt(sum(float((state[k]-v).square().sum()) for k,v in initial.items())/max(1e-20,sum(float(v.square().sum()) for v in initial.values())))
def train_stage3(anchor, train_ds, val_cached, fold, seed, cfg):
    set_seed(seed+600+fold)
    model=QMT_PAT(cfg.q_sd).cpu()
    initial=cpu_state(model.core)
    core_all=list(model.core.parameters()); core_ids={id(p) for p in core_all}
    core=[p for p in core_all if p.requires_grad]
    common=[p for p in model.parameters() if p.requires_grad and id(p) not in core_ids]
    groups=[{"params":common,"lr":cfg.classical_lr}]
    if core: groups.append({"params":core,"lr":cfg.core_lr})
    opt=torch.optim.AdamW(groups,weight_decay=3e-4)
    assert {id(p) for group in opt.param_groups for p in group['params']} == {id(p) for p in model.parameters() if p.requires_grad}
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg.joint_epochs,eta_min=1e-6)
    weights=class_weights(train_ds)
    best=(-1.,-1.); best_state=None; bad=0; history=[]; best_epoch=0
    initial_val=evaluate(model,val_cached)
    for ep in range(1,cfg.warmup+cfg.joint_epochs+1):
        warm=ep<=cfg.warmup
        # Same data sampling/order and dropout seed for corresponding runs, independent of core construction.
        epoch_seed=seed+10000*fold+ep+900000
        set_seed(epoch_seed)
        model.train(); total=0.; n=0; qgr=[]; cgr=[]
        for x,pad,y,pid in loader_for(train_ds,True,epoch_seed):
            e,a=encode(anchor,x,pad)
            opt.zero_grad(set_to_none=True)
            loss=objective(model(e,a),y,weights,cfg,warm)
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite loss")
            loss.backward()
            qgr.append(grad_rms(core)); cgr.append(grad_rms(common))
            nn.utils.clip_grad_norm_(common+core,3.,error_if_nonfinite=True)
            opt.step(); total+=float(loss.detach())*len(pid); n+=len(pid)
        val=evaluate(model,val_cached); ba,f1=val_score(val)
        history.append(dict(epoch=ep,warmup=warm,train_loss=total/n,val_ba=ba,val_f1=f1,
                            core_grad_rms=float(np.mean(qgr)),common_grad_rms=float(np.mean(cgr)),
                            core_displacement=displacement(model.core,initial),
                            observable_rms_change=float(np.sqrt(np.mean((val['obs']-initial_val['obs'])**2))),
                            residual_rms=float(np.sqrt(np.mean(val['delta']**2))),core_lr=opt.param_groups[-1]['lr'] if core else 0.))
        if not warm:
            schedule.step()
            if ba>best[0]+1e-4 or (abs(ba-best[0])<=1e-4 and f1>best[1]+1e-4):
                best=(ba,f1); best_state=cpu_state(model); best_epoch=ep; bad=0
            else: bad+=1
        print(f"QMT-PAT {cfg.name} f{fold} s{seed} ep{ep}: loss {total/n:.4f} val BA {ba:.4f} core grad {np.mean(qgr):.2e}",flush=True)
        if not warm and bad>=cfg.patience: break
    assert best_state is not None
    model.load_state_dict(best_state)
    val=evaluate(model,val_cached)
    return {"state_dict":best_state,"initial_core":initial,"val":val,"best_val_ba":best[0],"best_val_f1":best[1],"best_epoch":best_epoch,
            "history":history,"core_displacement":displacement(model.core,initial),"config":asdict(cfg),"fold":fold,"seed":seed}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='EGID project with index, folds and feature caches')
    parser.add_argument('--output', type=Path, default=Path('outputs/final_qmt_pat'))
    parser.add_argument('--folds', type=int, choices=range(5), nargs='+', default=list(range(5)))
    parser.add_argument('--seeds', type=int, choices=SEEDS, nargs='+', default=SEEDS)
    parser.add_argument('--anchor-device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--anchor-dir', type=Path, help='Optional trusted folder of fold0.pt ... fold4.pt anchor state_dict files')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new empty output directory to avoid mixing runs.')
    torch.set_num_threads(args.threads)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.anchor_device == 'auto' else args.anchor_device)
    index, folds = read_index(args.root)
    rows = []
    for fold in sorted(set(args.folds)):
        feats = load_features(args.root, fold, index)
        tr, va, te = split_patients(folds, fold)
        anchor = PatientAttention().to(device)
        if args.anchor_dir is not None:
            obj = torch.load(args.anchor_dir / f'fold{fold}.pt', map_location='cpu', weights_only=False)
            state = obj.get('state_dict', obj.get('model_state_dict', obj))
            anchor_origin = 'provided checkpoint'
        else:
            obj = train_anchor(feats, index, folds, fold, 42, device)
            state = obj['state_dict']
            anchor_origin = 'retrained'
        anchor.load_state_dict(state, strict=True)
        anchor.eval().requires_grad_(False)
        save_atomic({'state_dict': cpu_state(anchor), 'origin': anchor_origin, 'fold': fold}, args.output / 'anchors' / f'fold{fold}.pt')
        train_ds = PatientBags(feats, tr, index, training=True)
        val_cached = collect_anchor(anchor, PatientBags(feats, va, index))
        cfg = SELECTED_CONFIGS[fold]
        # Fit every requested seed before evaluating this test fold.
        fits = []
        for seed in sorted(set(args.seeds)):
            fit = train_stage3(anchor, train_ds, val_cached, fold, seed, cfg)
            # Export weights and training history, not patient-level validation predictions.
            fit.pop('val')
            path = args.output / 'checkpoints' / f'fold{fold}_seed{seed}.pt'
            save_atomic(fit, path)
            fits.append((seed, path))
        test_cached = collect_anchor(anchor, PatientBags(feats, te, index))
        for seed, path in fits:
            fit = torch.load(path, map_location='cpu', weights_only=True)
            model = QMT_PAT(cfg.q_sd)
            model.load_state_dict(fit['state_dict'], strict=True)
            pred = evaluate(model, test_cached)
            for task, scores in all_metrics(pred['y'], pred['p']).items():
                rows.append({'task': task, 'fold': fold, 'seed': seed, **scores})
        frame = pd.DataFrame(rows)
        frame.to_csv(args.output / 'per_task_fold_seed_metrics.csv', index=False)
    # Equal task and fold weighting; sample SD across seed-wise means.
    metric_names = ['accuracy', 'balanced_accuracy', 'macro_f1', 'auroc', 'auprc']
    seed_means = frame.groupby(['seed', 'fold'])[metric_names].mean().groupby('seed').mean()
    seed_means.to_csv(args.output / 'seed_means.csv')
    summary = seed_means.agg(['mean', 'std'])
    summary.to_csv(args.output / 'summary.csv')
    print(summary.to_string())
    print('Results:', args.output)


if __name__ == '__main__':
    main()
