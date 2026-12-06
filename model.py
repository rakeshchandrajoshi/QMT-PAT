"""Final QMT-PAT: patient-attention anchor and task-structured quantum residual module."""
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

TASKS = {
    "H_pylori_infection_status": ["negative", "positive"],
    "Presence_of_atrophy": ["non_atrophic", "atrophic"],
    "Distribution_of_atrophy": ["normal", "antrum_predominant", "corpus_predominant", "antrum_and_corpus"],
    "Gastritis_type": ["normal", "type_A", "type_B"],
}
TASK_ORDER = list(TASKS)
LABEL_MAPS = {t: {c: i for i, c in enumerate(cls)} for t, cls in TASKS.items()}



FEAT_DIM = 768
MODEL_DIM, CLASSICAL_DIM, N_HEADS = 256, 128, 4
DROPOUT, FEATURE_DROPOUT = 0.30, 0.10
MAX_IMAGES_TRAIN, MAX_IMAGES_EVAL = 32, 108
PATIENT_BATCH = 8
ANCHOR_EPOCHS, ANCHOR_PATIENCE = 22, 6
ANCHOR_LR, ANCHOR_WD, LABEL_SMOOTHING = 2e-4, 3e-4, 0.03



class PatientAttention(nn.Module):
    def __init__(self, in_dim=FEAT_DIM):
        super().__init__()
        self.adapter = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, MODEL_DIM), nn.GELU(),
                                     nn.Dropout(FEATURE_DROPOUT), nn.LayerNorm(MODEL_DIM))
        self.queries = nn.Parameter(torch.randn(1, len(TASK_ORDER), MODEL_DIM) * 0.02)
        self.attn = nn.MultiheadAttention(MODEL_DIM, N_HEADS, dropout=0.10, batch_first=True)
        self.norm = nn.LayerNorm(MODEL_DIM)
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Linear(MODEL_DIM, CLASSICAL_DIM), nn.GELU(), nn.LayerNorm(CLASSICAL_DIM), nn.Dropout(DROPOUT))
            for _ in TASK_ORDER])
        self.heads = nn.ModuleList([nn.Linear(CLASSICAL_DIM, len(TASKS[t])) for t in TASK_ORDER])

    def summaries(self, x, pad_mask):
        x = self.adapter(x)
        q = self.queries.expand(x.shape[0], -1, -1)
        att, _ = self.attn(q, x, x, key_padding_mask=pad_mask, need_weights=False)
        z = self.norm(q + att)
        return z

    def forward_with_summary(self, x, pad_mask):
        z = self.summaries(x, pad_mask)
        return z, [self.heads[i](self.branches[i](z[:, i])) for i in range(len(TASK_ORDER))]

    def forward(self, x, pad_mask):
        return self.forward_with_summary(x, pad_mask)[1]

N_WIRES, N_LAYERS = 16, 3
N_ANGLES, N_OBS = 96, 48

def build_qnode():
    import pennylane as qml
    dev = qml.device("lightning.qubit", wires=N_WIRES, shots=None)
    @qml.qnode(dev, interface="torch", diff_method="adjoint")
    def circuit(angles, affine, rot):
        a = angles.reshape(4, 3, 4, 2)
        for layer in range(N_LAYERS):
            for w in range(N_WIRES):
                t, j = divmod(w, 4)
                u = a[t,layer,j]
                v = (1 + affine[layer,w,:,0])*u + affine[layer,w,:,1]
                qml.RY(v[0], wires=w); qml.RZ(v[1], wires=w)
                qml.Rot(rot[layer,w,0], rot[layer,w,1], rot[layer,w,2], wires=w)
            for t in range(4):
                for j in range(4):
                    qml.CZ(wires=[4*t+j,4*t+(j+1)%4])
            for t in range(4):
                qml.CNOT(wires=[4*t,4*((t+1)%4)+layer])
        obs = [qml.PauliZ(w) for w in range(16)]
        obs += [qml.PauliZ(4*t+j) @ qml.PauliZ(4*t+(j+1)%4) for t in range(4) for j in range(4)]
        obs += [qml.PauliZ(4*t+j) @ qml.PauliZ(4*((t+1)%4)+j) for t in range(4) for j in range(4)]
        return tuple(qml.expval(o) for o in obs)
    return circuit

class QuantumCore(nn.Module):
    def __init__(self, sd=0.035):
        super().__init__()
        self.affine = nn.Parameter(torch.randn(3,16,2,2)*sd)
        self.rot = nn.Parameter(torch.randn(3,16,3)*sd)
        self.qnode = build_qnode()
    def forward(self, angles):
        # No detach/NumPy conversion: gradients also propagate to the angle encoder.
        out = [torch.stack(self.qnode(a, self.affine, self.rot)) for a in angles]
        return torch.stack(out).to(dtype=angles.dtype)

class QMT_PAT(nn.Module):
    def __init__(self, q_sd=.035):
        super().__init__()
        ks = [len(TASKS[t]) for t in TASK_ORDER]
        # Preserve the module construction order of the final training notebook.
        self.angle = nn.ModuleList([nn.Sequential(nn.LayerNorm(512),nn.Linear(512,96),nn.GELU(),nn.Dropout(.1),nn.Linear(96,24),nn.Tanh()) for _ in ks])
        self.readout = nn.ModuleList([nn.Sequential(nn.LayerNorm(48),nn.Linear(48,128),nn.GELU(),nn.LayerNorm(128),nn.Dropout(.3)) for _ in ks])
        self.context = nn.ModuleList([nn.Sequential(nn.Linear(512,128),nn.GELU(),nn.LayerNorm(128),nn.Tanh()) for _ in ks])
        self.correction = nn.ModuleList([nn.Sequential(nn.LayerNorm(256),nn.Linear(256,64),nn.GELU(),nn.Dropout(.3),nn.Linear(64,k)) for k in ks])
        self.helper = nn.ModuleList([nn.Linear(128,k) for k in ks])
        for h in self.correction:
            nn.init.normal_(h[-1].weight, std=.001)
            nn.init.zeros_(h[-1].bias)
        self.core = QuantumCore(sd=q_sd)
    def forward(self, e, anchor_logits):
        g = e.mean(dim=1)
        x = [torch.cat([e[:,i],g],dim=1) for i in range(4)]
        angles = math.pi * torch.cat([self.angle[i](x[i]) for i in range(4)],dim=1)
        obs = self.core(angles)
        q = [h(obs) for h in self.readout]
        d = [self.correction[i](torch.cat([q[i],q[i]*self.context[i](x[i])],dim=1)) for i in range(4)]
        d = [a-a.mean(dim=1,keepdim=True) for a in d]
        return [a+b for a,b in zip(anchor_logits,d)], [h(v) for h,v in zip(self.helper,q)], d, obs

@dataclass(frozen=True)
class Config:
    name: str
    core_lr: float = 3e-4
    classical_lr: float = 3e-4
    warmup: int = 4
    joint_epochs: int = 24
    patience: int = 7
    q_sd: float = .035
    helper_weight: float = .25
    penalty: float = .002

# Fold-specific validation winners from the executed notebook (fixed protocol).
SELECTED_CONFIGS = {
    0: Config("lr_3e-3", core_lr=.003),
    1: Config("lr_3e-4"),
    2: Config("lr_1e-2", core_lr=.01),
    3: Config("lr_1e-2", core_lr=.01),
    4: Config("lr_3e-4"),
}

def focal(logits, y, weights, gamma=1.5, smooth=.02):
    target = F.one_hot(y,logits.shape[1]).to(logits.dtype)*(1-smooth)+smooth/logits.shape[1]
    logp = F.log_softmax(logits,dim=1)
    return -(target*weights[None,:]*(1-logp.exp()).pow(gamma)*logp).sum(1).mean()

def objective(out,y,weights,cfg,warm):
    logits,helper,delta,_ = out
    h = torch.stack([focal(a,y[t],weights[t]) for a,t in zip(helper,TASK_ORDER)]).mean()
    main = torch.stack([focal(a,y[t],weights[t]) for a,t in zip(logits,TASK_ORDER)]).mean()
    penalty = torch.stack([d.square().mean() for d in delta]).mean()
    return h if warm else main+cfg.helper_weight*h+cfg.penalty*penalty
