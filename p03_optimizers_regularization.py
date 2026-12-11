"""
PROGRAM 3 - Gradient descent variants, optimizers, regularization, early stopping, residual MLP
QUESTION: Demonstrate batch, stochastic, and mini-batch gradient descent on a small dataset. Using an
MLP on a subset of Fashion-MNIST, compare selected momentum-based and adaptive optimizers with constant
and scheduled learning rates. Investigate overfitting, evaluate dropout, L2 regularization, and data
augmentation, apply early stopping, and compare plain and residual MLPs under controlled training conditions.

PyTorch. Set SMOKE=1 for a fast run with synthetic data (CPU, ~1 min). Real run: Colab T4 or CPU, ~10-15 min.
"""
import os, time, copy
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt

SMOKE = os.environ.get("SMOKE") == "1"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_all(s=0):
    torch.manual_seed(s); np.random.seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

# =============================================================== PART A: GD variants on a small dataset
print("=== A. Batch vs Stochastic vs Mini-batch gradient descent (linear regression, y = 3x + 2 + noise) ===")
rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, 200); y = 3 * x + 2 + rng.normal(0, 0.3, 200)
Xd = np.c_[x, np.ones_like(x)]                                     # add bias column

def gd(mode, lr=0.1, epochs=30, batch=16, seed=0):
    r = np.random.default_rng(seed); w = np.zeros(2); N = len(y); losses = []; updates = 0
    for ep in range(epochs):
        idx = r.permutation(N)
        bs = {"batch": N, "sgd": 1, "mini": batch}[mode]
        for s in range(0, N, bs):
            b = idx[s:s + bs]
            g = 2 * Xd[b].T @ (Xd[b] @ w - y[b]) / len(b)
            w -= lr * g; updates += 1
            if mode == "sgd" and updates % 10 == 0: losses.append(np.mean((Xd @ w - y) ** 2))
        if mode != "sgd": losses.append(np.mean((Xd @ w - y) ** 2))
    return w, losses, updates

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for mode, lr in [("batch", 0.4), ("sgd", 0.02), ("mini", 0.1)]:
    w, L, u = gd(mode, lr)
    print(f"  {mode:6s} lr={lr:<5} final w={np.round(w,3)} (true [3, 2])  updates={u:4d}  final MSE={L[-1]:.4f}")
    ax[0].plot(L, label=f"{mode} ({u} updates)")
ax[0].set_title("Loss curves (SGD sampled every 10 updates)"); ax[0].set_yscale("log"); ax[0].legend(); ax[0].grid(alpha=.3)
# trajectory in weight space
for mode, lr in [("batch", .4), ("sgd", .02), ("mini", .1)]:
    r = np.random.default_rng(0); w = np.array([-2., -2.]); traj = [w.copy()]; N = len(y)
    bs = {"batch": N, "sgd": 1, "mini": 16}[mode]
    for ep in range(3):
        idx = r.permutation(N)
        for s in range(0, N, bs):
            b = idx[s:s + bs]; w = w - lr * 2 * Xd[b].T @ (Xd[b] @ w - y[b]) / len(b); traj.append(w.copy())
    t = np.array(traj); ax[1].plot(t[:, 0], t[:, 1], label=mode, alpha=.8)
ax[1].scatter([3], [2], marker="*", s=200, c="k", label="optimum"); ax[1].set_title("Weight-space trajectory (3 epochs)")
ax[1].set_xlabel("w (slope)"); ax[1].set_ylabel("b"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig("p03_gd_variants.png", dpi=110); plt.show()
print("  Batch: smooth, 1 update/epoch, costly per step. SGD: noisy, many cheap updates. Mini-batch: best trade-off (vectorised + less noise).")

# =============================================================== data
def load_fmnist(n_train, n_test, n_val):
    if not SMOKE:
        try:
            from torchvision import datasets
            tr = datasets.FashionMNIST("./data", train=True, download=True); te = datasets.FashionMNIST("./data", train=False, download=True)
            r = np.random.default_rng(0); i = r.permutation(len(tr))[:n_train + n_val]; j = r.permutation(len(te))[:n_test]
            Xa = tr.data[i].float().div(255).unsqueeze(1); ya = tr.targets[i]
            Xt = te.data[j].float().div(255).unsqueeze(1); yt = te.targets[j]
            return Xa[:n_train], ya[:n_train], Xa[n_train:], ya[n_train:], Xt, yt, True
        except Exception as e:
            print("  !! could not download Fashion-MNIST:", repr(e)[:80])
    print("  !! USING SYNTHETIC DATA (smoke test only - numbers are NOT Fashion-MNIST results)")
    g = torch.Generator().manual_seed(0); proto = torch.randn(10, 1, 28, 28, generator=g)
    def mk(n): y = torch.randint(0, 10, (n,), generator=g); return (0.5 + 0.2 * (proto[y] + 2.5 * torch.randn(n, 1, 28, 28, generator=g))).clamp(0, 1), y
    a = mk(n_train); v = mk(n_val); t = mk(n_test); return a[0], a[1], v[0], v[1], t[0], t[1], False

N_TR, N_VAL, N_TE = (500, 200, 200) if SMOKE else (2000, 1000, 2000)
Xtr, ytr, Xva, yva, Xte, yte, real = load_fmnist(N_TR, N_TE, N_VAL)
MEAN, STD = 0.286, 0.353
norm = lambda X: (X - MEAN) / STD
Xtr, Xva, Xte = [t.to(dev) for t in (Xtr, Xva, Xte)]; ytr, yva, yte = [t.to(dev) for t in (ytr, yva, yte)]
print(f"\nData: train {tuple(Xtr.shape)} val {tuple(Xva.shape)} test {tuple(Xte.shape)} | real Fashion-MNIST: {real} | device: {dev}")

# =============================================================== models / training utils
class MLP(nn.Module):
    def __init__(self, hidden=256, depth=3, p=0.0):
        super().__init__()
        layers, d = [], 784
        for _ in range(depth): layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(p)]; d = hidden
        self.net = nn.Sequential(*layers, nn.Linear(d, 10))
    def forward(self, x): return self.net(norm(x).flatten(1))

class ResBlock(nn.Module):
    def __init__(self, d, p=0.0):
        super().__init__(); self.f = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(p), nn.Linear(d, d))
    def forward(self, x): return F.relu(x + self.f(x))          # skip connection: y = relu(x + F(x))

class ResMLP(nn.Module):
    def __init__(self, hidden=256, blocks=4, p=0.0):
        super().__init__(); self.inp = nn.Linear(784, hidden); self.blocks = nn.Sequential(*[ResBlock(hidden, p) for _ in range(blocks)]); self.out = nn.Linear(hidden, 10)
    def forward(self, x): return self.out(self.blocks(F.relu(self.inp(norm(x).flatten(1)))))

class PlainDeep(nn.Module):           # same layer count as ResMLP, but NO skip connections
    def __init__(self, hidden=256, blocks=4, p=0.0):
        super().__init__(); L = [nn.Linear(784, hidden), nn.ReLU()]
        for _ in range(blocks): L += [nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, hidden), nn.ReLU()]
        self.net = nn.Sequential(*L, nn.Linear(hidden, 10))
    def forward(self, x): return self.net(norm(x).flatten(1))

def augment(x):                        # random shift (<=2px) + horizontal flip + small noise, on-the-fly
    B = x.size(0)
    dx, dy = np.random.randint(-2, 3, 2)
    x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    return (x + 0.02 * torch.randn_like(x)).clamp(0, 1)

@torch.no_grad()
def evaluate(model, X, y):
    model.eval(); out = model(X); return F.cross_entropy(out, y).item(), (out.argmax(1) == y).float().mean().item()

def train(model, opt, epochs, batch=64, sched=None, aug=False, patience=None, seed=0, quiet=True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    H = {"tr_loss": [], "tr_acc": [], "va_loss": [], "va_acc": [], "lr": []}
    best, best_state, bad, best_ep = 1e9, None, 0, 0
    for ep in range(epochs):
        model.train(); idx = torch.randperm(len(Xtr), generator=g).to(dev)
        for s in range(0, len(Xtr), batch):
            b = idx[s:s + batch]; xb = Xtr[b]; xb = augment(xb) if aug else xb
            loss = F.cross_entropy(model(xb), ytr[b]); opt.zero_grad(); loss.backward(); opt.step()
        if sched: sched.step()
        tl, ta = evaluate(model, Xtr, ytr); vl, va = evaluate(model, Xva, yva)
        for k, v in zip(H, (tl, ta, vl, va, opt.param_groups[0]["lr"])): H[k].append(v)
        if patience is not None:
            if vl < best - 1e-4: best, best_state, bad, best_ep = vl, copy.deepcopy(model.state_dict()), 0, ep
            else:
                bad += 1
                if bad >= patience: break
    if patience is not None and best_state is not None: model.load_state_dict(best_state); H["best_epoch"] = best_ep + 1; H["stopped_at"] = ep + 1
    return H

EP = 4 if SMOKE else 30
count = lambda m: sum(p.numel() for p in m.parameters())

# =============================================================== PART B: optimizers
print("\n=== B. Optimizers (MLP 784-256-256-256-10), constant LR ===")
OPTS = {
    "SGD":             lambda p, lr: torch.optim.SGD(p, lr=lr),
    "SGD+Momentum":    lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=0.9),
    "SGD+Nesterov":    lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=0.9, nesterov=True),
    "RMSprop":         lambda p, lr: torch.optim.RMSprop(p, lr=lr),
    "Adam":            lambda p, lr: torch.optim.Adam(p, lr=lr),
    "AdamW":           lambda p, lr: torch.optim.AdamW(p, lr=lr, weight_decay=1e-2),
}
LRS = {"SGD": 0.05, "SGD+Momentum": 0.01, "SGD+Nesterov": 0.01, "RMSprop": 1e-3, "Adam": 1e-3, "AdamW": 1e-3}
resB = {}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for name, mk in OPTS.items():
    seed_all(0); m = MLP().to(dev); H = train(m, mk(m.parameters(), LRS[name]), EP)
    resB[name] = H; _, te = evaluate(m, Xte, yte)
    print(f"  {name:13s} lr={LRS[name]:<6} train_loss={H['tr_loss'][-1]:.4f} val_acc={H['va_acc'][-1]:.4f} test_acc={te:.4f}")
    ax[0].plot(H["tr_loss"], label=name); ax[1].plot(H["va_acc"], label=name)
ax[0].set_title("Training loss (constant LR)"); ax[1].set_title("Validation accuracy")
for a in ax: a.legend(); a.grid(alpha=.3); a.set_xlabel("epoch")
plt.tight_layout(); plt.savefig("p03_optimizers.png", dpi=110); plt.show()

print("\n=== B2. Constant vs scheduled learning rate (Adam and SGD+Momentum) ===")
SCHED = {
    "constant": lambda o: None,
    "StepLR":   lambda o: torch.optim.lr_scheduler.StepLR(o, step_size=max(1, EP // 3), gamma=0.3),
    "Cosine":   lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=EP),
    "ExpDecay": lambda o: torch.optim.lr_scheduler.ExponentialLR(o, gamma=0.9),
}
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for r_, oname in enumerate(["Adam", "SGD+Momentum"]):
    for sname, mk in SCHED.items():
        seed_all(0); m = MLP().to(dev); o = OPTS[oname](m.parameters(), LRS[oname]); H = train(m, o, EP, sched=mk(o)); _, te = evaluate(m, Xte, yte)
        print(f"  {oname:13s} {sname:9s} val_acc={H['va_acc'][-1]:.4f} test_acc={te:.4f} final_lr={H['lr'][-1]:.2e}")
        ax[r_, 0].plot(H["lr"], label=sname); ax[r_, 1].plot(H["va_loss"], label=sname)
    ax[r_, 0].set_title(f"{oname}: learning rate"); ax[r_, 1].set_title(f"{oname}: validation loss")
    for a in ax[r_]: a.legend(); a.grid(alpha=.3); a.set_xlabel("epoch")
plt.tight_layout(); plt.savefig("p03_schedules.png", dpi=110); plt.show()

# =============================================================== PART C: overfitting + regularization
print("\n=== C. Overfitting and regularization (large MLP, small train set, Adam lr=1e-3, long training) ===")
EP_L = 6 if SMOKE else 60
CFG = {
    "baseline":       dict(p=0.0, wd=0.0,  aug=False),
    "dropout 0.5":    dict(p=0.5, wd=0.0,  aug=False),
    "L2 (wd=1e-3)":   dict(p=0.0, wd=1e-3, aug=False),     # L2 via Adam's coupled weight_decay
    "augmentation":   dict(p=0.0, wd=0.0,  aug=True),
    "all combined":   dict(p=0.3, wd=1e-4, aug=True),
}
resC = {}; fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
for name, c in CFG.items():
    seed_all(0); m = MLP(hidden=512, depth=3, p=c["p"]).to(dev)
    o = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=c["wd"]); H = train(m, o, EP_L, aug=c["aug"]); _, te = evaluate(m, Xte, yte)
    resC[name] = H; gap = H["tr_acc"][-1] - H["va_acc"][-1]
    print(f"  {name:14s} train_acc={H['tr_acc'][-1]:.3f} val_acc={H['va_acc'][-1]:.3f} gap={gap:+.3f} best_val_loss={min(H['va_loss']):.3f} test_acc={te:.4f}")
    ax[0].plot(H["va_loss"], label=name); ax[1].plot(H["va_acc"], label=name); ax[2].plot(np.array(H["tr_acc"]) - np.array(H["va_acc"]), label=name)
ax[0].set_title("Validation loss (rises when overfitting)"); ax[1].set_title("Validation accuracy"); ax[2].set_title("Generalisation gap (train acc - val acc)")
for a in ax: a.legend(); a.grid(alpha=.3); a.set_xlabel("epoch")
plt.tight_layout(); plt.savefig("p03_regularization.png", dpi=110); plt.show()

# =============================================================== PART D: early stopping
print("\n=== D. Early stopping (patience=5, restore best weights) on the overfitting baseline ===")
seed_all(0); m = MLP(hidden=512, depth=3).to(dev); o = torch.optim.Adam(m.parameters(), lr=1e-3)
H = train(m, o, EP_L, patience=3 if SMOKE else 5); _, te = evaluate(m, Xte, yte)
print(f"  stopped at epoch {H['stopped_at']} / {EP_L}; best epoch = {H['best_epoch']}; val_loss history min = {min(H['va_loss']):.4f}; TEST acc (best weights) = {te:.4f}")
plt.figure(figsize=(7, 4)); plt.plot(H["tr_loss"], label="train loss"); plt.plot(H["va_loss"], label="val loss")
plt.axvline(H["best_epoch"] - 1, c="g", ls="--", label="best epoch (restored)"); plt.legend(); plt.xlabel("epoch"); plt.title("Early stopping"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("p03_early_stopping.png", dpi=110); plt.show()

# =============================================================== PART E: plain vs residual MLP
print("\n=== E. Plain deep MLP vs Residual MLP (same width, same depth, same optimizer/seed/epochs) ===")
resE = {}; fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for blocks in [2, 8]:
    for nm, cls in [("plain", PlainDeep), ("residual", ResMLP)]:
        seed_all(0); m = cls(hidden=256, blocks=blocks).to(dev)
        o = torch.optim.SGD(m.parameters(), lr=0.02, momentum=0.9); t0 = time.time(); H = train(m, o, EP); _, te = evaluate(m, Xte, yte)
        key = f"{nm}-{2*blocks+2}layers"; resE[key] = H
        print(f"  {key:20s} params={count(m):7d} train_loss={H['tr_loss'][-1]:.4f} val_acc={H['va_acc'][-1]:.4f} test_acc={te:.4f} time={time.time()-t0:.1f}s")
        ax[0].plot(H["tr_loss"], label=key, ls="-" if nm == "residual" else "--"); ax[1].plot(H["va_acc"], label=key, ls="-" if nm == "residual" else "--")
ax[0].set_title("Training loss"); ax[1].set_title("Validation accuracy")
for a in ax: a.legend(); a.grid(alpha=.3); a.set_xlabel("epoch")
plt.tight_layout(); plt.savefig("p03_plain_vs_residual.png", dpi=110); plt.show()

print("""
CONCLUSIONS
- Mini-batch GD: vectorised and less noisy than SGD; batch GD is smooth but 1 update/epoch.
- Momentum/Adam usually reach lower loss faster than plain SGD for the same epochs; Adam is least sensitive to LR.
- LR schedules (step / cosine) reduce the LR late in training -> smoother convergence and often a better final val loss.
- Small data + big net => train acc >> val acc and val loss rises: overfitting. Dropout, L2, augmentation each shrink the gap; combined is best/most stable.
- Early stopping picks the epoch with the lowest validation loss and restores those weights.
- Skip connections give the gradient a short path (dy/dx = 1 + dF/dx); the benefit shows more as depth grows.
  (Report whatever YOUR numbers show - on a small subset the differences between settings can be small.)
""")
