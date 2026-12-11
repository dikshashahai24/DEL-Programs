"""
PROGRAM 9 - Learned attention pooling for a recurrent classifier (task: Fashion-MNIST as image-patch sequences)
QUESTION: Add learned attention pooling to an LSTM/GRU classifier. Select one task: Fashion-MNIST classification
using image-patch sequences, speech-command recognition using acoustic-feature sequences, or IMDb sentiment
classification. Implement one extension, such as alternative patch ordering, a temporal CNN-GRU hybrid, or
gated attention pooling, and compare against a recurrent baseline.

TASK CHOSEN : Fashion-MNIST, each 28x28 image -> 49 patches of 4x4 pixels (token dim 16) read as a sequence.
BASELINE    : GRU, classify from the last hidden state.
MAIN METHOD : GRU + additive attention pooling   alpha_t = softmax_t( v^T tanh(W h_t) ),  context = sum_t alpha_t h_t
EXTENSIONS  : (E1) gated attention pooling   a_t = v^T ( tanh(W h_t) * sigmoid(U h_t) )
              (E2) alternative patch ordering: row-major / column-major / snake / fixed random permutation
              (E3) temporal CNN-GRU hybrid: Conv1d over the patch sequence before the GRU
SMOKE=1 -> synthetic data, tiny run.  SEEDS=3 for mean+-std.
"""
import os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

SMOKE = os.environ.get("SMOKE") == "1"; SEEDS = int(os.environ.get("SEEDS", "1" if SMOKE else "2"))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]
def seed_all(s): torch.manual_seed(s); np.random.seed(s)

# ------------------------------------------------------------------ data
def load_fmnist(ntr, nte):
    if not SMOKE:
        try:
            from torchvision import datasets
            tr = datasets.FashionMNIST("./data", train=True, download=True); te = datasets.FashionMNIST("./data", train=False, download=True)
            r = np.random.default_rng(0); i = r.permutation(len(tr))[:ntr]; j = r.permutation(len(te))[:nte]
            return tr.data[i].float() / 255, tr.targets[i], te.data[j].float() / 255, te.targets[j], True
        except Exception as e: print("  !! Fashion-MNIST download failed:", repr(e)[:80])
    print("  !! USING SYNTHETIC DATA (smoke test only - numbers are NOT Fashion-MNIST results)")
    g = torch.Generator().manual_seed(0); proto = torch.rand(10, 28, 28, generator=g)
    def mk(n): y = torch.randint(0, 10, (n,), generator=g); return (0.5 * proto[y] + 0.5 * torch.rand(n, 28, 28, generator=g)), y
    a = mk(ntr); b = mk(nte); return a[0], a[1], b[0], b[1], False

NTR, NTE = (600, 200) if SMOKE else ((20000, 5000) if dev.type == "cuda" else (6000, 2000))
Xtr_img, ytr, Xte_img, yte, real = load_fmnist(NTR, NTE); print(f"train {tuple(Xtr_img.shape)} test {tuple(Xte_img.shape)} | real Fashion-MNIST: {real} | device {dev}")
P, G = 4, 7                                        # patch size 4x4, grid 7x7 -> 49 patches
def to_patches(X):                                 # (N,28,28) -> (N,49,16) in ROW-MAJOR order
    X = (X - 0.286) / 0.353
    return X.unfold(1, P, P).unfold(2, P, P).reshape(len(X), G * G, P * P)               # N, 7,7,4,4 -> N,49,16
Ptr, Pte = to_patches(Xtr_img), to_patches(Xte_img)

# ------------------------------------------------------------------ patch orderings (permutations of the 49 patch indices)
idx = np.arange(G * G).reshape(G, G)
def snake():
    r = idx.copy(); r[1::2] = r[1::2, ::-1]; return r.ravel()
ORDERS = {"row-major": idx.ravel(), "column-major": idx.T.ravel(), "snake": snake(), "random (fixed)": np.random.default_rng(0).permutation(G * G)}

# ------------------------------------------------------------------ models
class AttnPool(nn.Module):
    """alpha_t = softmax(v^T tanh(W h_t))   (additive / Bahdanau-style)  ;  gated=True: tanh(W h) * sigmoid(U h)"""
    def __init__(self, H, A=64, gated=False):
        super().__init__(); self.W = nn.Linear(H, A); self.U = nn.Linear(H, A) if gated else None; self.v = nn.Linear(A, 1, bias=False)
    def forward(self, h, mask=None):                              # h: B,T,H
        a = torch.tanh(self.W(h)); a = a * torch.sigmoid(self.U(h)) if self.U is not None else a
        s = self.v(a).squeeze(-1)                                 # B,T scores
        if mask is not None: s = s.masked_fill(~mask, -1e9)       # (for padded sequences; unused here - all patches valid)
        alpha = F.softmax(s, dim=1); return (alpha.unsqueeze(-1) * h).sum(1), alpha

class PatchRNN(nn.Module):
    def __init__(self, pool="last", cell="GRU", H=64, conv=False, gated=False, in_dim=P * P):
        super().__init__(); self.pool = pool
        self.conv = nn.Sequential(nn.Conv1d(in_dim, 32, 3, padding=1), nn.ReLU()) if conv else None
        d = 32 if conv else in_dim
        self.rnn = (nn.GRU if cell == "GRU" else nn.LSTM)(d, H, batch_first=True)
        self.att = AttnPool(H, gated=gated) if pool == "attn" else None; self.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(H, 10))
    def forward(self, x, return_alpha=False):
        if self.conv is not None: x = self.conv(x.transpose(1, 2)).transpose(1, 2)           # local temporal features over neighbouring patches
        h, _ = self.rnn(x); alpha = None
        if self.pool == "last": z = h[:, -1]
        elif self.pool == "mean": z = h.mean(1)
        else: z, alpha = self.att(h)
        out = self.fc(z); return (out, alpha) if return_alpha else out

nparams = lambda m: sum(p.numel() for p in m.parameters())

def run(make, order, seed, epochs):
    seed_all(seed); m = make().to(dev); opt = torch.optim.Adam(m.parameters(), 2e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ordr = torch.tensor(order); Xa, Xb = Ptr[:, ordr], Pte[:, ordr]; t0 = time.time(); losses = []
    for ep in range(epochs):
        m.train(); p = torch.randperm(len(Xa)); tl = 0
        for s in range(0, len(p), 128):
            b = p[s:s + 128]; loss = F.cross_entropy(m(Xa[b].to(dev)), ytr[b].to(dev)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step(); tl += loss.item() * len(b)
        sched.step(); losses.append(tl / len(p))
    m.eval()
    with torch.no_grad(): pr = torch.cat([m(Xb[s:s + 512].to(dev)).argmax(1).cpu() for s in range(0, len(Xb), 512)])
    return {"acc": (pr == yte).float().mean().item(), "f1": f1_score(yte, pr, average="macro"), "time": time.time() - t0, "params": nparams(m), "loss": losses, "model": m}

EP = 2 if SMOKE else 12
def summarize(name, rs):
    a = [r["acc"] for r in rs]; f = [r["f1"] for r in rs]
    print(f"  {name:34s} params={rs[0]['params']:>7,} acc={np.mean(a):.4f}±{np.std(a):.4f} macroF1={np.mean(f):.4f} time={np.mean([r['time'] for r in rs]):.0f}s per run", flush=True)

# ================================================================== EXPERIMENT 1: pooling + extensions (row-major order)
print(f"\n=== 1. Baseline vs attention pooling vs extensions (row-major order, {SEEDS} seed(s), {EP} epochs) ===")
M1 = {
    "GRU (last state)  [BASELINE]":      lambda: PatchRNN("last"),
    "GRU + mean pooling":                lambda: PatchRNN("mean"),
    "GRU + attention pooling":           lambda: PatchRNN("attn"),
    "GRU + GATED attention  [E1]":       lambda: PatchRNN("attn", gated=True),
    "CNN-GRU + attention    [E3]":       lambda: PatchRNN("attn", conv=True),
}
R1 = {}
for n, mk in M1.items(): R1[n] = [run(mk, ORDERS["row-major"], s, EP) for s in range(SEEDS)]; summarize(n, R1[n])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5)); names = list(R1)
ax[0].barh(names, [np.mean([r["acc"] for r in R1[n]]) for n in names], xerr=[np.std([r["acc"] for r in R1[n]]) for n in names]); ax[0].set_title("Test accuracy (mean ± std over seeds)")
ax[0].set_xlim(max(0, min(np.mean([r["acc"] for r in R1[n]]) for n in names) - .05), min(1, max(np.mean([r["acc"] for r in R1[n]]) for n in names) + .02))
for n in names: ax[1].plot(R1[n][0]["loss"], label=n.split("  ")[0])
ax[1].set_title("Training loss (seed 0)"); ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig("p09_pooling_compare.png", dpi=110); plt.show()

# ================================================================== EXPERIMENT 2: patch ordering (extension E2)
print(f"\n=== 2. Alternative patch orderings [E2]: GRU baseline vs GRU+attention ===")
R2 = {}
for on, order in ORDERS.items():
    for mn, mk in [("GRU-last", lambda: PatchRNN("last")), ("GRU+attn", lambda: PatchRNN("attn"))]:
        R2[(on, mn)] = [run(mk, order, s, EP) for s in range(SEEDS)]; summarize(f"{on} / {mn}", R2[(on, mn)])
fig, ax = plt.subplots(figsize=(8, 4.5)); xs = np.arange(len(ORDERS))
for j, mn in enumerate(["GRU-last", "GRU+attn"]):
    ax.bar(xs + (j - .5) * .38, [np.mean([r["acc"] for r in R2[(o, mn)]]) for o in ORDERS], .38, yerr=[np.std([r["acc"] for r in R2[(o, mn)]]) for o in ORDERS], label=mn)
ax.set_xticks(xs); ax.set_xticklabels(list(ORDERS)); ax.set_ylabel("test accuracy"); ax.set_title("Effect of patch ordering"); ax.legend(); ax.grid(alpha=.3, axis="y")
lo = min(np.mean([r["acc"] for r in v]) for v in R2.values()); ax.set_ylim(max(0, lo - .05), 1)
plt.tight_layout(); plt.savefig("p09_ordering.png", dpi=110); plt.show()

# ================================================================== attention visualisation
print("\n=== 3. Where does attention look? (GRU + attention, row-major) ===")
m = R1["GRU + attention pooling"][0]["model"]; m.eval(); ordr = ORDERS["row-major"]
sel = [int(np.where(yte.numpy() == c)[0][0]) for c in range(10)]
with torch.no_grad(): out, alpha = m(Pte[sel][:, torch.tensor(ordr)].to(dev), return_alpha=True)
fig, ax = plt.subplots(3, 10, figsize=(20, 6.5))
for c, i in enumerate(sel):
    amap = np.zeros(G * G); amap[ordr] = alpha[c].cpu().numpy(); amap = amap.reshape(G, G)                   # map attention back onto the 7x7 patch grid
    up = np.kron(amap, np.ones((P, P)))
    ax[0, c].imshow(Xte_img[i], cmap="gray"); ax[0, c].set_title(CLASSES[yte[i]], fontsize=8); ax[1, c].imshow(amap, cmap="hot"); ax[1, c].set_title("alpha (7x7 patches)", fontsize=7)
    ax[2, c].imshow(Xte_img[i], cmap="gray"); ax[2, c].imshow(up, cmap="jet", alpha=.45); ax[2, c].set_title(f"pred {CLASSES[out[c].argmax()]}", fontsize=8, color="g" if out[c].argmax().item() == yte[i] else "r")
    for r in range(3): ax[r, c].axis("off")
plt.tight_layout(); plt.savefig("p09_attention_maps.png", dpi=110); plt.show()
# attention vs time step (is it just 'look at the last step'?)
with torch.no_grad(): _, al = m(Pte[:500][:, torch.tensor(ordr)].to(dev), return_alpha=True)
plt.figure(figsize=(7, 3.5)); plt.plot(al.mean(0).cpu().numpy(), marker="."); plt.xlabel("sequence position (row-major patch)"); plt.ylabel("mean alpha"); plt.title("Average attention weight by position"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("p09_attention_by_position.png", dpi=110); plt.show()
print(f"  mean attention entropy = {-(al * (al + 1e-9).log()).sum(1).mean().item():.3f} (uniform would be {np.log(G*G):.3f}) -> lower = more selective")
print("""
HOW TO WRITE THE RESULT
- Last-state baseline must compress 49 patches into one vector; attention pooling lets the classifier re-read ALL hidden states
  weighted by relevance, giving a direct gradient path to early patches. Report the measured gain (or lack of it) with ± std.
- Gated attention adds a sigmoid gate (multiplicative filter) -> can sharpen selection at the cost of extra parameters.
- Patch ordering changes which pixels are neighbours in time: row-major keeps horizontal locality, column-major vertical, random destroys locality.
""")
