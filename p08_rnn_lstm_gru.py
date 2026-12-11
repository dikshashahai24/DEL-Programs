"""
PROGRAM 8 - SimpleRNN vs LSTM vs GRU: memory task, vanishing/exploding gradients, clipping, stacked/bidirectional sentiment model
QUESTION: Compare SimpleRNN, LSTM, and GRU on a synthetic memory task. Investigate vanishing/exploding
gradients and gradient clipping. Extend a sentiment classifier to stacked or bidirectional recurrent layers,
with masking for padded sequences. Compare performance, parameter count, and training time.

Install (Colab): pip install -q datasets
SMOKE=1 -> synthetic data + tiny sizes.
"""
import os, re, time, random
from collections import Counter
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import matplotlib.pyplot as plt

SMOKE = os.environ.get("SMOKE") == "1"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def seed_all(s=0): torch.manual_seed(s); np.random.seed(s); random.seed(s)
nparams = lambda m: sum(p.numel() for p in m.parameters())
CELLS = {"SimpleRNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}

# =============================================================== PART A: synthetic memory task
"""
First-symbol recall: the sequence is [s, d_1, d_2, ..., d_{T-1}] where s in {0..3} is the symbol to remember and the d_i are
random distractor symbols from {4..9}. The label is s. To succeed, information must survive T-1 time steps => tests long-term memory.
Chance accuracy = 25 %.
"""
def make_memory_batch(B, T, device=dev):
    s = torch.randint(0, 4, (B,), device=device); d = torch.randint(4, 10, (B, T - 1), device=device)
    return F.one_hot(torch.cat([s[:, None], d], 1), 10).float(), s

class SeqClassifier(nn.Module):
    def __init__(self, cell, in_dim=10, H=32, out=4, nonlinearity=None):
        super().__init__(); kw = {"nonlinearity": nonlinearity} if (cell == "SimpleRNN" and nonlinearity) else {}
        self.rnn = CELLS[cell](in_dim, H, batch_first=True, **kw); self.fc = nn.Linear(H, out)
    def forward(self, x, return_seq=False):
        o, _ = self.rnn(x); return (self.fc(o[:, -1]), o) if return_seq else self.fc(o[:, -1])

def train_memory(cell, T, steps, B=64, lr=3e-3, clip=None, H=32, seed=0, nonlinearity=None, init_scale=None, log_every=0, forget_bias=1.0):
    seed_all(seed); m = SeqClassifier(cell, H=H, nonlinearity=nonlinearity).to(dev)
    if cell == "LSTM" and forget_bias is not None:                       # standard LSTM trick: start with forget gate ~open (bias 1)
        with torch.no_grad(): m.rnn.bias_ih_l0[H:2 * H] = forget_bias
    if init_scale is not None:                                          # rescale recurrent weights (orthogonal * scale)
        with torch.no_grad():
            for n, p in m.rnn.named_parameters():
                if "weight_hh" in n:
                    for k in range(0, p.shape[0], H): p[k:k + H] = torch.linalg.qr(torch.randn(H, H))[0].to(dev) * init_scale
    opt = torch.optim.Adam(m.parameters(), lr=lr); loss_h, gn_h, t0 = [], [], time.time()
    for it in range(steps):
        x, y = make_memory_batch(B, T); loss = F.cross_entropy(m(x), y); opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), clip if clip else float("inf")).item()          # returns the pre-clip norm
        if clip is None or np.isfinite(gn): opt.step()
        loss_h.append(loss.item()); gn_h.append(gn)
        if log_every and (it + 1) % log_every == 0: print(f"     step {it+1} loss={np.mean(loss_h[-log_every:]):.3f}")
    m.eval()
    with torch.no_grad(): x, y = make_memory_batch(2000, T); acc = (m(x).argmax(1) == y).float().mean().item()
    return {"model": m, "loss": loss_h, "gn": gn_h, "acc": acc, "time": time.time() - t0, "params": nparams(m)}

SEEDS = int(os.environ.get("SEEDS", "3"))
print(f"=== A. Memory task: accuracy vs sequence length (chance = 25%), mean +- std over {SEEDS} seeds ===")
TS = [5, 15] if SMOKE else [10, 25, 50]; STEPS = 30 if SMOKE else 2500
resA = {c: [] for c in CELLS}; timeA = {c: [] for c in CELLS}; stdA = {c: [] for c in CELLS}; params = {}
print(f"{'T':>4s} | " + " | ".join(f"{c:^30s}" for c in CELLS))
for T in TS:
    row = []
    for c in CELLS:
        rs_ = [train_memory(c, T, STEPS, seed=sd) for sd in range(SEEDS)]; a_ = [r["acc"] for r in rs_]; params[c] = rs_[0]["params"]
        resA[c].append(np.mean(a_)); stdA[c].append(np.std(a_)); timeA[c].append(np.mean([r["time"] for r in rs_]))
        row.append(f"acc={np.mean(a_):.3f}±{np.std(a_):.3f} ({timeA[c][-1]:3.0f}s) runs={[round(x,2) for x in a_]}")
    print(f"{T:>4d} | " + " | ".join(f"{x:^30s}" for x in row), flush=True)
print("  parameters:", params)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for c in CELLS: ax[0].errorbar(TS, resA[c], yerr=stdA[c], marker="o", capsize=3, label=c); ax[1].plot(TS, timeA[c], marker="o", label=c)
ax[0].axhline(.25, c="gray", ls=":", label="chance"); ax[0].set_title("Accuracy vs sequence length"); ax[1].set_title("Training time (s)")
for a in ax: a.set_xlabel("sequence length T"); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("p08_memory_task.png", dpi=110); plt.show()

# =============================================================== PART B: vanishing / exploding gradients
print("\n=== B. Gradient norm  ||dL/dh_t||  per time step (T=100, at initialisation) ===")
def grad_per_step(cell, T=100, nonlinearity=None, init_scale=None, H=32, seed=0, forget_bias=None):
    """Unroll with *Cell modules so every hidden state h_t is a tensor we can call retain_grad() on -> dL/dh_t."""
    seed_all(seed)
    c = {"SimpleRNN": lambda: nn.RNNCell(10, H, nonlinearity=nonlinearity or "tanh"), "LSTM": lambda: nn.LSTMCell(10, H), "GRU": lambda: nn.GRUCell(10, H)}[cell]().to(dev).double()
    fc = nn.Linear(H, 4).to(dev).double()          # float64 so that tiny gradients do not underflow to 0
    if forget_bias is not None:
        with torch.no_grad(): c.bias_ih[H:2 * H] = forget_bias; c.bias_hh[H:2 * H] = 0          # LSTM gate order: i, f, g, o
    if init_scale is not None:
        with torch.no_grad():
            for k in range(0, c.weight_hh.shape[0], H): c.weight_hh[k:k + H] = torch.linalg.qr(torch.randn(H, H))[0].to(dev) * init_scale
    x, y = make_memory_batch(64, T); x = x.double(); h = torch.zeros(64, H, device=dev, dtype=torch.float64); cs = torch.zeros_like(h); hs = []
    for t in range(T):
        if cell == "LSTM": h, cs = c(x[:, t], (h, cs))
        else: h = c(x[:, t], h)
        h.retain_grad(); hs.append(h)
    F.cross_entropy(fc(h), y).backward()
    return torch.stack([hh.grad.norm(dim=1).mean() for hh in hs]).cpu().numpy()          # ||dL/dh_t||, averaged over batch

TG = 30 if SMOKE else 100
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for c, kw in [("SimpleRNN", {}), ("LSTM", {}), ("LSTM", {"forget_bias": 1.0}), ("GRU", {})]:
    lab = c + (" (forget bias=1)" if kw else ""); g = grad_per_step(c, TG, **kw); ax[0].semilogy(g + 1e-300, label=lab)
    print(f"  {lab:22s} grad at t=0 / t=T-1 = {g[0]:.2e} / {g[-1]:.2e}  (ratio {g[0]/g[-1]:.2e})")
ax[0].set_title("Vanishing gradient: gradient reaching early time steps"); ax[0].set_xlabel("time step t"); ax[0].set_ylabel("||dL/dh_t||"); ax[0].legend(); ax[0].grid(alpha=.3, which="both")
for sc in [0.5, 0.9, 1.0, 1.5, 2.0]:
    g = grad_per_step("SimpleRNN", TG, nonlinearity="relu", init_scale=sc); ax[1].semilogy(g + 1e-300, label=f"spectral radius {sc}")
    print(f"  SimpleRNN(ReLU) Whh scale {sc}: grad t=0 / t=T-1 = {g[0]:.2e} / {g[-1]:.2e}")
ax[1].set_title("Exploding/vanishing vs recurrent weight scale (SimpleRNN, ReLU)"); ax[1].set_xlabel("time step t"); ax[1].legend(); ax[1].grid(alpha=.3, which="both")
plt.tight_layout(); plt.savefig("p08_gradient_flow.png", dpi=110); plt.show()

# =============================================================== PART C: gradient clipping
print("\n=== C. Gradient clipping (SimpleRNN-ReLU, recurrent scale 1.4, T=40, Adam lr 3e-3) ===")
TC, SC = (15, 40) if SMOKE else (40, 600)
fig, ax = plt.subplots(1, 3, figsize=(17, 4)); resC = {}
for name, clip in [("no clipping", None), ("clip norm = 1.0", 1.0)]:
    r = train_memory("SimpleRNN", TC, SC, nonlinearity="relu", init_scale=1.4, clip=clip); resC[name] = r
    gn = np.array(r["gn"]); print(f"  {name:16s}: max grad-norm seen = {np.nanmax(gn):.2e} | final-50-step mean loss = {np.nanmean(r['loss'][-50:]):.3f} | acc = {r['acc']:.3f} | NaN/inf steps = {int((~np.isfinite(r['loss'])).sum())}")
    ax[0].plot(gn, label=name); ax[1].plot(np.convolve(np.nan_to_num(r["loss"], nan=5, posinf=5), np.ones(10) / 10, mode="valid"), label=name)
ax[0].set_yscale("log"); ax[0].set_title("Gradient norm before clipping (log)"); ax[1].set_title("Training loss (moving avg)")
ax[2].bar(list(resC), [resC[k]["acc"] for k in resC]); ax[2].set_title("Final accuracy"); ax[2].axhline(.25, c="gray", ls=":")
for a in ax[:2]: a.set_xlabel("step"); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("p08_clipping.png", dpi=110); plt.show()
print("  Clipping rescales the gradient vector to norm<=c when it is larger: direction kept, step size bounded -> stops explosions (it does NOT fix vanishing gradients).")

# =============================================================== PART D: sentiment classification (IMDb)
print("\n=== D. Sentiment: SimpleRNN/LSTM/GRU, stacked, bidirectional, with/without padding mask ===")
def load_imdb(ntr, nte):
    if not SMOKE:
        for name in ("stanfordnlp/imdb", "imdb"):
            try:
                from datasets import load_dataset
                ds = load_dataset(name); tr = ds["train"].shuffle(seed=0).select(range(ntr)); te = ds["test"].shuffle(seed=0).select(range(nte))
                return list(tr["text"]), list(tr["label"]), list(te["text"]), list(te["label"]), True
            except Exception as e: print(f"  load_dataset({name}) failed:", repr(e)[:70])
    print("  !! USING SYNTHETIC REVIEWS (smoke test only - numbers are NOT IMDb results)")
    r = random.Random(0); pos = "great good excellent loved wonderful best amazing fun".split(); neg = "bad awful terrible hated boring worst waste dull".split(); neu = "the movie film plot was and a of actor scene story".split()
    def mk(n):
        X, y = [], []
        for _ in range(n):
            lab = r.randrange(2); L = r.randint(8, 60); X.append(" ".join(r.choice(pos if lab else neg) if r.random() < .15 else r.choice(neu) for _ in range(L))); y.append(lab)
        return X, y
    a = mk(ntr); b = mk(nte); return a[0], a[1], b[0], b[1], False

NTR, NTE = (400, 150) if SMOKE else ((12000, 3000) if dev.type == "cuda" else (5000, 1500)); MAXLEN = 40 if SMOKE else 200
Xt, yt, Xe, ye, real = load_imdb(NTR, NTE); print(f"  train {len(Xt)} test {len(Xe)} | real IMDb: {real}")
tok = lambda s: re.findall(r"[a-z0-9']+|[!?]", re.sub(r"<[^>]+>", " ", s.lower()))
cnt = Counter(w for t in Xt for w in tok(t)); vocab = ["<pad>", "<unk>"] + [w for w, c in cnt.most_common(20000) if c >= 2]; w2i = {w: i for i, w in enumerate(vocab)}
def encode(texts):
    ids = [[w2i.get(w, 1) for w in tok(t)][:MAXLEN] or [1] for t in texts]; L = torch.tensor([len(i) for i in ids]); X = torch.zeros(len(ids), MAXLEN, dtype=torch.long)
    for i, s in enumerate(ids): X[i, :len(s)] = torch.tensor(s)
    return X, L
Xtr_ids, Ltr = encode(Xt); Xte_ids, Lte = encode(Xe); ytr_t, yte_t = torch.tensor(yt), torch.tensor(ye); print(f"  vocab {len(vocab)}, mean length {Ltr.float().mean():.0f}, max len {MAXLEN}")

class SentimentRNN(nn.Module):
    def __init__(self, V, cell="LSTM", layers=1, bidir=False, masked=True, E=100, H=128, drop=0.3):
        super().__init__(); self.masked, self.bidir = masked, bidir
        self.emb = nn.Embedding(V, E, padding_idx=0); self.rnn = CELLS[cell](E, H, num_layers=layers, batch_first=True, bidirectional=bidir, dropout=drop if layers > 1 else 0.0)
        self.drop = nn.Dropout(drop); self.fc = nn.Linear(H * (2 if bidir else 1), 2); self.cell = cell
    def forward(self, x, lens):
        e = self.drop(self.emb(x))
        if self.masked:    # MASKING: packed sequences make the RNN skip padded positions; h_n is the state at the TRUE last token
            _, h = self.rnn(pack_padded_sequence(e, lens.cpu(), batch_first=True, enforce_sorted=False)); h = h[0] if self.cell == "LSTM" else h
            feat = torch.cat([h[-2], h[-1]], 1) if self.bidir else h[-1]
        else:              # NO masking: RNN runs over the padding and we read the last time step (which is padding)
            o, _ = self.rnn(e); feat = o[:, -1]
        return self.fc(self.drop(feat))

@torch.no_grad()
def ev(m, X, L, y, bs=256):
    m.eval(); pr = torch.cat([m(X[s:s + bs].to(dev), L[s:s + bs]).argmax(1).cpu() for s in range(0, len(X), bs)]); return (pr == y).float().mean().item()

def train_sent(cfg, epochs, seed=0):
    seed_all(seed); m = SentimentRNN(len(vocab), **cfg).to(dev); opt = torch.optim.Adam(m.parameters(), 2e-3); t0 = time.time(); H = {"loss": [], "te": []}
    for ep in range(epochs):
        m.train(); p = torch.randperm(len(Xtr_ids)); tl = 0
        for s in range(0, len(p), 64):
            b = p[s:s + 64]; loss = F.cross_entropy(m(Xtr_ids[b].to(dev), Ltr[b]), ytr_t[b].to(dev)); opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step(); tl += loss.item() * len(b)
        H["loss"].append(tl / len(p)); H["te"].append(ev(m, Xte_ids, Lte, yte_t))
    return m, H, time.time() - t0

EPS = 2 if SMOKE else 4
CONFIGS = {
    "SimpleRNN  1L uni":          dict(cell="SimpleRNN"),
    "GRU        1L uni":          dict(cell="GRU"),
    "LSTM       1L uni":          dict(cell="LSTM"),
    "LSTM       2L stacked":      dict(cell="LSTM", layers=2),
    "LSTM       1L bidirectional": dict(cell="LSTM", bidir=True),
    "GRU        1L bidirectional": dict(cell="GRU", bidir=True),
    "LSTM       1L uni NO MASK":  dict(cell="LSTM", masked=False),
}
resD = {}
print(f"\n{'model':26s}{'params':>10s}{'train s':>9s}{'s/epoch':>9s}{'test acc':>10s}")
for name, cfg in CONFIGS.items():
    m, H, t = train_sent(cfg, EPS); resD[name] = (H, t, nparams(m))
    print(f"{name:26s}{nparams(m):>10,}{t:>9.0f}{t/EPS:>9.1f}{H['te'][-1]:>10.4f}")
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5)); names = list(resD)
for n in names: ax[0].plot(resD[n][0]["te"], marker="o", label=n)
ax[0].set_title("Test accuracy per epoch"); ax[0].legend(fontsize=7); ax[0].set_xlabel("epoch"); ax[0].grid(alpha=.3)
ax[1].barh(names, [resD[n][0]["te"][-1] for n in names]); ax[1].set_title("Final test accuracy"); ax[1].set_xlim(.4, 1)
ax[2].barh(names, [resD[n][1] for n in names], color="C1"); ax[2].set_title("Training time (s)")
plt.tight_layout(); plt.savefig("p08_sentiment_compare.png", dpi=110); plt.show()
print("""
CONCLUSIONS
- Memory task: in theory SimpleRNN loses the first symbol as T grows (vanishing gradient) while LSTM/GRU keep it via gates / additive cell-state path.
  In practice results vary by seed (see the per-seed list) - report mean+-std and discuss honestly; do not claim more than your table shows.
- Gradient plot: tanh/ReLU RNN gradients scale like (spectral radius * tanh')^T -> <1 vanishes, >1 explodes; clipping fixes explosion only.
- Params: LSTM has 4 gate blocks, GRU 3, SimpleRNN 1 (per direction, per layer) -> LSTM > GRU > RNN; bidirectional doubles, stacked adds a layer.
- Masking: packed sequences stop the RNN reading <pad>; without it the final state is computed after many padding steps and the model degrades.
  (Quote YOUR measured numbers from the tables above.)
""")
