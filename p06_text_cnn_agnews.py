"""
PROGRAM 6 - Multi-kernel 1D CNN for AG News + student-designed extension + ablation
QUESTION: Build a multi-kernel 1D CNN for AG News text classification and compare it with a mean-pooled
embedding baseline. Implement one student-designed extension, such as character-word feature fusion,
gated convolution, or robustness to spelling errors. Evaluate the contribution of the extension through an ablation.

MY EXTENSION: character-word feature fusion (+ robustness to spelling errors).
  - word branch : multi-kernel (2,3,4,5) 1D CNN over word embeddings
  - char branch : multi-kernel (3,5,7) 1D CNN over raw characters (tolerates typos / OOV words)
  - fusion      : concatenate both max-pooled feature vectors -> dropout -> linear
  - ablation    : word-only / char-only / fusion / fusion + spelling-noise training, evaluated on CLEAN and NOISY test text.

Install (Colab): pip install -q datasets scikit-learn
SMOKE=1 -> synthetic text, tiny run.  SEEDS=3 for mean+-std over 3 seeds (recommended for the final report).
"""
import os, re, time, random
from collections import Counter
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

SMOKE = os.environ.get("SMOKE") == "1"; SEEDS = int(os.environ.get("SEEDS", "1"))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = ["World", "Sports", "Business", "Sci/Tech"]

# ------------------------------------------------------------------ data
def load_agnews(n_train, n_test):
    if not SMOKE:
        for name in ("fancyzhx/ag_news", "ag_news"):
            try:
                from datasets import load_dataset
                ds = load_dataset(name); tr = ds["train"].shuffle(seed=0).select(range(n_train)); te = ds["test"].shuffle(seed=0).select(range(n_test))
                return list(tr["text"]), list(tr["label"]), list(te["text"]), list(te["label"]), True
            except Exception as e: print(f"  load_dataset({name}) failed:", repr(e)[:70])
    print("  !! USING SYNTHETIC TEXT (smoke test only - numbers are NOT AG News results)")
    r = random.Random(0); common = "the a of to in and for on with said new after over report today".split()
    topic = [[f"w{c}x{i}" for i in range(60)] for c in range(4)]
    def mk(n):
        X, y = [], []
        for _ in range(n):
            c = r.randrange(4); X.append(" ".join(r.choice(topic[c]) if r.random() < .35 else r.choice(common) for _ in range(30))); y.append(c)
        return X, y
    a = mk(n_train); b = mk(n_test); return a[0], a[1], b[0], b[1], False

N_TR, N_TE = (600, 200) if SMOKE else ((30000 if dev.type == "cuda" else 12000), 4000)
Xtr_t, ytr_l, Xte_t, yte_l, real = load_agnews(N_TR, N_TE)
print(f"train {len(Xtr_t)} test {len(Xte_t)} | real AG News: {real} | device {dev}\nexample: {Xtr_t[0][:120]!r} -> {LABELS[ytr_l[0]]}")

# ------------------------------------------------------------------ tokenisation (words + characters)
tok = lambda s: re.findall(r"[a-z0-9']+|[^\sa-z0-9']", s.lower())
cnt = Counter(w for t in Xtr_t for w in tok(t)); VOCAB = ["<pad>", "<unk>"] + [w for w, c in cnt.most_common(20000) if c >= 2]; w2i = {w: i for i, w in enumerate(VOCAB)}
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 -,;.!?:'\"/\\|_@#$%^&*~`+-=<>()[]{}"; c2i = {c: i + 2 for i, c in enumerate(CHARS)}     # 0 pad, 1 unk
MAXW, MAXC = 64, 256

def encode(texts):
    W = torch.zeros(len(texts), MAXW, dtype=torch.long); C = torch.zeros(len(texts), MAXC, dtype=torch.long)
    for i, t in enumerate(texts):
        ids = [w2i.get(w, 1) for w in tok(t)][:MAXW]; W[i, :len(ids)] = torch.tensor(ids)
        ch = [c2i.get(c, 1) for c in t.lower()][:MAXC]; C[i, :len(ch)] = torch.tensor(ch)
    return W, C

def add_typos(text, p=0.15, seed=None):
    """Spelling-noise: each word (len>3) is corrupted with prob p by swap / delete / duplicate / substitute a character."""
    r = random.Random(seed); out = []
    for w in text.split(" "):
        if len(w) > 3 and r.random() < p:
            i = r.randrange(1, len(w) - 1); op = r.choice(["swap", "del", "dup", "sub"])
            if op == "swap": w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == "del": w = w[:i] + w[i + 1:]
            elif op == "dup": w = w[:i] + w[i] + w[i:]
            else: w = w[:i] + r.choice("abcdefghijklmnopqrstuvwxyz") + w[i + 1:]
        out.append(w)
    return " ".join(out)

print("typo example:", add_typos(Xtr_t[0], 0.3, seed=1)[:120])
Wtr, Ctr = encode(Xtr_t); ytr = torch.tensor(ytr_l)
TEST = {"clean": encode(Xte_t)}
for p in (0.15, 0.30): TEST[f"noisy p={p}"] = encode([add_typos(t, p, seed=i) for i, t in enumerate(Xte_t)])
yte = torch.tensor(yte_l)
Wtr_n, Ctr_n = encode([add_typos(t, 0.15, seed=10_000 + i) for i, t in enumerate(Xtr_t)])      # noisy copy of train (for noise-aware training)

# ------------------------------------------------------------------ models
class MeanPoolBaseline(nn.Module):
    """Bag-of-embeddings: average the embeddings of non-pad tokens -> linear."""
    def __init__(self, V, d=128):
        super().__init__(); self.emb = nn.Embedding(V, d, padding_idx=0); self.fc = nn.Linear(d, 4)
    def forward(self, w, c):
        m = (w != 0).unsqueeze(-1).float(); e = self.emb(w) * m
        return self.fc(e.sum(1) / m.sum(1).clamp(min=1))

class TextCNN(nn.Module):
    """Multi-kernel 1D CNN. use_word / use_char select the branches (-> ablation)."""
    def __init__(self, V, nc, use_word=True, use_char=False, d=128, nf=100, ks=(2, 3, 4, 5), cd=32, cnf=64, cks=(3, 5, 7), p=0.5):
        super().__init__(); self.uw, self.uc = use_word, use_char; out = 0
        if use_word:
            self.emb = nn.Embedding(V, d, padding_idx=0); self.convs = nn.ModuleList([nn.Conv1d(d, nf, k) for k in ks]); out += nf * len(ks)
        if use_char:
            self.cemb = nn.Embedding(nc, cd, padding_idx=0); self.cconvs = nn.ModuleList([nn.Conv1d(cd, cnf, k) for k in cks]); out += cnf * len(cks)
        self.drop = nn.Dropout(p); self.fc = nn.Linear(out, 4)
    def forward(self, w, c):
        feats = []
        if self.uw:
            e = self.emb(w).transpose(1, 2)                                     # B, d, L
            feats += [F.relu(cv(e)).max(dim=2).values for cv in self.convs]     # max-over-time pooling for each kernel size
        if self.uc:
            e = self.cemb(c).transpose(1, 2); feats += [F.relu(cv(e)).max(dim=2).values for cv in self.cconvs]
        return self.fc(self.drop(torch.cat(feats, 1)))

# ------------------------------------------------------------------ train / eval
@torch.no_grad()
def predict(model, W, C, bs=512):
    model.eval(); return torch.cat([model(W[s:s + bs].to(dev), C[s:s + bs].to(dev)).argmax(1).cpu() for s in range(0, len(W), bs)])

def run(make_model, noise_train=False, epochs=None, seed=0):
    torch.manual_seed(seed); np.random.seed(seed); m = make_model().to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    EP = epochs or (2 if SMOKE else 6)
    W, C, y = (torch.cat([Wtr, Wtr_n]), torch.cat([Ctr, Ctr_n]), torch.cat([ytr, ytr])) if noise_train else (Wtr, Ctr, ytr)
    t0 = time.time(); losses = []
    for ep in range(EP):
        m.train(); p = torch.randperm(len(W)); tl = 0
        for s in range(0, len(p), 128):
            b = p[s:s + 128]; loss = F.cross_entropy(m(W[b].to(dev), C[b].to(dev)), y[b].to(dev)); opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(b)
        losses.append(tl / len(p))
    res = {"time": time.time() - t0, "params": sum(q.numel() for q in m.parameters()), "loss": losses}
    for k, (Wt, Ct) in TEST.items():
        pr = predict(m, Wt, Ct); res[k] = ((pr == yte).float().mean().item(), f1_score(yte, pr, average="macro"))
    return res, m

V = len(VOCAB); NC = len(CHARS) + 2
MODELS = {   # name: (factory, noise-aware training?)
    "Mean-pool embedding (baseline)":   (lambda: MeanPoolBaseline(V), False),
    "Word multi-kernel CNN":            (lambda: TextCNN(V, NC, True, False), False),
    "Char multi-kernel CNN (ablation)": (lambda: TextCNN(V, NC, False, True), False),
    "Word+Char fusion CNN (extension)": (lambda: TextCNN(V, NC, True, True), False),
    "Fusion + typo-noise training":     (lambda: TextCNN(V, NC, True, True), True),
}
print("\n=== Training all models (%d seed(s)) ===" % SEEDS)
R = {}; trained = {}
for name, (mk, nz) in MODELS.items():
    runs = []
    for sd in range(SEEDS):
        r, m = run(mk, nz, seed=sd); runs.append(r)
        if sd == 0: trained[name] = m
    R[name] = runs; print(f"  done: {name:34s} params={runs[0]['params']:>9,} time={np.mean([r['time'] for r in runs]):.0f}s")

# ------------------------------------------------------------------ results table
def ms(name, key, idx):
    v = [r[key][idx] for r in R[name]]; return f"{np.mean(v):.4f}" + (f"±{np.std(v):.4f}" if SEEDS > 1 else "")
print("\n=== RESULTS (accuracy / macro-F1) ===")
print(f"{'model':36s}{'params':>10s} {'time(s)':>8s} | " + " | ".join(f"{k:^21s}" for k in TEST))
for n in R:
    print(f"{n:36s}{R[n][0]['params']:>10,} {np.mean([r['time'] for r in R[n]]):>8.0f} | " + " | ".join(f"{ms(n,k,0)} / {ms(n,k,1)}" for k in TEST))

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5)); names = list(R); xs = np.arange(len(names)); wdt = 0.27
for j, k in enumerate(TEST):
    ax[0].bar(xs + (j - 1) * wdt, [np.mean([r[k][0] for r in R[n]]) for n in names], wdt, label=k)
ax[0].set_xticks(xs); ax[0].set_xticklabels([n.split(" (")[0] for n in names], rotation=20, ha="right", fontsize=8); ax[0].set_ylabel("accuracy"); ax[0].set_title("Ablation: accuracy on clean vs spelling-corrupted test text")
ax[0].set_ylim(max(0, min(np.mean([r['noisy p=0.3'][0] for r in R[n]]) for n in names) - .05), 1); ax[0].legend(); ax[0].grid(alpha=.3, axis="y")
for n in names: ax[1].plot(R[n][0]["loss"], label=n.split(" (")[0])
ax[1].set_title("Training loss (seed 0)"); ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig("p06_ablation.png", dpi=110); plt.show()

# ------------------------------------------------------------------ analysis: what do the kernels detect? + confusion
m = trained["Word multi-kernel CNN"]; m.eval()
sample = Xte_t[0]; w, c = encode([sample]); e = m.emb(w.to(dev)).transpose(1, 2)
print("\nSample:", sample[:150]); print("True:", LABELS[yte_l[0]], "| pred:", LABELS[m(w.to(dev), c.to(dev)).argmax(1).item()])
toks = tok(sample)[:MAXW]
with torch.no_grad():
    for k, cv in zip((2, 3, 4, 5), m.convs):
        act = F.relu(cv(e))[0]; best = act.max(0).values.argmax().item()          # position where any filter of this size fires most
        print(f"  kernel {k}: strongest n-gram = {' '.join(toks[best:best+k])!r}")
pr = predict(trained["Word+Char fusion CNN (extension)"], *TEST["clean"]); cm = np.zeros((4, 4), int)
for t, p_ in zip(yte.numpy(), pr.numpy()): cm[t, p_] += 1
plt.figure(figsize=(5, 4.5)); plt.imshow(cm, cmap="Blues"); plt.xticks(range(4), LABELS, rotation=30); plt.yticks(range(4), LABELS); plt.colorbar()
for i in range(4):
    for j in range(4): plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
plt.title("Fusion CNN confusion (clean test)"); plt.tight_layout(); plt.savefig("p06_confusion.png", dpi=110); plt.show()

print("""
HOW TO READ THE ABLATION
- Baseline vs Word-CNN: shows the value of local n-gram detectors (kernels 2-5) over a bag of words (no word order).
- Word-only vs Fusion: the contribution of the char branch on CLEAN text (often small).
- On NOISY text the word branch maps misspelt words to <unk>; the char branch still sees most characters -> Fusion degrades less.
- 'Fusion + typo-noise training' shows data-side robustness. State honestly which effect YOUR numbers show (use SEEDS=3 for error bars).
""")
