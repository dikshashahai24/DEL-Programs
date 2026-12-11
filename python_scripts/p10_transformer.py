"""
PROGRAM 10 - Transformer architecture from scratch + student-designed extension (text classification on AG News)
QUESTION: Implement scaled dot-product attention, multi-head attention, positional encoding, and a Transformer
encoder block with padding masks. Train a compact Transformer for an image, speech, or text classification task,
visualize attention patterns, and implement one student-designed extension. Compare with a CNN/RNN baseline in
terms of accuracy, macro-F1, parameter count, training time, and GPU memory usage.

TASK        : AG News (4 classes) - text classification.
FROM SCRATCH: scaled_dot_product_attention, MultiHeadAttention, sinusoidal PositionalEncoding, TransformerEncoderBlock (pre-LN, padding mask).
EXTENSION   : "ConvTransformer" - a depthwise 1D convolution (kernel 3) before attention in every block injects LOCAL n-gram context
              (attention is global but position-agnostic; convolution is local). Ablations: no positional encoding, plain vs conv.
BASELINES   : multi-kernel TextCNN, BiGRU.
Install (Colab): pip install -q datasets scikit-learn      SMOKE=1 -> synthetic data, tiny run.
"""
import os, re, math, time, random
from collections import Counter
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

SMOKE = os.environ.get("SMOKE") == "1"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = ["World", "Sports", "Business", "Sci/Tech"]
def seed_all(s=0): torch.manual_seed(s); np.random.seed(s); random.seed(s)

# =============================================================== PART A: the building blocks
def scaled_dot_product_attention(q, k, v, mask=None):
    """q,k,v: (B, heads, L, d_k). mask: bool (B,1,1,L) or (B,1,L,L), True = keep. Returns (out, weights).
       Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V"""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None: scores = scores.masked_fill(~mask, float("-inf"))          # padded keys get weight 0 after softmax
    w = F.softmax(scores, dim=-1); return w @ v, w

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__(); assert d_model % n_heads == 0
        self.h, self.dk = n_heads, d_model // n_heads
        self.Wq, self.Wk, self.Wv, self.Wo = (nn.Linear(d_model, d_model) for _ in range(4)); self.drop = nn.Dropout(dropout)
    def split(self, x): B, L, _ = x.shape; return x.view(B, L, self.h, self.dk).transpose(1, 2)        # B,h,L,dk
    def forward(self, x, mask=None):
        q, k, v = self.split(self.Wq(x)), self.split(self.Wk(x)), self.split(self.Wv(x))
        o, w = scaled_dot_product_attention(q, k, v, mask)
        B, _, L, _ = o.shape; o = o.transpose(1, 2).reshape(B, L, self.h * self.dk)                    # concat heads
        self.last_attn = w.detach(); return self.Wo(self.drop(o))

class PositionalEncoding(nn.Module):
    """PE(pos,2i)=sin(pos/10000^(2i/d)), PE(pos,2i+1)=cos(...)"""
    def __init__(self, d_model, max_len=512):
        super().__init__(); pe = torch.zeros(max_len, d_model); pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div); self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1)]

class EncoderBlock(nn.Module):
    """Pre-LN block:  x = x + MHA(LN(x)) ;  x = x + FFN(LN(x)).  conv=True adds the extension: x = x + DWConv(LN(x)) (padding-aware)."""
    def __init__(self, d, heads, ff, drop=0.1, conv=False):
        super().__init__(); self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d); self.att = MultiHeadAttention(d, heads, drop)
        self.ffn = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff, d)); self.drop = nn.Dropout(drop)
        self.conv = nn.Conv1d(d, d, 3, padding=1, groups=d) if conv else None; self.lnc = nn.LayerNorm(d) if conv else None
    def forward(self, x, mask, valid):
        if self.conv is not None:
            c = self.lnc(x) * valid.unsqueeze(-1)                                   # zero the padding so it cannot leak into neighbours
            x = x + self.drop(F.gelu(self.conv(c.transpose(1, 2)).transpose(1, 2)))
        x = x + self.drop(self.att(self.ln1(x), mask)); return x + self.drop(self.ffn(self.ln2(x)))

class TransformerClassifier(nn.Module):
    def __init__(self, V, d=128, heads=4, ff=256, layers=2, n_cls=4, drop=0.1, use_pe=True, conv=False):
        super().__init__(); self.d = d; self.emb = nn.Embedding(V, d, padding_idx=0); self.pe = PositionalEncoding(d) if use_pe else nn.Identity()
        self.blocks = nn.ModuleList([EncoderBlock(d, heads, ff, drop, conv) for _ in range(layers)]); self.ln = nn.LayerNorm(d); self.drop = nn.Dropout(drop); self.fc = nn.Linear(d, n_cls)
    def forward(self, w, c=None):
        valid = w != 0; mask = valid[:, None, None, :]                              # (B,1,1,L) padding mask
        x = self.drop(self.pe(self.emb(w) * math.sqrt(self.d)))
        for b in self.blocks: x = b(x, mask, valid)
        x = self.ln(x); m = valid.unsqueeze(-1).float(); return self.fc((x * m).sum(1) / m.sum(1).clamp(min=1))        # masked mean pooling

# ---- unit tests (print these in the report: they prove the implementation is right)
print("=== A. Unit tests of the from-scratch blocks ===")
torch.manual_seed(0); q, k, v = (torch.randn(2, 4, 7, 16) for _ in range(3)); m_ = torch.ones(2, 1, 1, 7, dtype=torch.bool); m_[1, ..., 5:] = False
mine, wts = scaled_dot_product_attention(q, k, v, m_); ref = F.scaled_dot_product_attention(q, k, v, attn_mask=m_)
print(f"  scaled dot-product attention vs torch SDPA: max|diff| = {(mine - ref).abs().max():.2e} | rows sum to 1: {torch.allclose(wts.sum(-1), torch.ones(2, 4, 7))} | weight on padded keys = {wts[1, ..., 5:].abs().max():.1f}")
mha = MultiHeadAttention(32, 4).eval(); tmha = nn.MultiheadAttention(32, 4, batch_first=True).eval()
with torch.no_grad():
    W = torch.cat([mha.Wq.weight, mha.Wk.weight, mha.Wv.weight]); tmha.in_proj_weight.copy_(W); tmha.in_proj_bias.copy_(torch.cat([mha.Wq.bias, mha.Wk.bias, mha.Wv.bias]))
    tmha.out_proj.weight.copy_(mha.Wo.weight); tmha.out_proj.bias.copy_(mha.Wo.bias); x = torch.randn(3, 9, 32)
    print(f"  multi-head attention vs torch.nn.MultiheadAttention (same weights): max|diff| = {(mha(x) - tmha(x, x, x, need_weights=False)[0]).abs().max():.2e}")
pe = PositionalEncoding(16, 50).pe[0]; print(f"  positional encoding: shape {tuple(pe.shape)}, pe[0,:4]={pe[0,:4].tolist()}, values in [{pe.min():.2f},{pe.max():.2f}]")
tm = TransformerClassifier(50, d=32, heads=4, ff=64, layers=2, conv=True).eval(); a = torch.randint(1, 50, (2, 10)); a[:, 6:] = 0; b = a.clone(); b[:, 6:] = 0
with torch.no_grad(): o1 = tm(a)
a2 = a.clone(); a2[:, 8] = 0
print(f"  padding mask: output unchanged when extra <pad> tokens are appended? ", end="")
long_ = torch.cat([a, torch.zeros(2, 5, dtype=torch.long)], 1)
with torch.no_grad(): print(torch.allclose(tm(long_), o1, atol=1e-5), "(True = padding is truly ignored, also through the conv extension)")

# =============================================================== data (same pipeline as Program 6)
def load_agnews(ntr, nte):
    if not SMOKE:
        for name in ("fancyzhx/ag_news", "ag_news"):
            try:
                from datasets import load_dataset
                ds = load_dataset(name); tr = ds["train"].shuffle(seed=0).select(range(ntr)); te = ds["test"].shuffle(seed=0).select(range(nte))
                return list(tr["text"]), list(tr["label"]), list(te["text"]), list(te["label"]), True
            except Exception as e: print(f"  load_dataset({name}) failed:", repr(e)[:70])
    print("  !! USING SYNTHETIC TEXT (smoke test only - numbers are NOT AG News results)")
    r = random.Random(0); common = "the a of to in and for on with said new after over report today".split(); topic = [[f"w{c}x{i}" for i in range(60)] for c in range(4)]
    def mk(n):
        X, y = [], []
        for _ in range(n):
            c = r.randrange(4); X.append(" ".join(r.choice(topic[c]) if r.random() < .35 else r.choice(common) for _ in range(r.randint(15, 40)))); y.append(c)
        return X, y
    a = mk(ntr); b = mk(nte); return a[0], a[1], b[0], b[1], False

NTR, NTE = (600, 200) if SMOKE else ((30000 if dev.type == "cuda" else 12000), 4000); MAXLEN = 64
Xt, yt, Xe, ye, real = load_agnews(NTR, NTE); print(f"\ntrain {len(Xt)} test {len(Xe)} | real AG News: {real} | device {dev}")
tok = lambda s: re.findall(r"[a-z0-9']+|[^\sa-z0-9']", s.lower())
cnt = Counter(w for t in Xt for w in tok(t)); vocab = ["<pad>", "<unk>"] + [w for w, c in cnt.most_common(20000) if c >= 2]; w2i = {w: i for i, w in enumerate(vocab)}
def encode(texts):
    W = torch.zeros(len(texts), MAXLEN, dtype=torch.long)
    for i, t in enumerate(texts): ids = [w2i.get(w, 1) for w in tok(t)][:MAXLEN] or [1]; W[i, :len(ids)] = torch.tensor(ids)
    return W
Wtr, Wte = encode(Xt), encode(Xe); ytr, yte = torch.tensor(yt), torch.tensor(ye); V = len(vocab)

# =============================================================== baselines
class TextCNN(nn.Module):
    def __init__(self, V, d=128, nf=100, ks=(2, 3, 4, 5)):
        super().__init__(); self.emb = nn.Embedding(V, d, padding_idx=0); self.convs = nn.ModuleList([nn.Conv1d(d, nf, k) for k in ks]); self.drop = nn.Dropout(.5); self.fc = nn.Linear(nf * len(ks), 4)
    def forward(self, w, c=None): e = self.emb(w).transpose(1, 2); return self.fc(self.drop(torch.cat([F.relu(cv(e)).max(2).values for cv in self.convs], 1)))

class BiGRU(nn.Module):
    def __init__(self, V, d=128, H=96):
        super().__init__(); self.emb = nn.Embedding(V, d, padding_idx=0); self.rnn = nn.GRU(d, H, batch_first=True, bidirectional=True); self.drop = nn.Dropout(.3); self.fc = nn.Linear(2 * H, 4)
    def forward(self, w, c=None):
        lens = (w != 0).sum(1).clamp(min=1).cpu(); _, h = self.rnn(nn.utils.rnn.pack_padded_sequence(self.emb(w), lens, batch_first=True, enforce_sorted=False))
        return self.fc(self.drop(torch.cat([h[0], h[1]], 1)))

# =============================================================== train / evaluate with time + memory
nparams = lambda m: sum(p.numel() for p in m.parameters())
@torch.no_grad()
def predict(m, W, bs=256): m.eval(); return torch.cat([m(W[s:s + bs].to(dev)).argmax(1).cpu() for s in range(0, len(W), bs)])

def train_eval(make, epochs, lr, seed=0, warmup=100):
    seed_all(seed); m = make().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(Wtr) / 64); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    if dev.type == "cuda": torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0 = time.time(); H = {"loss": [], "acc": []}
    for ep in range(epochs):
        m.train(); p = torch.randperm(len(Wtr)); tl = 0
        for s in range(0, len(p), 64):
            b = p[s:s + 64]; loss = F.cross_entropy(m(Wtr[b].to(dev)), ytr[b].to(dev)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step(); tl += loss.item() * len(b)
        H["loss"].append(tl / len(p)); H["acc"].append((predict(m, Wte) == yte).float().mean().item())
    if dev.type == "cuda": torch.cuda.synchronize()
    t = time.time() - t0; mem = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else float("nan"); pr = predict(m, Wte)
    return {"model": m, "acc": (pr == yte).float().mean().item(), "f1": f1_score(yte, pr, average="macro"), "params": nparams(m), "time": t, "mem": mem, "hist": H, "pred": pr}

EP = 2 if SMOKE else 6
print(f"\n=== B. Training & comparison ({EP} epochs, AdamW, warm-up + cosine, batch 64) ===")
MODELS = {   # name: (factory, lr)
    "TextCNN (baseline)":                    (lambda: TextCNN(V), 1e-3),
    "BiGRU (baseline)":                      (lambda: BiGRU(V), 2e-3),
    "Transformer (no pos. enc.) [ablation]": (lambda: TransformerClassifier(V, use_pe=False), 5e-4),
    "Transformer (sinusoidal PE)":           (lambda: TransformerClassifier(V), 5e-4),
    "ConvTransformer [EXTENSION]":           (lambda: TransformerClassifier(V, conv=True), 5e-4),
}
R = {}
for n, (mk, lr) in MODELS.items(): R[n] = train_eval(mk, EP, lr); print(f"  done {n}", flush=True)
mem_s = lambda x: "n/a (CPU)" if x != x else f"{x:.0f}"
print(f"\n{'model':40s}{'params':>10s}{'acc':>8s}{'macro-F1':>10s}{'time(s)':>9s}{'peak GPU MB':>13s}")
for n, r in R.items(): print(f"{n:40s}{r['params']:>10,}{r['acc']:>8.4f}{r['f1']:>10.4f}{r['time']:>9.0f}{mem_s(r['mem']):>13s}")

fig, ax = plt.subplots(1, 3, figsize=(18, 4.5)); names = list(R); short = [n.split(" [")[0].replace(" (baseline)", "") for n in names]
for n, s in zip(names, short): ax[0].plot(R[n]["hist"]["acc"], marker="o", label=s)
ax[0].set_title("Test accuracy per epoch"); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
ax[1].bar(short, [R[n]["f1"] for n in names]); ax[1].set_title("Macro-F1"); ax[1].tick_params(axis="x", rotation=30)
ax[2].bar(short, [R[n]["time"] for n in names], color="C1"); ax[2].set_title("Training time (s)"); ax[2].tick_params(axis="x", rotation=30)
plt.tight_layout(); plt.savefig("p10_comparison.png", dpi=110); plt.show()

# =============================================================== attention visualisation
print("\n=== C. Attention patterns (Transformer with sinusoidal PE) ===")
m = R["Transformer (sinusoidal PE)"]["model"].eval(); i = int(np.where(yte.numpy() == 1)[0][0]) if (yte == 1).any() else 0; w = Wte[i:i + 1].to(dev)
with torch.no_grad(): logits = m(w)
n_tok = int((w != 0).sum()); toks = [vocab[j] for j in w[0, :n_tok].tolist()][:24]; n_show = len(toks)
print(f"  sentence: {' '.join(toks)}\n  true: {LABELS[yte[i]]} | pred: {LABELS[logits.argmax().item()]}")
heads = m.blocks[0].att.last_attn.shape[1]
fig, ax = plt.subplots(2, heads, figsize=(4.4 * heads, 8.4))
for L in range(2):
    A = m.blocks[L].att.last_attn[0].cpu().numpy()                                  # heads, L, L
    for h in range(heads):
        ax[L, h].imshow(A[h, :n_show, :n_show], cmap="viridis"); ax[L, h].set_title(f"layer {L+1} head {h+1}", fontsize=9)
        ax[L, h].set_xticks(range(n_show)); ax[L, h].set_xticklabels(toks, rotation=90, fontsize=6); ax[L, h].set_yticks(range(n_show)); ax[L, h].set_yticklabels(toks, fontsize=6)
plt.suptitle("Self-attention weights (rows = query token, columns = key token)"); plt.tight_layout(); plt.savefig("p10_attention_heads.png", dpi=110); plt.show()
A = torch.stack([blk.att.last_attn[0, :, :n_tok, :n_tok].mean((0, 1)) for blk in m.blocks]).mean(0).cpu().numpy()      # avg attention RECEIVED by each token
plt.figure(figsize=(10, 3.2)); plt.bar(range(min(n_tok, 30)), A[:30]); plt.xticks(range(min(n_tok, 30)), [vocab[j] for j in w[0, :min(n_tok, 30)].tolist()], rotation=90, fontsize=7)
plt.title("Average attention received per token (all heads, all layers)"); plt.tight_layout(); plt.savefig("p10_token_importance.png", dpi=110); plt.show()
print("  Top-attended tokens:", [toks[j] for j in np.argsort(-A[:n_show])[:5]])
mx = R["Transformer (sinusoidal PE)"]["model"].blocks[0].att.last_attn
print(f"  layer-1 attention entropy per head: {[round(float(-(mx[0, h, :n_tok, :n_tok] * (mx[0, h, :n_tok, :n_tok] + 1e-9).log()).sum(-1).mean()), 2) for h in range(heads)]} (uniform = {math.log(n_tok):.2f})")

print("""
WHAT TO CONCLUDE (use your own measured numbers)
- Transformer: global receptive field in ONE layer (any token attends to any token), O(L^2) attention cost, no recurrence -> fully parallel.
- Without positional encoding the model is permutation-invariant (a bag of words) - the ablation row shows what order information adds.
- Extension: attention is global but weak at local patterns; a depthwise conv adds an n-gram inductive bias for few parameters. State whether it helped in YOUR table.
- On short texts / small data, TextCNN is often as accurate and much cheaper; Transformers shine with more data, longer context, pre-training.
- GPU memory: attention matrices grow as L^2 x heads; CNN/GRU grow linearly with L.
""")
