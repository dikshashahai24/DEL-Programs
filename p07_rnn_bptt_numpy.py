"""
PROGRAM 7 - Basic RNN and Backpropagation Through Time (NumPy) + spoken-digit classification
QUESTION: Implement a basic RNN and backpropagation through time using NumPy. Verify gradients
numerically, visualize hidden-state evolution, and classify spoken digits using prepared MFCC sequences.

Data: Free Spoken Digit Dataset (FSDD, 3000 wavs, 6 speakers, digits 0-9).
  * If you were GIVEN prepared MFCCs, put them in an .npz (arrays X: (N,T,D), y: (N,), optional speaker: (N,)) and run
        MFCC_NPZ=/path/file.npz python p07_rnn_bptt_numpy.py
  * Otherwise this script clones FSDD from GitHub and computes MFCCs itself (needs: pip install librosa).
Test split = unseen speaker 'theo' (speaker-independent -> honest generalisation estimate).
"""
import os, subprocess, glob, time
import numpy as np
import matplotlib.pyplot as plt

SMOKE = os.environ.get("SMOKE") == "1"
T_FIX, N_MFCC = 30, 13

# =============================================================== data: MFCC sequences
def build_fsdd(cache="fsdd_mfcc.npz"):
    if os.path.exists(cache): d = np.load(cache, allow_pickle=True); return d["X"], d["y"], d["speaker"]
    import librosa
    root = "free-spoken-digit-dataset"
    if not os.path.isdir(root): subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Jakobovski/free-spoken-digit-dataset.git", root], check=True)
    X, y, spk = [], [], []
    files = sorted(glob.glob(f"{root}/recordings/*.wav"))
    for f in files:
        d, s, _ = os.path.basename(f)[:-4].split("_"); sig, sr = librosa.load(f, sr=8000)
        sig, _ = librosa.effects.trim(sig, top_db=30)                                           # remove leading/trailing silence
        m = librosa.feature.mfcc(y=sig, sr=sr, n_mfcc=N_MFCC, n_fft=256, hop_length=128, n_mels=32).T   # (frames, 13)
        t_old = np.linspace(0, 1, len(m)); t_new = np.linspace(0, 1, T_FIX)                     # time-normalise to fixed length T_FIX
        X.append(np.stack([np.interp(t_new, t_old, m[:, k]) for k in range(N_MFCC)], 1)); y.append(int(d)); spk.append(s)
    X, y, spk = np.array(X, np.float64), np.array(y), np.array(spk); np.savez(cache, X=X, y=y, speaker=spk); return X, y, spk

if os.environ.get("MFCC_NPZ"):
    d = np.load(os.environ["MFCC_NPZ"], allow_pickle=True); X, y = d["X"].astype(np.float64), d["y"]; spk = d["speaker"] if "speaker" in d else None
else:
    X, y, spk = build_fsdd()
X = X - X.mean(1, keepdims=True)                  # cepstral mean normalisation per utterance (removes speaker/channel offset)
print("MFCC data:", X.shape, "(N, T, D) | classes:", np.unique(y))
N, T, D = X.shape; C = 10; H = 64

if spk is not None and "theo" in set(spk): te = spk == "theo"
else: te = np.random.default_rng(0).random(N) < 0.2; print("  (no speaker info -> random 20% test split)")
Xtr_all, ytr_all, Xte, yte = X[~te], y[~te], X[te], y[te]
r = np.random.default_rng(0); perm = r.permutation(len(Xtr_all)); nv = len(perm) // 10
Xva, yva, Xtr, ytr = Xtr_all[perm[:nv]], ytr_all[perm[:nv]], Xtr_all[perm[nv:]], ytr_all[perm[nv:]]
mu = Xtr.reshape(-1, D).mean(0); sd = Xtr.reshape(-1, D).std(0) + 1e-8                           # per-coefficient standardisation (train stats only)
Xtr, Xva, Xte = [(a - mu) / sd for a in (Xtr, Xva, Xte)]
print(f"train {Xtr.shape} val {Xva.shape} test {Xte.shape}")

# =============================================================== the RNN
class RNN:
    """Elman RNN, many-to-one:  h_t = tanh(x_t Wxh + h_{t-1} Whh + bh);  y = softmax(h_T Why + by)"""
    def __init__(self, D, H, C, seed=0, dtype=np.float64, readout="last"):
        r = np.random.default_rng(seed); self.readout = readout
        self.p = {"Wxh": r.normal(0, np.sqrt(1 / D), (D, H)), "Whh": np.linalg.qr(r.normal(size=(H, H)))[0],      # orthogonal recurrent init
                  "bh": np.zeros(H), "Why": r.normal(0, np.sqrt(1 / H), (H, C)), "by": np.zeros(C)}
        self.p = {k: v.astype(dtype) for k, v in self.p.items()}

    def forward(self, X):                                    # X: (B,T,D)
        B, T, _ = X.shape; p = self.p; hs = np.zeros((T + 1, B, p["Whh"].shape[0]))
        for t in range(T): hs[t + 1] = np.tanh(X[:, t] @ p["Wxh"] + hs[t] @ p["Whh"] + p["bh"])
        self.rep = hs[-1] if self.readout == "last" else hs[1:].mean(0)         # representation fed to the classifier
        z = self.rep @ p["Why"] + p["by"]; z -= z.max(1, keepdims=True); e = np.exp(z)
        self.cache = (X, hs); return e / e.sum(1, keepdims=True)

    def loss(self, X, Y): P = self.forward(X); return -np.sum(Y * np.log(P + 1e-12)) / len(X)

    def backward(self, Y, P=None):
        """Backpropagation Through Time. Unroll backwards: dh_t = (dh_{t+1} * (1-h_{t+1}^2)) Whh^T"""
        X, hs = self.cache; B, T, _ = X.shape; p = self.p
        P = self.forward(X) if P is None else P
        g = {k: np.zeros_like(v) for k, v in p.items()}
        dz = (P - Y) / B                                     # softmax + cross-entropy
        g["Why"] = self.rep.T @ dz; g["by"] = dz.sum(0); dh_out = dz @ p["Why"].T
        dh = dh_out if self.readout == "last" else dh_out / T          # 'mean' readout: every h_t gets dh_out/T
        for t in reversed(range(T)):
            da = dh * (1 - hs[t + 1] ** 2)                   # through tanh
            g["Wxh"] += X[:, t].T @ da; g["Whh"] += hs[t].T @ da; g["bh"] += da.sum(0)
            dh = da @ p["Whh"].T + (0 if self.readout == "last" else dh_out / T)   # to previous time step (+ direct readout term)
        return g

def clip_global(g, max_norm):
    n = np.sqrt(sum((v ** 2).sum() for v in g.values()))
    if n > max_norm:
        for k in g: g[k] *= max_norm / n
    return n

# =============================================================== gradient check
print("\n=== Numerical gradient check (D=3, H=4, C=3, T=5, float64) ===")
rs = np.random.default_rng(1); Xg = rs.normal(size=(4, 5, 3)); Yg = np.eye(3)[rs.integers(0, 3, 4)]; worst = 0; eps = 1e-6
for ro in ("last", "mean"):
    net = RNN(3, 4, 3, seed=2, readout=ro); net.forward(Xg); g = net.backward(Yg)
    for k, Pm in net.p.items():
        num = np.zeros_like(Pm)
        for idx in np.ndindex(Pm.shape):
            o = Pm[idx]; Pm[idx] = o + eps; lp = net.loss(Xg, Yg); Pm[idx] = o - eps; lm = net.loss(Xg, Yg); Pm[idx] = o; num[idx] = (lp - lm) / (2 * eps)
        rel = np.linalg.norm(num - g[k]) / (np.linalg.norm(num) + np.linalg.norm(g[k]) + 1e-12); worst = max(worst, rel)
        print(f"  readout={ro:4s} {k:4s}: relative error = {rel:.2e}")
print("  BPTT GRADIENT CHECK", "PASSED" if worst < 1e-6 else "FAILED", f"(worst {worst:.2e})")

# =============================================================== training (Adam + gradient clipping)
class Adam:
    def __init__(self, params, lr=3e-3, b1=.9, b2=.999, eps=1e-8): self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0; self.m = {k: np.zeros_like(v) for k, v in params.items()}; self.v = {k: np.zeros_like(v) for k, v in params.items()}
    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]; self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            params[k] -= self.lr * (self.m[k] / (1 - self.b1 ** self.t)) / (np.sqrt(self.v[k] / (1 - self.b2 ** self.t)) + self.eps)

def acc(net, X, y): return (net.forward(X).argmax(1) == y).mean()

EPOCHS = 3 if SMOKE else 40; BS = 64; Ytr = np.eye(C)[ytr]

def train_rnn(readout, seed=0):
    net = RNN(D, H, C, seed=seed, readout=readout); opt = Adam(net.p, lr=3e-3); rng = np.random.default_rng(seed)
    hist = {"loss": [], "tr": [], "va": [], "gn": []}; t0 = time.time()
    print(f"\n=== Training RNN (readout='{readout}', hidden={H}, params={sum(v.size for v in net.p.values()):,}, Adam lr=3e-3, clip=5) ===")
    for ep in range(EPOCHS):
        p = rng.permutation(len(Xtr)); gns = []
        for s in range(0, len(p), BS):
            b = p[s:s + BS]; P = net.forward(Xtr[b]); g = net.backward(Ytr[b], P); gns.append(clip_global(g, 5.0)); opt.step(net.p, g)
        hist["loss"].append(net.loss(Xtr, Ytr)); hist["tr"].append(acc(net, Xtr, ytr)); hist["va"].append(acc(net, Xva, yva)); hist["gn"].append(np.mean(gns))
        if (ep + 1) % max(1, EPOCHS // 8) == 0: print(f"  epoch {ep+1:2d} loss={hist['loss'][-1]:.3f} train_acc={hist['tr'][-1]:.3f} val_acc={hist['va'][-1]:.3f} mean|grad|={hist['gn'][-1]:.2f}")
    print(f"  -> TEST accuracy (unseen speaker) = {acc(net, Xte, yte):.4f} | val acc = {hist['va'][-1]:.4f} | {time.time()-t0:.0f}s")
    return net, hist

runs = {ro: train_rnn(ro) for ro in ("last", "mean")}
best = max(runs, key=lambda k: runs[k][1]["va"][-1])                  # choose readout by VALIDATION accuracy (never by test)
net, hist = runs[best]; test_acc = acc(net, Xte, yte)
print(f"\nSelected readout by validation accuracy: '{best}'  ->  TEST accuracy = {test_acc:.4f}")

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].plot(hist["loss"]); ax[0].set_title("Training loss"); ax[1].plot(hist["tr"], label="train"); ax[1].plot(hist["va"], label="val"); ax[1].legend(); ax[1].set_title("Accuracy"); ax[2].plot(hist["gn"]); ax[2].set_title("mean global grad-norm (pre-clip)")
for a in ax: a.set_xlabel("epoch"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("p07_training.png", dpi=110); plt.show()

pred = net.forward(Xte).argmax(1); cm = np.zeros((10, 10), int)
for a_, b_ in zip(yte, pred): cm[a_, b_] += 1
plt.figure(figsize=(6, 5)); plt.imshow(cm, cmap="Blues"); plt.colorbar(); plt.xlabel("predicted digit"); plt.ylabel("true digit"); plt.xticks(range(10)); plt.yticks(range(10)); plt.title("Confusion matrix (unseen speaker)")
plt.tight_layout(); plt.savefig("p07_confusion.png", dpi=110); plt.show()
print("  per-digit accuracy:", {d: round(float(cm[d, d] / max(1, cm[d].sum())), 2) for d in range(10)})

# =============================================================== hidden-state evolution
print("\n=== Hidden-state evolution ===")
picks = [int(np.where(yte == d)[0][0]) for d in (0, 1, 5, 8)]
fig, ax = plt.subplots(2, 4, figsize=(17, 6))
for c, i in enumerate(picks):
    net.forward(Xte[i:i + 1]); hs = net.cache[1][1:, 0, :]                      # (T,H)
    ax[0, c].imshow(hs.T, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1); ax[0, c].set_title(f"digit {yte[i]} : h_t (units x time)"); ax[0, c].set_xlabel("time step")
    for u in range(0, H, 8): ax[1, c].plot(hs[:, u], lw=1.2)
    ax[1, c].set_title("8 hidden units over time"); ax[1, c].set_xlabel("time step"); ax[1, c].set_ylim(-1.05, 1.05); ax[1, c].grid(alpha=.3)
plt.tight_layout(); plt.savefig("p07_hidden_states.png", dpi=110); plt.show()
# 2-D PCA trajectories of the hidden state for several digits
allh = [];  lab = []
for i in range(0, len(Xte), max(1, len(Xte) // 60)): net.forward(Xte[i:i + 1]); allh.append(net.cache[1][1:, 0, :]); lab.append(yte[i])
Z = np.concatenate(allh); Z0 = Z - Z.mean(0); U, S, Vt = np.linalg.svd(Z0, full_matrices=False); pc = Vt[:2].T
plt.figure(figsize=(6.5, 5.5)); cmap = plt.get_cmap("tab10")
for h_, l in zip(allh, lab): q = (h_ - Z.mean(0)) @ pc; plt.plot(q[:, 0], q[:, 1], color=cmap(l), alpha=.6, lw=1); plt.scatter(q[-1, 0], q[-1, 1], color=cmap(l), s=25)
plt.title("Hidden-state trajectories in PCA space (dots = final state h_T, colour = digit)"); plt.tight_layout(); plt.savefig("p07_hidden_pca.png", dpi=110); plt.show()

# gradient magnitude per time step (shows how far back information flows - vanishing gradient in vanilla RNN)
nl = runs["last"][0]; Xb, Yb = Xtr[:64], Ytr[:64]; P = nl.forward(Xb); _, hs = nl.cache; p = nl.p        # 'last' readout net: loss depends on h_T only
dh = (P - Yb) / 64 @ p["Why"].T; gn = []
for t in reversed(range(T)): da = dh * (1 - hs[t + 1] ** 2); gn.append(np.linalg.norm(da)); dh = da @ p["Whh"].T
gn = gn[::-1]; plt.figure(figsize=(6, 3.5)); plt.semilogy(gn, marker="o"); plt.xlabel("time step t"); plt.ylabel("||dL/da_t||"); plt.title("BPTT: gradient norm per time step"); plt.grid(alpha=.3, which="both")
plt.tight_layout(); plt.savefig("p07_bptt_grad_per_step.png", dpi=110); plt.show()
print(f"  ||dL/da_t||: last step={gn[-1]:.3e}, first step={gn[0]:.3e}, ratio={gn[0]/gn[-1]:.3e}")
print("""
NOTES FOR REPORT / VIVA
- BPTT = ordinary backprop on the network unrolled over T steps; weights are SHARED so gradients are SUMMED over time.
- dh_t = (dh_{t+1} * (1 - h_{t+1}^2)) Whh^T : repeated multiplication by Whh^T and tanh' (<1) -> vanishing (or exploding) gradients.
- Remedies: gradient clipping (used here), orthogonal init (used here), gated cells (LSTM/GRU - Program 8).
- Evaluation is speaker-independent (test speaker never seen in training).
""")
