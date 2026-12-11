"""
PROGRAM 2 - Multilayer Perceptron with Backpropagation
QUESTION: Implement a single-layer perceptron for binary classification and demonstrate its
limitation on XOR. Extend it to a multilayer perceptron (MLP) using NumPy, implement forward
propagation and backpropagation, and solve XOR using a hidden layer. Verify gradients numerically
on a small network, compare zero, random, Xavier, and He weight initialization, and train the MLP
on a subset of Fashion-MNIST using suitable hidden-layer and output-layer activations.

NumPy only (torchvision is used ONLY to download Fashion-MNIST).
Set SMOKE=1 for a fast run with synthetic data.
"""
import os, time
import numpy as np
import matplotlib.pyplot as plt

SMOKE = os.environ.get("SMOKE") == "1"
rng = np.random.default_rng(0)

# =============================================================== PART A: perceptron
class Perceptron:
    """Single-layer perceptron, step activation, perceptron learning rule."""
    def __init__(self, n_in, lr=0.1):
        self.w = np.zeros(n_in); self.b = 0.0; self.lr = lr
    def predict(self, X): return (X @ self.w + self.b >= 0).astype(int)
    def fit(self, X, y, epochs=100):
        hist = []
        for _ in range(epochs):
            errs = 0
            for xi, yi in zip(X, y):
                upd = self.lr * (yi - self.predict(xi[None])[0])
                self.w += upd * xi; self.b += upd; errs += int(upd != 0)
            hist.append(errs)
            if errs == 0: break
        return hist

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
gates = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "XOR": [0, 1, 1, 0]}
print("=== Single-layer perceptron ===")
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, (g, y) in zip(ax, gates.items()):
    y = np.array(y); p = Perceptron(2); h = p.fit(X, y, 100)
    acc = (p.predict(X) == y).mean()
    print(f"  {g:3s}: accuracy={acc:.2f}  epochs_run={len(h)}  mistakes in last epoch={h[-1]}")
    xx, yy = np.meshgrid(np.linspace(-.5, 1.5, 200), np.linspace(-.5, 1.5, 200))
    zz = p.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    a.contourf(xx, yy, zz, alpha=.25, cmap="coolwarm"); a.scatter(X[:, 0], X[:, 1], c=y, s=150, cmap="coolwarm", edgecolor="k")
    a.set_title(f"{g}: acc={acc:.2f}" + ("  <- NOT linearly separable" if g == "XOR" else ""))
plt.tight_layout(); plt.savefig("p02_perceptron.png", dpi=110); plt.show()

# =============================================================== PART B: NumPy MLP
def act(name, z):
    if name == "relu":    return np.maximum(0, z)
    if name == "tanh":    return np.tanh(z)
    if name == "sigmoid": return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    if name == "linear":  return z
    raise ValueError(name)

def dact(name, z, a):
    if name == "relu":    return (z > 0).astype(z.dtype)
    if name == "tanh":    return 1 - a ** 2
    if name == "sigmoid": return a * (1 - a)
    if name == "linear":  return np.ones_like(z)

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=1, keepdims=True)

def init_weights(fan_in, fan_out, scheme, rng):
    if scheme == "zero":    return np.zeros((fan_in, fan_out))
    if scheme == "random":  return rng.normal(0, 1.0, (fan_in, fan_out))              # naive N(0,1)
    if scheme == "small":   return rng.normal(0, 0.01, (fan_in, fan_out))
    if scheme == "xavier":  return rng.normal(0, np.sqrt(2.0 / (fan_in + fan_out)), (fan_in, fan_out))
    if scheme == "he":      return rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, fan_out))
    raise ValueError(scheme)

class MLP:
    """Fully connected net. loss: 'ce' (softmax output) or 'bce' (sigmoid output) or 'mse'."""
    def __init__(self, sizes, hidden="relu", out="softmax", init="he", seed=0, dtype=np.float64):
        r = np.random.default_rng(seed); self.dtype = dtype
        self.sizes, self.hidden, self.out = sizes, hidden, out
        self.W = [init_weights(i, o, init, r).astype(dtype) for i, o in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(o, dtype) for o in sizes[1:]]

    # ---------- forward
    def forward(self, X):
        self.z, self.a = [], [X]
        L = len(self.W)
        for l in range(L):
            z = self.a[-1] @ self.W[l] + self.b[l]
            if l < L - 1:  a = act(self.hidden, z)
            else:          a = softmax(z) if self.out == "softmax" else act(self.out, z)
            self.z.append(z); self.a.append(a)
        return self.a[-1]

    def loss(self, X, Y, lam=0.0):
        P = self.forward(X); N = len(X)
        if self.out == "softmax": l = -np.sum(Y * np.log(P + 1e-12)) / N
        elif self.out == "sigmoid": l = -np.mean(Y * np.log(P + 1e-12) + (1 - Y) * np.log(1 - P + 1e-12))
        else: l = 0.5 * np.mean(np.sum((P - Y) ** 2, axis=1))
        return l + 0.5 * lam * sum(np.sum(W ** 2) for W in self.W) / N

    # ---------- backward (backpropagation)
    def backward(self, Y, lam=0.0):
        N = len(Y); L = len(self.W)
        gW, gb = [None] * L, [None] * L
        # output delta: softmax+CE and sigmoid+BCE both give (P - Y)
        if self.out in ("softmax", "sigmoid"): delta = (self.a[-1] - Y) / (N if self.out == "softmax" else N * Y.shape[1])
        else: delta = (self.a[-1] - Y) * dact(self.out, self.z[-1], self.a[-1]) / N
        for l in reversed(range(L)):
            gW[l] = self.a[l].T @ delta + lam * self.W[l] / N
            gb[l] = delta.sum(axis=0)
            if l > 0:
                delta = (delta @ self.W[l].T) * dact(self.hidden, self.z[l - 1], self.a[l])
        return gW, gb

    def predict(self, X): return self.forward(X).argmax(axis=1) if self.out == "softmax" else (self.forward(X) > .5).astype(int)

    def fit(self, X, Y, epochs=100, lr=0.1, batch=None, lam=0.0, Xv=None, Yv=None, verbose=0, seed=0):
        r = np.random.default_rng(seed); N = len(X); batch = batch or N; hist = {"loss": [], "acc": [], "val_acc": []}
        for ep in range(epochs):
            idx = r.permutation(N)
            for s in range(0, N, batch):
                b = idx[s:s + batch]
                self.forward(X[b]); gW, gb = self.backward(Y[b], lam)
                for l in range(len(self.W)):
                    self.W[l] -= lr * gW[l]; self.b[l] -= lr * gb[l]
            hist["loss"].append(self.loss(X, Y))
            hist["acc"].append((self.predict(X) == Y.argmax(1)).mean() if self.out == "softmax" else (self.predict(X) == Y).mean())
            if Xv is not None: hist["val_acc"].append((self.predict(Xv) == Yv.argmax(1)).mean())
            if verbose and (ep + 1) % verbose == 0:
                print(f"    ep {ep+1:3d} loss={hist['loss'][-1]:.4f} acc={hist['acc'][-1]:.3f}" + (f" val_acc={hist['val_acc'][-1]:.3f}" if Xv is not None else ""))
        return hist

# =============================================================== PART C: XOR with hidden layer
print("\n=== MLP solves XOR (2-4-1, tanh hidden, sigmoid output, BCE) ===")
Yx = np.array([[0], [1], [1], [0]], float)
net = MLP([2, 4, 1], hidden="tanh", out="sigmoid", init="xavier", seed=1)
h = net.fit(X, Yx, epochs=5000, lr=0.5)
print("  final loss:", round(h["loss"][-1], 5), "| predictions:", net.forward(X).ravel().round(3), "| classes:", net.predict(X).ravel())
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(h["loss"]); ax[0].set_title("XOR training loss"); ax[0].set_xlabel("epoch"); ax[0].set_yscale("log")
xx, yy = np.meshgrid(np.linspace(-.5, 1.5, 200), np.linspace(-.5, 1.5, 200))
zz = net.forward(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
ax[1].contourf(xx, yy, zz, levels=20, cmap="coolwarm", alpha=.6); ax[1].scatter(X[:, 0], X[:, 1], c=Yx.ravel(), s=150, cmap="coolwarm", edgecolor="k")
ax[1].set_title("XOR decision surface (hidden layer makes it separable)")
plt.tight_layout(); plt.savefig("p02_xor_mlp.png", dpi=110); plt.show()

# =============================================================== PART D: gradient check
print("\n=== Numerical gradient check (tiny 4-5-3-3 net, float64, tanh hidden + softmax/CE) ===")
rs = np.random.default_rng(3)
Xg = rs.normal(size=(6, 4)); Yg = np.eye(3)[rs.integers(0, 3, 6)]
gnet = MLP([4, 5, 3, 3], hidden="tanh", out="softmax", init="xavier", seed=2)
gnet.forward(Xg); gW, gb = gnet.backward(Yg)
eps = 1e-5; worst = 0
for l in range(len(gnet.W)):
    for params, grads, nm in ((gnet.W, gW, "W"), (gnet.b, gb, "b")):
        P = params[l]; num = np.zeros_like(P)
        for idx in np.ndindex(P.shape):
            old = P[idx]
            P[idx] = old + eps; lp = gnet.loss(Xg, Yg)
            P[idx] = old - eps; lm = gnet.loss(Xg, Yg)
            P[idx] = old; num[idx] = (lp - lm) / (2 * eps)
        rel = np.linalg.norm(num - grads[l]) / (np.linalg.norm(num) + np.linalg.norm(grads[l]) + 1e-12)
        worst = max(worst, rel)
        print(f"  layer {l+1} {nm}: relative error = {rel:.2e}")
print("  GRADIENT CHECK", "PASSED" if worst < 1e-6 else "FAILED", f"(worst={worst:.2e}; rule of thumb: <1e-7 great, <1e-5 ok)")

# =============================================================== data: Fashion-MNIST subset
def load_fmnist(n_train, n_test):
    if not SMOKE:
        try:
            from torchvision import datasets
            tr = datasets.FashionMNIST("./data", train=True, download=True)
            te = datasets.FashionMNIST("./data", train=False, download=True)
            Xtr = tr.data.numpy().reshape(-1, 784).astype(np.float64) / 255.; ytr = tr.targets.numpy()
            Xte = te.data.numpy().reshape(-1, 784).astype(np.float64) / 255.; yte = te.targets.numpy()
            r = np.random.default_rng(0); i = r.permutation(len(Xtr))[:n_train]; j = r.permutation(len(Xte))[:n_test]
            return Xtr[i], ytr[i], Xte[j], yte[j], True
        except Exception as e:
            print("  !! could not download Fashion-MNIST:", repr(e)[:80])
    print("  !! USING SYNTHETIC DATA (smoke test only - numbers are NOT Fashion-MNIST results)")
    r = np.random.default_rng(0); proto = r.normal(size=(10, 784))
    def mk(n): y = r.integers(0, 10, n); return np.clip(0.5 + 0.3 * (proto[y] + r.normal(0, 1.5, (n, 784))), 0, 1), y
    Xtr, ytr = mk(n_train); Xte, yte = mk(n_test); return Xtr, ytr, Xte, yte, False

N_TR, N_TE = (600, 200) if SMOKE else (5000, 1000)
Xtr, ytr, Xte, yte, real = load_fmnist(N_TR, N_TE)
mu, sd = Xtr.mean(), Xtr.std()
Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd          # standardise
Ytr = np.eye(10)[ytr]; Yte = np.eye(10)[yte]
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]
print(f"\nData: train {Xtr.shape}, test {Xte.shape} (real Fashion-MNIST: {real})")

# =============================================================== PART E: initialization comparison
print("\n=== Weight initialization comparison (784-128-64-10, ReLU hidden, softmax out) ===")
EP = 5 if SMOKE else 30
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5)); res = {}
for scheme in ["zero", "random", "xavier", "he"]:
    m = MLP([784, 128, 64, 10], hidden="relu", out="softmax", init=scheme, seed=0)
    h = m.fit(Xtr, Ytr, epochs=EP, lr=0.05, batch=64, Xv=Xte, Yv=Yte)
    res[scheme] = h
    ax[0].plot(h["loss"], label=scheme); ax[1].plot(h["val_acc"], label=scheme)
    print(f"  {scheme:7s} final train loss={h['loss'][-1]:.4f}  train acc={h['acc'][-1]:.3f}  test acc={h['val_acc'][-1]:.3f}")
ax[0].set_title("Training loss"); ax[0].set_yscale("log"); ax[1].set_title("Test accuracy")
for a in ax: a.set_xlabel("epoch"); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("p02_init_compare.png", dpi=110); plt.show()
# why zero init fails: all hidden units get identical gradients (symmetry) and with ReLU the signal is 0 -> no learning
z = MLP([784, 128, 64, 10], init="zero"); z.forward(Xtr[:64]); gW, _ = z.backward(Ytr[:64])
print("  zero-init: max |grad| of first-layer weights =", np.abs(gW[0]).max(), "(symmetry: every hidden unit identical / dead)")

# =============================================================== PART F: train final MLP on Fashion-MNIST
print("\n=== Final MLP: 784-256-128-10, ReLU hidden, softmax output, He init, mini-batch SGD ===")
EP = 5 if SMOKE else 40
net = MLP([784, 256, 128, 10], hidden="relu", out="softmax", init="he", seed=0)
t0 = time.time()
h = net.fit(Xtr, Ytr, epochs=EP, lr=0.05, batch=64, lam=1e-3, Xv=Xte, Yv=Yte, verbose=max(1, EP // 8))
print(f"  trained in {time.time()-t0:.1f}s | train acc={h['acc'][-1]:.4f} | TEST acc={h['val_acc'][-1]:.4f}")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(h["loss"]); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
ax[1].plot(h["acc"], label="train"); ax[1].plot(h["val_acc"], label="test"); ax[1].legend(); ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch")
plt.tight_layout(); plt.savefig("p02_fmnist_training.png", dpi=110); plt.show()

# confusion matrix
pred = net.predict(Xte); cm = np.zeros((10, 10), int)
for t, p in zip(yte, pred): cm[t, p] += 1
plt.figure(figsize=(7, 6)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
plt.xticks(range(10), CLASSES, rotation=60); plt.yticks(range(10), CLASSES); plt.xlabel("predicted"); plt.ylabel("true"); plt.title("Confusion matrix")
for i in range(10):
    for j in range(10): plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout(); plt.savefig("p02_confusion.png", dpi=110); plt.show()

print("""
WHY THESE ACTIVATIONS: ReLU in hidden layers (no saturation, cheap, pairs with He init); softmax at the
output because the 10 classes are mutually exclusive and softmax+cross-entropy gives the clean gradient (P - Y).
For binary/XOR we use sigmoid + binary cross-entropy.
""")
