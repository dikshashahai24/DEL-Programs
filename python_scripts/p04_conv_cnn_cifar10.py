"""
PROGRAM 4 - Hugging Face Hub, Convolution & Max-pooling from scratch, basic CNN on CIFAR-10
QUESTION: Introduce the Hugging Face Hub, dataset loading, and model cards. Implement convolution and
max-pooling using NumPy. Explore kernel size, stride, and padding, and build a basic CNN for CIFAR-10
classification.

Install (Colab):  pip install -q datasets huggingface_hub
SMOKE=1 -> synthetic data, tiny run.  Real run: GPU recommended (~3 min), CPU uses a smaller subset.
"""
import os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt

SMOKE = os.environ.get("SMOKE") == "1"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0); np.random.seed(0)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# =============================================================== PART A: Hugging Face Hub
print("=== A. Hugging Face Hub: datasets, models, model cards ===")
"""
Hub = a git-based platform hosting Models, Datasets and Spaces. Each repo has a README.md 'card':
  * Model card   -> intended use, training data, metrics, limitations, biases
  * Dataset card -> source, splits, features, licence
Libraries: `datasets` (load_dataset), `huggingface_hub` (HfApi, ModelCard, push_to_hub), `transformers`.
"""
try:
    from huggingface_hub import HfApi, ModelCard, DatasetCard
    api = HfApi()
    mi = api.model_info("microsoft/resnet-18")
    print("  model repo      :", mi.id, "| task:", mi.pipeline_tag, "| downloads:", mi.downloads)
    mc = ModelCard.load("microsoft/resnet-18")
    print("  model card (first 300 chars):\n   ", mc.text[:300].replace("\n", "\n    "))
    dc = DatasetCard.load("uoft-cs/cifar10")
    print("  dataset card (first 300 chars):\n   ", dc.text[:300].replace("\n", "\n    "))
except Exception as e:
    print("  (Hub not reachable from this machine - skipping live card download):", repr(e)[:100])

def load_cifar(n_train, n_test):
    """Try Hugging Face datasets first, then torchvision, then synthetic (smoke test only)."""
    if not SMOKE:
        try:
            from datasets import load_dataset
            ds = load_dataset("uoft-cs/cifar10")          # splits: train (50k), test (10k); features: img, label
            print("  loaded via Hugging Face datasets:", ds)
            def conv(split, n):
                s = ds[split].shuffle(seed=0).select(range(n))
                X = np.stack([np.array(im) for im in s["img"]]); return torch.tensor(X).permute(0, 3, 1, 2), torch.tensor(s["label"])
            Xtr, ytr = conv("train", n_train); Xte, yte = conv("test", n_test); return Xtr, ytr, Xte, yte, True
        except Exception as e:
            print("  HF datasets failed:", repr(e)[:80], "-> trying torchvision")
        try:
            from torchvision import datasets
            tr = datasets.CIFAR10("./data", train=True, download=True); te = datasets.CIFAR10("./data", train=False, download=True)
            r = np.random.default_rng(0); i = r.permutation(len(tr))[:n_train]; j = r.permutation(len(te))[:n_test]
            f = lambda d, k: (torch.tensor(d.data[k]).permute(0, 3, 1, 2), torch.tensor(np.array(d.targets)[k]))
            return (*f(tr, i), *f(te, j), True)
        except Exception as e:
            print("  torchvision failed:", repr(e)[:80])
    print("  !! USING SYNTHETIC DATA (smoke test only - numbers are NOT CIFAR-10 results)")
    g = torch.Generator().manual_seed(0); proto = torch.rand(10, 3, 32, 32, generator=g)
    def mk(n): y = torch.randint(0, 10, (n,), generator=g); return ((0.6 * proto[y] + 0.4 * torch.rand(n, 3, 32, 32, generator=g)) * 255).byte(), y
    return (*mk(n_train), *mk(n_test), False)

N_TR = 300 if SMOKE else (50000 if dev.type == "cuda" else 10000)
N_TE = 100 if SMOKE else 10000
Xtr, ytr, Xte, yte, real = load_cifar(N_TR, N_TE)
print(f"  train {tuple(Xtr.shape)} test {tuple(Xte.shape)} | real CIFAR-10: {real}")

# =============================================================== PART B: convolution & pooling in NumPy
print("\n=== B. Convolution and max-pooling implemented in NumPy ===")
def conv2d_naive(x, k, stride=1, pad=0):
    """x: (H,W) ; k: (kh,kw). Cross-correlation (what CNN libraries call 'convolution'). Explicit loops."""
    xp = np.pad(x, pad); kh, kw = k.shape
    H = (xp.shape[0] - kh) // stride + 1; W = (xp.shape[1] - kw) // stride + 1
    out = np.zeros((H, W))
    for i in range(H):
        for j in range(W):
            out[i, j] = np.sum(xp[i * stride:i * stride + kh, j * stride:j * stride + kw] * k)
    return out

def conv2d(x, w, b=None, stride=1, pad=0):
    """Vectorised multi-channel conv. x:(N,Cin,H,W) w:(Cout,Cin,kh,kw) -> (N,Cout,Ho,Wo)"""
    from numpy.lib.stride_tricks import sliding_window_view
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = sliding_window_view(xp, w.shape[2:], axis=(2, 3))[:, :, ::stride, ::stride]   # N,Cin,Ho,Wo,kh,kw
    out = np.einsum("nchwij,ocij->nohw", win, w)
    return out + (b.reshape(1, -1, 1, 1) if b is not None else 0)

def maxpool2d(x, size=2, stride=None):
    """x:(N,C,H,W)"""
    stride = stride or size
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(x, (size, size), axis=(2, 3))[:, :, ::stride, ::stride]
    return win.max(axis=(-1, -2))

# --- verification against PyTorch
rs = np.random.default_rng(0)
xt = rs.normal(size=(2, 3, 9, 9)); wt = rs.normal(size=(4, 3, 3, 3)); bt = rs.normal(size=4)
for s, p in [(1, 0), (1, 1), (2, 1), (3, 2)]:
    mine = conv2d(xt, wt, bt, s, p); ref = F.conv2d(torch.tensor(xt), torch.tensor(wt), torch.tensor(bt), stride=s, padding=p).numpy()
    print(f"  conv  stride={s} pad={p}: shape={mine.shape} max|diff vs torch|={np.abs(mine - ref).max():.2e}")
mine = maxpool2d(xt, 2); ref = F.max_pool2d(torch.tensor(xt), 2).numpy(); print(f"  maxpool 2x2: shape={mine.shape} max|diff vs torch|={np.abs(mine - ref).max():.2e}")
print("  naive loop == vectorised:", np.allclose(conv2d_naive(xt[0, 0], wt[0, 0], 2, 1), conv2d(xt[:1, :1], wt[:1, :1], None, 2, 1)[0, 0]))

# --- kernels on a real image
img = Xtr[next(i for i in range(len(ytr)) if ytr[i] == 3)].numpy().transpose(1, 2, 0).astype(float) / 255   # first 'cat'
gray = img @ np.array([0.299, 0.587, 0.114])
K = {
    "identity": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], float),
    "box blur": np.ones((3, 3)) / 9,
    "sharpen":  np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float),
    "Sobel-x (vertical edges)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float),
    "Sobel-y (horizontal edges)": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float),
    "Laplacian": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float),
}
fig, ax = plt.subplots(2, 4, figsize=(14, 7)); ax = ax.ravel(); ax[0].imshow(gray, cmap="gray"); ax[0].set_title("input (gray)")
for a, (n, k) in zip(ax[1:], K.items()): a.imshow(conv2d_naive(gray, k, 1, 1), cmap="gray"); a.set_title(n, fontsize=9)
for a in ax: a.axis("off")
ax[7].imshow(maxpool2d(gray[None, None], 2)[0, 0], cmap="gray"); ax[7].set_title("max-pool 2x2 (16x16)")
plt.tight_layout(); plt.savefig("p04_kernels.png", dpi=110); plt.show()

# --- kernel size / stride / padding
print("\n  Output size  O = floor((N + 2P - K)/S) + 1   (N=32)")
print("   K  S  P | O (formula) | O (measured)")
for K_, S_, P_ in [(3, 1, 0), (3, 1, 1), (5, 1, 2), (7, 1, 3), (3, 2, 1), (5, 2, 2), (3, 3, 0), (2, 2, 0)]:
    o_f = (32 + 2 * P_ - K_) // S_ + 1; o_m = conv2d_naive(np.zeros((32, 32)), np.ones((K_, K_)), S_, P_).shape[0]
    print(f"   {K_}  {S_}  {P_} |     {o_f:2d}      |     {o_m:2d}")

fig, ax = plt.subplots(3, 4, figsize=(14, 10))
for j, k in enumerate([3, 7, 15]):                       # kernel size effect (box blur)
    ax[0, j].imshow(conv2d_naive(gray, np.ones((k, k)) / k ** 2, 1, k // 2), cmap="gray"); ax[0, j].set_title(f"kernel {k}x{k} (more blur / larger receptive field)")
ax[0, 3].imshow(gray, cmap="gray"); ax[0, 3].set_title("original")
for j, s in enumerate([1, 2, 4]):                        # stride effect (Sobel-x)
    o = conv2d_naive(gray, K["Sobel-x (vertical edges)"], s, 1); ax[1, j].imshow(o, cmap="gray"); ax[1, j].set_title(f"stride {s} -> {o.shape}")
ax[1, 3].axis("off")
for j, p in enumerate([0, 1, 3]):                        # padding effect
    o = conv2d_naive(gray, np.ones((7, 7)) / 49, 1, p); ax[2, j].imshow(o, cmap="gray"); ax[2, j].set_title(f"7x7 kernel, pad {p} -> {o.shape}")
ax[2, 3].axis("off")
plt.tight_layout(); plt.savefig("p04_kernel_stride_pad.png", dpi=110); plt.show()
print("  Larger kernel = bigger receptive field, more params (K*K*Cin*Cout), smoother features.\n  Larger stride = downsampling, less compute, information loss. Padding ('same', P=(K-1)/2) preserves size and keeps border information.")

# =============================================================== PART C: CNN on CIFAR-10
print("\n=== C. Basic CNN on CIFAR-10 ===")
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1).to(dev); STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1).to(dev)
prep = lambda xb: ((xb.to(dev).float() / 255) - MEAN) / STD

class BasicCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 32x16x16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 64x8x8
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))   # 128x4x4
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Linear(256, 10))
    def forward(self, x): return self.classifier(self.features(x))

model = BasicCNN().to(dev); print(model); print("  parameters:", sum(p.numel() for p in model.parameters()))
opt = torch.optim.Adam(model.parameters(), 1e-3); EPOCHS = 2 if SMOKE else 12; BS = 128
n_val = len(Xtr) // 10; perm = torch.randperm(len(Xtr)); vi, ti = perm[:n_val], perm[n_val:]       # 10% validation split
H = {"tr_loss": [], "va_loss": [], "tr_acc": [], "va_acc": []}; t0 = time.time()

@torch.no_grad()
def eval_set(X, y):
    model.eval(); L = A = 0
    for s in range(0, len(X), 512):
        out = model(prep(X[s:s + 512])); yy = y[s:s + 512].to(dev); L += F.cross_entropy(out, yy, reduction="sum").item(); A += (out.argmax(1) == yy).sum().item()
    return L / len(X), A / len(X)

for ep in range(EPOCHS):
    model.train(); p = ti[torch.randperm(len(ti))]; tl = ta = 0
    for s in range(0, len(p), BS):
        b = p[s:s + BS]; xb = prep(Xtr[b]); yb = ytr[b].to(dev)
        out = model(xb); loss = F.cross_entropy(out, yb); opt.zero_grad(); loss.backward(); opt.step()
        tl += loss.item() * len(b); ta += (out.argmax(1) == yb).sum().item()
    vl, va = eval_set(Xtr[vi], ytr[vi])
    H["tr_loss"].append(tl / len(p)); H["tr_acc"].append(ta / len(p)); H["va_loss"].append(vl); H["va_acc"].append(va)
    print(f"  epoch {ep+1:2d}/{EPOCHS} train_loss={H['tr_loss'][-1]:.3f} train_acc={H['tr_acc'][-1]:.3f} val_loss={vl:.3f} val_acc={va:.3f}")
tl, ta = eval_set(Xte, yte); print(f"  TEST accuracy = {ta:.4f}  (trained {time.time()-t0:.0f}s on {dev})")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(H["tr_loss"], label="train"); ax[0].plot(H["va_loss"], label="val"); ax[0].set_title("Loss")
ax[1].plot(H["tr_acc"], label="train"); ax[1].plot(H["va_acc"], label="val"); ax[1].set_title("Accuracy")
for a in ax: a.legend(); a.set_xlabel("epoch"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("p04_cnn_training.png", dpi=110); plt.show()

# confusion matrix + sample predictions
model.eval()
with torch.no_grad(): pred = torch.cat([model(prep(Xte[s:s + 512])).argmax(1).cpu() for s in range(0, len(Xte), 512)])
cm = np.zeros((10, 10), int)
for t, p_ in zip(yte.numpy(), pred.numpy()): cm[t, p_] += 1
plt.figure(figsize=(7, 6)); plt.imshow(cm, cmap="Blues"); plt.xticks(range(10), CLASSES, rotation=60); plt.yticks(range(10), CLASSES); plt.colorbar()
plt.xlabel("predicted"); plt.ylabel("true"); plt.title("CIFAR-10 confusion matrix"); plt.tight_layout(); plt.savefig("p04_confusion.png", dpi=110); plt.show()
print("  per-class accuracy:", {c: round(float(cm[i, i] / max(1, cm[i].sum())), 2) for i, c in enumerate(CLASSES)})
fig, ax = plt.subplots(2, 6, figsize=(14, 5))
for a, i in zip(ax.ravel(), range(12)):
    a.imshow(Xte[i].permute(1, 2, 0).numpy()); a.axis("off"); ok = pred[i] == yte[i]; a.set_title(f"{CLASSES[pred[i]]}\n(true {CLASSES[yte[i]]})", color="g" if ok else "r", fontsize=8)
plt.tight_layout(); plt.savefig("p04_predictions.png", dpi=110); plt.show()

# first-layer filters
w = model.features[0].weight.detach().cpu(); w = (w - w.min()) / (w.max() - w.min())
fig, ax = plt.subplots(4, 8, figsize=(10, 5))
for a, f in zip(ax.ravel(), w): a.imshow(f.permute(1, 2, 0)); a.axis("off")
plt.suptitle("Learned 3x3 filters, conv layer 1"); plt.tight_layout(); plt.savefig("p04_filters.png", dpi=110); plt.show()

# =============================================================== PART D: write a model card for OUR model
torch.save(model.state_dict(), "basic_cnn_cifar10.pt")
card = f"""---
license: mit
library_name: pytorch
tags: [image-classification, cifar10, cnn]
datasets: [uoft-cs/cifar10]
metrics: [accuracy]
---
# BasicCNN for CIFAR-10

## Model description
3 x (Conv3x3 -> ReLU -> MaxPool2) feature extractor (32/64/128 channels) + dropout + 2-layer MLP head. {sum(p.numel() for p in model.parameters()):,} parameters.

## Intended use
Teaching / baseline for 10-class 32x32 image classification. Not for production.

## Training data
CIFAR-10 ({len(ti):,} train / {len(vi):,} val images used), per-channel mean/std normalisation, no augmentation.

## Training procedure
Adam lr=1e-3, batch 128, {EPOCHS} epochs, cross-entropy.

## Evaluation
Test accuracy on {len(Xte):,} images: **{ta:.4f}** (data: {"real CIFAR-10" if real else "SYNTHETIC - smoke test only"}).

## Limitations
Small receptive field, no augmentation or batch-norm -> overfits; weaker on cat/dog/bird classes. Trained on low-resolution images only.
"""
open("MODEL_CARD_basic_cnn.md", "w").write(card); print("\nWrote MODEL_CARD_basic_cnn.md and basic_cnn_cifar10.pt  (optional: model.push_to_hub / huggingface_hub.upload_file to publish)")
