"""
PROGRAM 5 - Residual CNNs, augmentation, batch-norm, transfer learning, feature maps, Grad-CAM
QUESTION: Implement residual connections and compare plain and residual CNNs. Apply data augmentation
and batch normalization. Using a pretrained lightweight CNN, compare frozen feature extraction with
partial fine-tuning on a CIFAR-10 subset. Visualize feature maps and Grad-CAM explanations.

Install (Colab): pip install -q datasets   (torchvision is preinstalled)
SMOKE=1 -> synthetic data + untrained backbone, tiny run. Real run: use a GPU (T4 is fine, ~10 min).
"""
import os, time, copy
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt

SMOKE = os.environ.get("SMOKE") == "1"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0); np.random.seed(0)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# ------------------------------------------------------------------ data (CIFAR-10 subset)
def load_cifar(n_train, n_test):
    if not SMOKE:
        try:
            from datasets import load_dataset
            ds = load_dataset("uoft-cs/cifar10")
            def conv(split, n):
                s = ds[split].shuffle(seed=0).select(range(n)); X = np.stack([np.array(im) for im in s["img"]])
                return torch.tensor(X).permute(0, 3, 1, 2), torch.tensor(s["label"])
            return (*conv("train", n_train), *conv("test", n_test), True)
        except Exception as e: print("  HF datasets failed:", repr(e)[:70], "-> torchvision")
        try:
            from torchvision import datasets
            tr = datasets.CIFAR10("./data", train=True, download=True); te = datasets.CIFAR10("./data", train=False, download=True)
            r = np.random.default_rng(0); i = r.permutation(len(tr))[:n_train]; j = r.permutation(len(te))[:n_test]
            f = lambda d, k: (torch.tensor(d.data[k]).permute(0, 3, 1, 2), torch.tensor(np.array(d.targets)[k]))
            return (*f(tr, i), *f(te, j), True)
        except Exception as e: print("  torchvision failed:", repr(e)[:70])
    print("  !! USING SYNTHETIC DATA (smoke test only - numbers are NOT CIFAR-10 results)")
    g = torch.Generator().manual_seed(0); proto = torch.rand(10, 3, 32, 32, generator=g)
    def mk(n): y = torch.randint(0, 10, (n,), generator=g); return ((0.6 * proto[y] + 0.4 * torch.rand(n, 3, 32, 32, generator=g)) * 255).byte(), y
    return (*mk(n_train), *mk(n_test), False)

N_TR, N_TE = (256, 128) if SMOKE else (8000, 2000)
Xtr, ytr, Xte, yte, real = load_cifar(N_TR, N_TE)
nv = len(Xtr) // 8; Xva, yva, Xtr, ytr = Xtr[:nv], ytr[:nv], Xtr[nv:], ytr[nv:]
print(f"train {tuple(Xtr.shape)} val {tuple(Xva.shape)} test {tuple(Xte.shape)} | real CIFAR-10: {real} | device {dev}")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(dev); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(dev)   # ImageNet stats (used for all models)
prep = lambda xb, size=None: (lambda x: (F.interpolate(x, size=size, mode="bilinear", align_corners=False) if size else x))(((xb.to(dev).float() / 255) - MEAN) / STD)

def augment(x):
    """Vectorised per-sample random crop (shift up to 4px of 32) + horizontal flip via affine grid. x: normalised float tensor."""
    B, _, H, W = x.shape
    flip = (torch.rand(B, device=x.device) < 0.5).float() * 2 - 1                 # -1 => flip
    shift = (torch.rand(B, 2, device=x.device) * 2 - 1) * (4 / (H / 2))           # +-4 px in normalised coords
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0] = flip; theta[:, 1, 1] = 1; theta[:, :, 2] = shift
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)

# ================================================================== PART A: plain vs residual CNN
def cbr(i, o, bn):  return [nn.Conv2d(i, o, 3, padding=1, bias=not bn)] + ([nn.BatchNorm2d(o)] if bn else []) + [nn.ReLU()]

class PlainBlock(nn.Module):            # two convs, NO skip
    def __init__(self, i, o, bn):
        super().__init__(); self.f = nn.Sequential(*cbr(i, o, bn), nn.Conv2d(o, o, 3, padding=1, bias=not bn), *([nn.BatchNorm2d(o)] if bn else []), nn.ReLU())
    def forward(self, x): return self.f(x)

class ResBlock(nn.Module):              # y = ReLU( F(x) + shortcut(x) )
    def __init__(self, i, o, bn):
        super().__init__()
        self.f = nn.Sequential(*cbr(i, o, bn), nn.Conv2d(o, o, 3, padding=1, bias=not bn), *([nn.BatchNorm2d(o)] if bn else []))
        self.sc = nn.Identity() if i == o else nn.Sequential(nn.Conv2d(i, o, 1, bias=not bn), *([nn.BatchNorm2d(o)] if bn else []))   # 1x1 projection when channels change
    def forward(self, x): return F.relu(self.f(x) + self.sc(x))

class SmallNet(nn.Module):
    def __init__(self, kind="residual", bn=True, width=32, blocks_per_stage=2):
        super().__init__(); B = ResBlock if kind == "residual" else PlainBlock
        layers, c = [*cbr(3, width, bn)], width
        self.ends = {"stem": len(layers) - 1}
        for s, mult in enumerate([1, 2, 4]):
            for k in range(blocks_per_stage): layers.append(B(c, width * mult, bn)); c = width * mult
            self.ends[f"stage {s+1}"] = len(layers) - 1
            if s < 2: layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers); self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 10))
    def forward(self, x): return self.head(self.features(x))

@torch.no_grad()
def evaluate(model, X, y, size=None, bs=256):
    model.eval(); L = A = 0
    for s in range(0, len(X), bs):
        out = model(prep(X[s:s + bs], size)); yy = y[s:s + bs].to(dev); L += F.cross_entropy(out, yy, reduction="sum").item(); A += (out.argmax(1) == yy).sum().item()
    return L / len(X), A / len(X)

def fit(model, params, epochs, lr, aug=False, size=None, bs=64, train_mode_fn=None, wd=5e-4, quiet=False):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd) if not isinstance(params, torch.optim.Optimizer) else params
    steps = epochs * ((len(Xtr) + bs - 1) // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps)
    H = {"tr_loss": [], "va_loss": [], "va_acc": [], "time": []}
    for ep in range(epochs):
        t0 = time.time(); (train_mode_fn or (lambda: model.train()))(); p = torch.randperm(len(Xtr)); tl = 0
        for s in range(0, len(p), bs):
            b = p[s:s + bs]; xb = prep(Xtr[b], size)
            if aug: xb = augment(xb)
            loss = F.cross_entropy(model(xb), ytr[b].to(dev)); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(b)
        vl, va = evaluate(model, Xva, yva, size); H["tr_loss"].append(tl / len(p)); H["va_loss"].append(vl); H["va_acc"].append(va); H["time"].append(time.time() - t0)
        if not quiet and (ep + 1) % max(1, epochs // 5) == 0: print(f"    ep {ep+1:2d}/{epochs} train_loss={H['tr_loss'][-1]:.3f} val_loss={vl:.3f} val_acc={va:.3f}")
    return H

n_params = lambda m, only_trainable=False: sum(p.numel() for p in m.parameters() if (p.requires_grad or not only_trainable))
EP = 2 if SMOKE else 20
print("\n=== A. Plain vs Residual CNN (same width/depth) x BatchNorm x Augmentation ===")
EXPS = [  # (name, kind, bn, aug)
    ("plain    | no BN | no aug", "plain", False, False),
    ("residual | no BN | no aug", "residual", False, False),
    ("plain    | BN    | no aug", "plain", True, False),
    ("residual | BN    | no aug", "residual", True, False),
    ("plain    | BN    | aug",    "plain", True, True),
    ("residual | BN    | aug",    "residual", True, True),
]
resA, models = {}, {}
for name, kind, bn, aug in EXPS:
    torch.manual_seed(0); m = SmallNet(kind, bn, blocks_per_stage=3 if not SMOKE else 1).to(dev)
    H = fit(m, m.parameters(), EP, 2e-3, aug=aug, quiet=True); _, te = evaluate(m, Xte, yte); resA[name] = H; models[name] = m
    print(f"  {name} | params={n_params(m):,} | final train loss={H['tr_loss'][-1]:.3f} | val acc={H['va_acc'][-1]:.3f} | TEST acc={te:.4f}")
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for n, H in resA.items(): ax[0].plot(H["tr_loss"], label=n); ax[1].plot(H["va_acc"], label=n)
ax[0].set_title("Training loss"); ax[1].set_title("Validation accuracy")
for a in ax: a.legend(fontsize=7); a.grid(alpha=.3); a.set_xlabel("epoch")
plt.tight_layout(); plt.savefig("p05_plain_vs_residual.png", dpi=110); plt.show()

# ================================================================== PART B: transfer learning (MobileNetV2)
print("\n=== B. Pretrained MobileNetV2: frozen feature extraction vs partial fine-tuning ===")
from torchvision import models as tvm
SIZE = 64 if SMOKE else 96                     # upsample 32x32 -> 96x96 so ImageNet filters see object-sized patterns
def load_mobilenet():
    try:
        w = None if SMOKE else tvm.MobileNet_V2_Weights.IMAGENET1K_V1
        m = tvm.mobilenet_v2(weights=w)
        if SMOKE: print("  (SMOKE: random-init backbone)")
    except Exception as e:
        print("  !! could not download pretrained weights:", repr(e)[:80], "-> RANDOM INIT (results meaningless for transfer learning)"); m = tvm.mobilenet_v2(weights=None)
    for mod in m.modules():
        if hasattr(mod, "inplace"): mod.inplace = False        # needed for clean Grad-CAM hooks
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 10)); return m.to(dev)

EPT = 2 if SMOKE else 6
# (1) FROZEN: backbone fixed (and BN in eval mode), only the new linear head trains
mf = load_mobilenet()
for p in mf.features.parameters(): p.requires_grad = False
def mode_frozen(): mf.train(); mf.features.eval()
t0 = time.time(); Hf = fit(mf, mf.classifier.parameters(), EPT, 1e-3, size=SIZE, train_mode_fn=mode_frozen, wd=1e-4); tf = time.time() - t0
_, acc_f = evaluate(mf, Xte, yte, SIZE)
print(f"  FROZEN       | trainable params={n_params(mf, True):>9,} | val acc={Hf['va_acc'][-1]:.3f} | TEST acc={acc_f:.4f} | {tf:.0f}s")

# (2) PARTIAL FINE-TUNE: unfreeze last 3 inverted-residual blocks + head; smaller LR for pretrained layers
mp = load_mobilenet()
for p in mp.features.parameters(): p.requires_grad = False
UNFREEZE = list(range(15, 19))                                  # features[15..18]
for i in UNFREEZE:
    for p in mp.features[i].parameters(): p.requires_grad = True
def mode_partial():
    mp.train(); mp.features.eval()
    for i in UNFREEZE: mp.features[i].train()                  # BN of the unfrozen blocks adapts, frozen ones keep ImageNet stats
opt = torch.optim.AdamW([{"params": [p for i in UNFREEZE for p in mp.features[i].parameters()], "lr": 3e-4},
                         {"params": mp.classifier.parameters(), "lr": 1e-3}], weight_decay=1e-4)
t0 = time.time(); Hp = fit(mp, opt, EPT, None, size=SIZE, train_mode_fn=mode_partial); tp = time.time() - t0
_, acc_p = evaluate(mp, Xte, yte, SIZE)
print(f"  PARTIAL-FT   | trainable params={n_params(mp, True):>9,} | val acc={Hp['va_acc'][-1]:.3f} | TEST acc={acc_p:.4f} | {tp:.0f}s")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for n, H in (("frozen", Hf), ("partial fine-tune", Hp)): ax[0].plot(H["tr_loss"], label=n); ax[1].plot(H["va_acc"], label=n)
ax[0].set_title("Training loss"); ax[1].set_title("Validation accuracy")
for a in ax: a.legend(); a.grid(alpha=.3); a.set_xlabel("epoch")
plt.tight_layout(); plt.savefig("p05_frozen_vs_finetune.png", dpi=110); plt.show()

# ================================================================== PART C: feature maps
print("\n=== C. Feature-map visualisation ===")
def feature_maps(model, layers, x):
    acts = {}; hs = [l.register_forward_hook(lambda m, i, o, n=n: acts.__setitem__(n, o.detach().cpu())) for n, l in layers.items()]
    model.eval();
    with torch.no_grad(): model(x)
    for h in hs: h.remove()
    return acts
idx = int(next(i for i in range(len(yte)) if yte[i] == 3 or i == len(yte) - 1)); x0 = prep(Xte[idx:idx + 1])
net = models["residual | BN    | aug"]
acts = feature_maps(net, {"stem (conv-BN-ReLU)": net.features[net.ends["stem"]], "end of stage 1": net.features[net.ends["stage 1"]], "end of stage 3": net.features[net.ends["stage 3"]]}, x0)
fig, ax = plt.subplots(len(acts) + 1, 8, figsize=(14, 2 * (len(acts) + 1)))
ax[0, 0].imshow(Xte[idx].permute(1, 2, 0)); ax[0, 0].set_title(CLASSES[yte[idx]], fontsize=8)
for a in ax[0]: a.axis("off")
for r, (n, a_) in enumerate(acts.items(), start=1):
    for c in range(8): ax[r, c].imshow(a_[0, c], cmap="viridis"); ax[r, c].axis("off")
    ax[r, 0].set_title(f"{n}  {tuple(a_.shape[1:])}", fontsize=8, loc="left")
plt.tight_layout(); plt.savefig("p05_feature_maps.png", dpi=110); plt.show()
print("  Early layers = edges/colour blobs at high resolution; deeper layers = more abstract, lower resolution, class-specific.")

# ================================================================== PART D: Grad-CAM
print("\n=== D. Grad-CAM (fine-tuned MobileNetV2 and the residual CNN) ===")
def grad_cam(model, layer, x, cls=None):
    """Grad-CAM (Selvaraju et al.): weights = GAP of d score / d A_k ; cam = ReLU(sum_k w_k A_k)."""
    store = {}
    def fwd_hook(m, i, o):
        store["A"] = o; o.register_hook(lambda g: store.__setitem__("G", g))     # returns None -> output unchanged
    h1 = layer.register_forward_hook(fwd_hook)
    model.eval(); model.zero_grad(); out = model(x)
    cls = out.argmax(1).item() if cls is None else cls
    out[0, cls].backward(); h1.remove()
    A, G = store["A"].detach(), store["G"].detach()
    w = G.mean(dim=(2, 3), keepdim=True); cam = F.relu((w * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8); return cam.cpu().numpy(), cls, out.softmax(1)[0, cls].item()

picks = list(range(0, min(len(yte), 400), max(1, min(len(yte), 400) // 8)))[:8]
fig, ax = plt.subplots(4, 8, figsize=(16, 8.5))
for c, i in enumerate(picks):
    img = Xte[i].permute(1, 2, 0).numpy() / 255.
    for r, (nm, mdl, lyr, sz) in enumerate([("MobileNetV2 (fine-tuned)", mp, mp.features[-1], SIZE), ("ResCNN", net, net.features[-1], None)]):
        x = prep(Xte[i:i + 1], sz); cam, cls, pr = grad_cam(mdl, lyr, x)
        ax[2 * r, c].imshow(img); ax[2 * r, c].set_title(f"true: {CLASSES[yte[i]]}", fontsize=8); ax[2 * r, c].axis("off")
        camr = F.interpolate(torch.tensor(cam)[None, None], size=(32, 32), mode="bilinear")[0, 0].numpy()
        ax[2 * r + 1, c].imshow(img); ax[2 * r + 1, c].imshow(camr, cmap="jet", alpha=.5)
        ax[2 * r + 1, c].set_title(f"{nm.split()[0]} pred: {CLASSES[cls]} ({pr:.2f})", fontsize=7, color="g" if cls == yte[i] else "r"); ax[2 * r + 1, c].axis("off")
plt.tight_layout(); plt.savefig("p05_gradcam.png", dpi=110); plt.show()
print("  Bright (red) regions = pixels that most increased the predicted-class score. Check whether the model looks at the object or the background (shortcut learning).")

print(f"""
SUMMARY TABLE (fill the report from YOUR numbers above)
  frozen   : TEST acc {acc_f:.4f}, trainable params {n_params(mf, True):,}, {tf:.0f}s
  partial  : TEST acc {acc_p:.4f}, trainable params {n_params(mp, True):,}, {tp:.0f}s
Frozen = fast, safe with little data, but features are ImageNet-specific. Partial fine-tuning adapts high-level
features to CIFAR-10 (usually higher accuracy) at a higher compute cost and some overfitting risk -> use a smaller LR for pretrained layers.
""")
