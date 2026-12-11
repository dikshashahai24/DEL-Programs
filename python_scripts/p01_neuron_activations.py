"""
PROGRAM 1 - Basic Neuron and Activation Functions
QUESTION: Implement an artificial neuron using inputs, weights, bias, and configurable
activation functions. Visualise Sigmoid, Tanh, ReLU, Leaky ReLU, GELU, and SiLU with their
derivatives, and investigate their influence on gradient flow.

Pure NumPy + Matplotlib. Runs in seconds on CPU.
"""
import math
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

np.random.seed(0)

# ---------------------------------------------------------------- activations
_erf = np.vectorize(math.erf)

def sigmoid(x):  return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
def d_sigmoid(x): s = sigmoid(x); return s * (1 - s)

def tanh(x):     return np.tanh(x)
def d_tanh(x):   return 1 - np.tanh(x) ** 2

def relu(x):     return np.maximum(0, x)
def d_relu(x):   return (x > 0).astype(float)

def leaky_relu(x, a=0.01):   return np.where(x > 0, x, a * x)
def d_leaky_relu(x, a=0.01): return np.where(x > 0, 1.0, a)

def gelu(x):  # exact: x * Phi(x)
    return 0.5 * x * (1 + _erf(x / np.sqrt(2)))
def d_gelu(x):  # Phi(x) + x * phi(x)
    Phi = 0.5 * (1 + _erf(x / np.sqrt(2)))
    phi = np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)
    return Phi + x * phi

def silu(x):    return x * sigmoid(x)          # a.k.a. Swish
def d_silu(x):  s = sigmoid(x); return s * (1 + x * (1 - s))

ACTIVATIONS = {
    "sigmoid":    (sigmoid, d_sigmoid),
    "tanh":       (tanh, d_tanh),
    "relu":       (relu, d_relu),
    "leaky_relu": (leaky_relu, d_leaky_relu),
    "gelu":       (gelu, d_gelu),
    "silu":       (silu, d_silu),
}

# ---------------------------------------------------------------- the neuron
class Neuron:
    """y = f(w . x + b) with a configurable activation f."""
    def __init__(self, n_inputs, activation="sigmoid", seed=0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 1 / np.sqrt(n_inputs), n_inputs)
        self.b = 0.0
        self.act, self.dact = ACTIVATIONS[activation]
        self.name = activation

    def forward(self, x):
        self.x = np.asarray(x, float)
        self.z = self.x @ self.w + self.b          # pre-activation
        self.a = self.act(self.z)                  # output
        return self.a

    def backward(self, dL_da):
        dz = dL_da * self.dact(self.z)             # chain rule through f
        self.dw = dz * self.x                      # dL/dw
        self.db = dz                               # dL/db
        return dz * self.w                         # dL/dx

# demo of the neuron on one input, all activations
x = np.array([0.5, -1.2, 2.0])
print("Neuron demo  x =", x)
for name in ACTIVATIONS:
    n = Neuron(3, name)
    out = n.forward(x)
    n.backward(1.0)
    print(f"  {name:11s} z={n.z:+.4f}  a={out:+.4f}  dw={np.round(n.dw,4)}  db={n.db:+.4f}")

# ---------------------------------------------------------------- plots: f and f'
xs = np.linspace(-6, 6, 600)
fig, axes = plt.subplots(2, 6, figsize=(22, 6), sharex=True)
for i, (name, (f, df)) in enumerate(ACTIVATIONS.items()):
    axes[0, i].plot(xs, f(xs), lw=2);  axes[0, i].set_title(name);   axes[0, i].grid(alpha=.3)
    axes[1, i].plot(xs, df(xs), lw=2, c="C3"); axes[1, i].set_title(name + "  (derivative)"); axes[1, i].grid(alpha=.3)
    axes[1, i].set_xlabel("x")
axes[0, 0].set_ylabel("f(x)"); axes[1, 0].set_ylabel("f'(x)")
plt.tight_layout(); plt.savefig("p01_activations.png", dpi=120); plt.show()

# overlay for easy comparison
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for name, (f, df) in ACTIVATIONS.items():
    ax[0].plot(xs, f(xs), label=name); ax[1].plot(xs, df(xs), label=name)
ax[0].set_title("Activations"); ax[1].set_title("Derivatives")
ax[0].set_ylim(-2, 6); ax[1].set_ylim(-0.3, 1.3)
for a in ax: a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("p01_overlay.png", dpi=120); plt.show()

# ---------------------------------------------------------------- numerical check of derivatives
print("\nDerivative check (analytic vs central difference, max abs error):")
h = 1e-5; t = np.linspace(-5, 5, 101); t = t[np.abs(t) > 1e-3]   # skip the kink at 0
for name, (f, df) in ACTIVATIONS.items():
    num = (f(t + h) - f(t - h)) / (2 * h)
    print(f"  {name:11s} {np.max(np.abs(num - df(t))):.2e}")

# ---------------------------------------------------------------- gradient flow in a deep net
# Deep MLP (L layers, width W). Backpropagate a unit gradient from the output and record
# the mean |dL/dW| at every layer. Vanishing gradient shows as an exponential decay with depth.
def grad_flow(act_name, L=30, W=64, init="xavier", seed=0):
    f, df = ACTIVATIONS[act_name]
    rng = np.random.default_rng(seed)
    Ws = []
    for _ in range(L):
        std = np.sqrt(1 / W) if init == "xavier" else np.sqrt(2 / W)    # Xavier / He (fan_in = fan_out)
        Ws.append(rng.normal(0, std, (W, W)))
    a = rng.normal(size=(W, 32))                       # batch of 32
    zs, as_ = [], [a]
    for Wl in Ws:
        z = Wl @ a; a = f(z); zs.append(z); as_.append(a)
    delta = np.ones_like(a) / 32                       # dL/da_L (L = sum of outputs / batch)
    g = np.zeros(L)
    for l in reversed(range(L)):
        dz = delta * df(zs[l])
        g[l] = np.mean(np.abs(dz @ as_[l].T))          # |dL/dW_l|
        delta = Ws[l].T @ dz
    return g

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for init, a in zip(["xavier", "he"], ax):
    for name in ACTIVATIONS:
        g = grad_flow(name, init=init)
        a.semilogy(np.arange(1, len(g) + 1), g + 1e-30, label=name, lw=2)
    a.set_title(f"Gradient magnitude per layer (30 layers, {init} init)")
    a.set_xlabel("layer (1 = closest to input)"); a.set_ylabel("mean |dL/dW|"); a.legend(); a.grid(alpha=.3, which="both")
plt.tight_layout(); plt.savefig("p01_gradient_flow.png", dpi=120); plt.show()

print("\nGradient at layer 1 (input side) / layer 30 (output side), Xavier init:")
for name in ACTIVATIONS:
    g = grad_flow(name)
    print(f"  {name:11s} layer1={g[0]:.3e}  layer30={g[-1]:.3e}  ratio={g[0]/g[-1]:.3e}")

# saturation statistic: fraction of |f'(x)| < 0.01 for x ~ N(0, 3^2)
big = np.random.default_rng(1).normal(0, 3, 100000)
print("\nFraction of near-zero gradient (|f'|<0.01) for pre-activations ~ N(0,3^2):")
for name, (f, df) in ACTIVATIONS.items():
    print(f"  {name:11s} {np.mean(np.abs(df(big)) < 0.01):.3f}")

print("""
CONCLUSIONS (write these in your report / say in viva)
- Sigmoid: max slope 0.25, tanh: max slope 1. Both saturate for |x|>~4, so the gradient is
  multiplied by <1 at every layer -> vanishing gradient (sigmoid worst; not zero-centred).
- ReLU: slope exactly 1 for x>0 so gradient passes undiminished, but slope 0 for x<0 -> 'dying ReLU'.
- Leaky ReLU keeps a small slope (0.01) for x<0, which fixes dying ReLU.
- GELU and SiLU are smooth, non-monotonic near 0, behave like ReLU for large |x|; used in Transformers/modern CNNs.
  Their slope near 0 is ~0.5, so under Xavier init their gradient also shrinks with depth - compare the two panels (He vs Xavier).
- He init suits ReLU-family; Xavier suits tanh/sigmoid.
""")
