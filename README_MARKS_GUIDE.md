# Deep Learning Lab – Programs 1–10: how to run and how to score full marks

Each `pNN_*.py` has the exact question as its docstring, then the full solution. Every script prints the numbers a report needs and saves PNG plots (`pNN_*.png`).

## Run (Google Colab, GPU: Runtime > Change runtime type > T4)
```
!pip -q install datasets huggingface_hub scikit-learn librosa matplotlib
!python p01_neuron_activations.py        # etc.  (or paste the file into a cell)
```
- `SMOKE=1 python pNN_*.py` = 10-second dry run on synthetic data (checks the code only; NEVER quote those numbers).
- `SEEDS=3 python p06_*.py` / `p09_*.py` give mean ± std (better for ablation tables).
- Programs 2, 3, 4, 5, 9 download Fashion-MNIST / CIFAR-10 (torchvision / Hugging Face). 6, 8, 10 use AG News / IMDb from Hugging Face. 7 clones FSDD from GitHub.

## Test status
All 10 programs were tested end-to-end with `python main.py all --smoke` (all passed). Programs 1 and 2 were also run on real data:
- Program 1: derivative checks and gradient-flow plots generated.
- Program 2: perceptron AND/OR = 1.00, XOR = 0.50 (as expected); MLP gradient check worst relative error 7.8e-11; Fashion-MNIST MLP test accuracy = 0.861.

For Programs 3-10, take the real-data numbers from your own run (GPU recommended).

Write your report from YOUR printed tables. If a result goes against the textbook story (e.g. attention does not beat the baseline), say so and explain – graders reward correct analysis more than a hoped-for outcome.

---
## Program 1 – Neuron & activations
**Show:** neuron class (w·x+b → f), 6 activations + derivatives plot, numeric derivative check, gradient-flow plot (30-layer net, Xavier vs He), saturation statistic.
**Say:** sigmoid max slope 0.25 → vanishing; tanh zero-centred but saturates; ReLU slope 1 but dying-ReLU; Leaky fixes it; GELU/SiLU smooth, used in Transformers/EfficientNet; He init for ReLU-family, Xavier for tanh/sigmoid.

## Program 2 – Perceptron → MLP
**Show:** AND/OR learned, XOR fails (acc 0.5, decision-boundary plot); MLP solves XOR with 4 tanh units; gradient check table (relative error < 1e-7); zero / random / Xavier / He loss + accuracy curves; final Fashion-MNIST MLP (ReLU hidden, softmax output, CE loss) + confusion matrix.
**Say:** zero init = symmetry, identical gradients, no learning; N(0,1) init saturates/explodes; softmax+CE gradient is (P−Y); XOR is not linearly separable.

## Program 3 – GD variants, optimizers, regularization
**Show:** batch/SGD/mini-batch loss + weight-space path; SGD vs Momentum vs Nesterov vs RMSprop vs Adam vs AdamW; constant vs Step/Cosine/Exp schedules; overfit baseline (train≫val) then dropout / L2 / augmentation / combined; early stopping (best epoch marked); plain vs residual MLP (equal params, shallow and deep).
**Say:** use the SAME seed/epochs when comparing (the script does); L2 ≠ weight decay for Adam (AdamW decouples); early stopping = regularization by limiting training; skip connection gives dy/dx = 1 + dF/dx.

## Program 4 – Hugging Face Hub, conv/pool in NumPy, CNN
**Show:** Hub model/dataset card printed, `load_dataset("uoft-cs/cifar10")`, NumPy conv (naive + vectorised) matched to PyTorch, max-pool, Sobel/blur/sharpen outputs, output-size table `O=⌊(N+2P−K)/S⌋+1`, kernel/stride/padding figure, CNN curves + test acc + confusion matrix + learned filters, generated model card `MODEL_CARD_basic_cnn.md`.
**Say:** parameters = K·K·Cin·Cout + Cout; padding "same" = (K−1)/2; stride downsamples; pooling gives small translation invariance.

## Program 5 – Residual CNN, BN, augmentation, transfer learning, Grad-CAM
**Show:** 6-run table (plain/residual × BN × augmentation) with params and test acc; frozen vs partial fine-tuning (trainable params, accuracy, time) with MobileNetV2 (needs internet for ImageNet weights – works on Colab); feature maps (stem / stage 1 / stage 3); Grad-CAM grid for both models.
**Say:** residual y = F(x)+x; BN stabilises/speeds training; frozen = fast, little overfit; partial fine-tuning = better adaptation, lower LR for pretrained layers; Grad-CAM = ReLU(Σ_k mean(∂score/∂A_k)·A_k).

## Program 6 – 1D CNN text classifier (AG News)
**Extension:** character–word fusion + spelling-noise robustness.
**Show:** ablation table (mean-pool baseline / word CNN / char CNN / fusion / fusion + noisy-training) on clean AND typo-corrupted test text (p=0.15, 0.30) with accuracy, macro-F1, params, time; confusion matrix; strongest n-gram per kernel size. Use `SEEDS=3` for ±std.
**Say:** kernels 2–5 = n-gram detectors; max-over-time pooling = position-invariant; char branch maps misspelt words to still-meaningful features.

## Program 7 – NumPy RNN + BPTT + spoken digits
**Show:** BPTT gradient check, training curves, confusion matrix, hidden-state heatmaps + PCA trajectories, gradient-norm-per-time-step plot.
**Say:** BPTT = backprop through the unrolled net, weight gradients summed over time; vanishing/exploding from repeated Whh^T·tanh′; clipping + orthogonal init used; test speaker is unseen (honest, so lower than seen-speaker val).

## Program 8 – RNN vs LSTM vs GRU
**Show:** memory-task accuracy vs T (with ± std), gradient-per-step plot (vanishing vs exploding), clipping on/off, sentiment table (SimpleRNN / GRU / LSTM / 2-layer / bidirectional / no-mask) with params, time, accuracy.
**Say:** LSTM 4 gate blocks, GRU 3, RNN 1 (params ratio ≈ 4:3:1); bidirectional doubles params; pack_padded_sequence = masking; clipping fixes explosion not vanishing; LSTM forget-bias 1 trick.

## Program 9 – Attention pooling (Fashion-MNIST patches)
**Show:** baseline GRU-last vs mean vs attention vs gated attention vs CNN-GRU+attention (± std); patch-ordering study (row, column, snake, random); attention maps over the 7×7 patch grid; attention entropy.
**Say:** α_t = softmax(vᵀ tanh(W h_t)); pooled = Σ α_t h_t; gives a direct gradient path to early states; gated version = tanh ⊙ sigmoid.

## Program 10 – Transformer
**Show:** unit tests (SDPA/MHA match PyTorch, padding invariance, positional encoding), final table: accuracy, macro-F1, params, time, peak GPU MB for TextCNN, BiGRU, Transformer, no-PE ablation, ConvTransformer (extension); attention heatmaps for every head/layer.
**Say:** Attention = softmax(QKᵀ/√d_k)V (√d_k keeps softmax out of saturation); positional encoding needed because attention is permutation-invariant; padding mask sets scores to −∞; cost O(L²).
