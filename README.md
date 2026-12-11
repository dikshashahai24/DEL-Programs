# Deep Learning Lab — Programs 1–10

**Author:** Diksha Shah

Ten deep learning lab programs, from a single neuron to a Transformer built from scratch. They are written in **Python, NumPy and PyTorch**. Each program starts with its lab question as a docstring, prints the numbers needed for a report, and saves its plots as PNG files.

## Programs

| # | Program | Topic | Data | Framework |
|---|---------|-------|------|-----------|
| 1 | [p01_neuron_activations.py](p01_neuron_activations.py) | Artificial neuron; Sigmoid, Tanh, ReLU, Leaky ReLU, GELU and SiLU with their derivatives; gradient flow (Xavier vs He) | Synthetic | NumPy |
| 2 | [p02_mlp_backprop.py](p02_mlp_backprop.py) | Perceptron (AND/OR; fails on XOR) → MLP with backprop; numerical gradient check; zero/random/Xavier/He init | XOR, Fashion-MNIST | NumPy |
| 3 | [p03_optimizers_regularization.py](p03_optimizers_regularization.py) | Batch/SGD/mini-batch GD; SGD, Momentum, Nesterov, RMSprop, Adam, AdamW; LR schedules; dropout, L2, augmentation; early stopping; plain vs residual MLP | Fashion-MNIST | PyTorch |
| 4 | [p04_conv_cnn_cifar10.py](p04_conv_cnn_cifar10.py) | Hugging Face Hub and model cards; convolution and max-pooling in NumPy; kernel/stride/padding; basic CNN | CIFAR-10 | NumPy + PyTorch |
| 5 | [p05_resnet_transfer_gradcam.py](p05_resnet_transfer_gradcam.py) | Residual vs plain CNN; BatchNorm; augmentation; MobileNetV2 frozen vs fine-tuned; feature maps; Grad-CAM | CIFAR-10 | PyTorch |
| 6 | [p06_text_cnn_agnews.py](p06_text_cnn_agnews.py) | Multi-kernel 1D Text CNN vs mean-pool baseline; **extension:** character–word fusion and robustness to spelling errors, with ablation | AG News | PyTorch |
| 7 | [p07_rnn_bptt_numpy.py](p07_rnn_bptt_numpy.py) | RNN and backpropagation through time (BPTT) from scratch; gradient check; hidden-state visualisation | Free Spoken Digit Dataset (MFCC) | NumPy |
| 8 | [p08_rnn_lstm_gru.py](p08_rnn_lstm_gru.py) | SimpleRNN vs LSTM vs GRU on a memory task; vanishing/exploding gradients; clipping; stacked/bidirectional sentiment model with masking | Synthetic, IMDb | PyTorch |
| 9 | [p09_attention_pooling.py](p09_attention_pooling.py) | GRU + additive attention pooling; gated attention; patch ordering; CNN-GRU hybrid | Fashion-MNIST patch sequences | PyTorch |
| 10 | [p10_transformer.py](p10_transformer.py) | Scaled dot-product attention, multi-head attention, positional encoding and encoder block from scratch; **extension:** ConvTransformer; compared with TextCNN and BiGRU | AG News | PyTorch |

## Test results

Tested on Windows with Python 3.12 and PyTorch 2.15 (CPU):

| Program | Quick test (`--smoke`) | Real-data run |
|---|---|---|
| 1 | ✅ Pass | ✅ Pass |
| 2 | ✅ Pass | ✅ Pass: gradient check 7.8e-11, Fashion-MNIST test accuracy **86.1%** |
| 3–10 | ✅ Pass | Run on a GPU (Colab T4) to get the full results |

## Setup

```bash
git clone https://github.com/dikshashahai24/dl-lab-programs.git
cd dl-lab-programs
pip install -r requirements.txt
```

A GPU helps for Programs 3–6 and 8–10, but is not required. To use the free T4 GPU on **Google Colab**, choose *Runtime → Change runtime type → T4 GPU*, then run:

```python
!git clone https://github.com/dikshashahai24/dl-lab-programs.git
%cd dl-lab-programs
!pip -q install datasets huggingface_hub scikit-learn librosa matplotlib
!python main.py 4
```

## Running with `main.py`

```bash
python main.py              # interactive menu
python main.py 4            # run Program 4
python main.py 1 2 7        # run several programs
python main.py all          # run all 10
python main.py 3 --smoke    # fast dry run on synthetic data
python main.py --list       # list the programs
```

You can also run any program directly, for example `python p01_neuron_activations.py`.

### Options (environment variables)

| Variable | Effect |
|----------|--------|
| `SMOKE=1` | Quick dry run on synthetic data, which checks the code in seconds. Don't report these numbers. |
| `SEEDS=3` | Programs 6 and 9: averages over 3 seeds and reports mean ± std. |
| `MFCC_NPZ=path.npz` | Program 7: uses your own prepared MFCCs (`X: (N,T,D)`, `y: (N,)`, optional `speaker`) instead of downloading FSDD. |

Datasets download automatically on the first run: Fashion-MNIST and CIFAR-10 come from torchvision or Hugging Face, AG News and IMDb from Hugging Face, and FSDD from GitHub. An internet connection is needed.

## Outputs

Each program saves its figures, named `pNN_*.png`, in the repository folder. Examples include activation curves, training curves, confusion matrices, Grad-CAM grids, hidden-state heatmaps and attention maps. Program 4 also writes `MODEL_CARD_basic_cnn.md`. Generated files are listed in `.gitignore`, so they are not committed.

## Repository structure

```
dl-lab-programs/
├── main.py                 # menu / CLI launcher for all programs
├── p01_ ... p10_*.py       # the 10 lab programs
├── README_MARKS_GUIDE.md   # per-program notes: what to show and explain in the report
├── requirements.txt
└── .gitignore
```

For each program, [README_MARKS_GUIDE.md](README_MARKS_GUIDE.md) lists the key results, plots and theory points to cover in a lab report.
