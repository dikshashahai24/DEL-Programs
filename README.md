# Deep Learning Lab — Programs 1–10

**Author:** Diksha Shah

Ten deep learning lab programs, from a single neuron to a Transformer built from scratch. They are written in **Python, NumPy and PyTorch**. Each program is a **Jupyter notebook** (`Program_NN_*.ipynb`) that opens with the lab question, splits the work into sections, and shows its results and plots inline. The same code is in [`python_scripts/`](python_scripts) as plain `.py` files.

## Programs

| # | Notebook / Script | Topic | Data | Framework |
|---|---------|-------|------|-----------|
| 1 | [Neuron and Activation Functions](Program_01_Neuron_and_Activation_Functions.ipynb) · [script](python_scripts/p01_neuron_activations.py) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dikshashahai24/dl-lab-programs/blob/main/Program_01_Neuron_and_Activation_Functions.ipynb) | Artificial neuron; Sigmoid, Tanh, ReLU, Leaky ReLU, GELU and SiLU with their derivatives; gradient flow (Xavier vs He) | Synthetic | NumPy |
| 2 | [MLP Backpropagation](Program_02_MLP_Backpropagation.ipynb) · [script](python_scripts/p02_mlp_backprop.py) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dikshashahai24/dl-lab-programs/blob/main/Program_02_MLP_Backpropagation.ipynb) | Perceptron (AND/OR; fails on XOR) → MLP with backprop; numerical gradient check; zero/random/Xavier/He init | XOR, Fashion-MNIST | NumPy |
| 3 | [Optimizers and Regularization](Program_03_Optimizers_and_Regularization.ipynb) · [script](python_scripts/p03_optimizers_regularization.py) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dikshashahai24/dl-lab-programs/blob/main/Program_03_Optimizers_and_Regularization.ipynb) | Batch/SGD/mini-batch GD; SGD, Momentum, Nesterov, RMSprop, Adam, AdamW; LR schedules; dropout, L2, augmentation; early stopping; plain vs residual MLP | Fashion-MNIST | PyTorch |
| 4 | [Convolution and CNN CIFAR10](Program_04_Convolution_and_CNN_CIFAR10.ipynb) · [script](python_scripts/p04_conv_cnn_cifar10.py) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dikshashahai24/dl-lab-programs/blob/main/Program_04_Convolution_and_CNN_CIFAR10.ipynb) | Hugging Face Hub and model cards; convolution and max-pooling in NumPy; kernel/stride/padding; basic CNN | CIFAR-10 | NumPy + PyTorch |
| 5 | [ResNet Transfer Learning GradCAM](Program_05_ResNet_Transfer_Learning_GradCAM.ipynb) · [script](python_scripts/p05_resnet_transfer_gradcam.py) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dikshashahai24/dl-lab-programs/blob/main/Program_05_ResNet_Transfer_Learning_GradCAM.ipynb) | Residual vs plain CNN; BatchNorm; augmentation; MobileNetV2 frozen vs fine-tuned; feature maps; Grad-CAM | CIFAR-10 | PyTorch |
| 6 | [Text CNN AG News](Program_06_Text_CNN_AG_News.ipynb) · [script](python_scripts/p06_text_cnn_agnews.py) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dikshashahai24/dl-lab-programs/blob/main/Program_06_Text_CNN_AG_News.ipynb) | Multi-kernel 1D Text CNN vs mean-pool baseline; **extension:** character–word fusion and robustness to spelling errors, with ablation | AG News | PyTorch |
| 7 | [RNN BPTT Spoken Digits](Program_07_RNN_BPTT_Spoken_Digits.ipynb) · [script](python_scripts/p07_rnn_bptt_numpy.py) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dikshashahai24/dl-lab-programs/blob/main/Program_07_RNN_BPTT_Spoken_Digits.ipynb) | RNN and backpropagation through time (BPTT) from scratch; gradient check; hidden-state visualisation | Free Spoken Digit Dataset (MFCC) | NumPy |
| 8 | [RNN vs LSTM vs GRU](Program_08_RNN_vs_LSTM_vs_GRU.ipynb) · [script](python_scripts/p08_rnn_lstm_gru.py) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dikshashahai24/dl-lab-programs/blob/main/Program_08_RNN_vs_LSTM_vs_GRU.ipynb) | SimpleRNN vs LSTM vs GRU on a memory task; vanishing/exploding gradients; clipping; stacked/bidirectional sentiment model with masking | Synthetic, IMDb | PyTorch |
| 9 | [Attention Pooling GRU](Program_09_Attention_Pooling_GRU.ipynb) · [script](python_scripts/p09_attention_pooling.py) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dikshashahai24/dl-lab-programs/blob/main/Program_09_Attention_Pooling_GRU.ipynb) | GRU + additive attention pooling; gated attention; patch ordering; CNN-GRU hybrid | Fashion-MNIST patch sequences | PyTorch |
| 10 | [Transformer from Scratch](Program_10_Transformer_from_Scratch.ipynb) · [script](python_scripts/p10_transformer.py) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dikshashahai24/dl-lab-programs/blob/main/Program_10_Transformer_from_Scratch.ipynb) | Scaled dot-product attention, multi-head attention, positional encoding and encoder block from scratch; **extension:** ConvTransformer; compared with TextCNN and BiGRU | AG News | PyTorch |

## Test results

Tested on Windows with Python 3.12 and PyTorch 2.15 (CPU):

| Program | Quick test (`--smoke`) | Real-data run |
|---|---|---|
| 1 | ✅ Pass | ✅ Pass (outputs saved in the notebook) |
| 2 | ✅ Pass | ✅ Pass: gradient check 7.8e-11, Fashion-MNIST test accuracy **86.1%** (outputs saved in the notebook) |
| 3–10 | ✅ Pass | Run in Colab on a T4 GPU (see below) |

## Running the notebooks in Google Colab

1. Click the **Open in Colab** badge next to a program in the table above. This repository is private, so the first time, Colab asks you to sign in to GitHub: tick **Include private repos** and allow access.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Choose **Runtime → Run all**. The first cell installs the extra libraries.
4. When the run finishes, choose **File → Save a copy in GitHub**, pick `dikshashahai24/dl-lab-programs`, branch `main`, and keep the same file name. The notebook and all its outputs are then saved to this repository.

## Setup (local)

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

You can also run any script directly, for example `python python_scripts/p01_neuron_activations.py`.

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
├── Program_01_ ... Program_10_*.ipynb   # the 10 lab programs as notebooks with outputs
├── python_scripts/
│   └── p01_ ... p10_*.py   # the same programs as plain Python scripts
├── main.py                 # menu / CLI launcher for the scripts
├── README_MARKS_GUIDE.md   # per-program notes: what to show and explain in the report
├── requirements.txt
└── .gitignore
```

For each program, [README_MARKS_GUIDE.md](README_MARKS_GUIDE.md) lists the key results, plots and theory points to cover in a lab report.
