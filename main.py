"""
Deep Learning Lab - main launcher for Programs 1-10.

Usage:
    python main.py              # interactive menu
    python main.py 4            # run Program 4
    python main.py 1 2 7        # run several programs in order
    python main.py all          # run all 10 programs
    python main.py 3 --smoke    # fast dry run on synthetic data (checks the code only)
    python main.py --list       # list programs
"""
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

PROGRAMS = {
    1: ("p01_neuron_activations.py", "Basic neuron & activation functions (NumPy)"),
    2: ("p02_mlp_backprop.py", "Perceptron -> MLP with backpropagation, XOR, Fashion-MNIST (NumPy)"),
    3: ("p03_optimizers_regularization.py", "GD variants, optimizers, LR schedules, regularization, residual MLP"),
    4: ("p04_conv_cnn_cifar10.py", "Hugging Face Hub, NumPy conv/pool, basic CNN on CIFAR-10"),
    5: ("p05_resnet_transfer_gradcam.py", "Residual CNN, BatchNorm, augmentation, transfer learning, Grad-CAM"),
    6: ("p06_text_cnn_agnews.py", "Multi-kernel 1D Text CNN on AG News + char-word fusion extension"),
    7: ("p07_rnn_bptt_numpy.py", "NumPy RNN + BPTT, spoken-digit classification (FSDD MFCCs)"),
    8: ("p08_rnn_lstm_gru.py", "SimpleRNN vs LSTM vs GRU, vanishing/exploding gradients, sentiment"),
    9: ("p09_attention_pooling.py", "Attention pooling for GRU on Fashion-MNIST patch sequences"),
    10: ("p10_transformer.py", "Transformer from scratch on AG News + ConvTransformer extension"),
}


def list_programs():
    print("\nDeep Learning Lab - Programs")
    print("-" * 78)
    for n, (fname, desc) in PROGRAMS.items():
        print(f"  {n:>2}. {desc}\n      [{fname}]")
    print("-" * 78)


def run_program(n, smoke=False):
    fname, desc = PROGRAMS[n]
    print("\n" + "=" * 78)
    print(f"PROGRAM {n}: {desc}" + ("   (SMOKE mode)" if smoke else ""))
    print("=" * 78, flush=True)
    env = os.environ.copy()
    if smoke:
        env["SMOKE"] = "1"
    env.setdefault("MPLBACKEND", "Agg")  # save plots to PNG without opening windows
    start = time.time()
    result = subprocess.run([sys.executable, str(HERE / "python_scripts" / fname)], cwd=HERE, env=env)
    status = "OK" if result.returncode == 0 else f"FAILED (exit code {result.returncode})"
    print(f"\n>>> Program {n} finished: {status} in {time.time() - start:.1f}s")
    return result.returncode == 0


def parse_selection(tokens):
    if any(t.lower() == "all" for t in tokens):
        return list(PROGRAMS)
    chosen = []
    for t in tokens:
        for part in t.replace(",", " ").split():
            if not part.isdigit() or int(part) not in PROGRAMS:
                raise ValueError(f"'{part}' is not a program number (1-10) or 'all'")
            chosen.append(int(part))
    return chosen


def main():
    args = sys.argv[1:]
    smoke = "--smoke" in args
    args = [a for a in args if a != "--smoke"]

    if "--list" in args or "-l" in args:
        list_programs()
        return
    if "--help" in args or "-h" in args:
        print(__doc__)
        return

    if not args:  # interactive menu
        list_programs()
        try:
            raw = input("Enter program number(s) (e.g. 1 or 1,3,5 or all), or q to quit: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not raw or raw.lower() in {"q", "quit", "exit"}:
            return
        args = [raw]
        if not smoke:
            smoke = input("Fast SMOKE test on synthetic data? [y/N]: ").strip().lower() == "y"

    try:
        selection = parse_selection(args)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(2)

    results = {n: run_program(n, smoke) for n in selection}
    if len(results) > 1:
        print("\nSummary:")
        for n, ok in results.items():
            print(f"  Program {n:>2}: {'OK' if ok else 'FAILED'}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
