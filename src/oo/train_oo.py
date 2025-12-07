"""Entry point for training the OO classifier with callbacks."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a script: python src/oo/train_oo.py
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.oo.model import build_default_model, get_mnist_data, train
    from src.oo.layers import PrintCallback
else:
    from .model import build_default_model, get_mnist_data, train
    from .layers import PrintCallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train OO MNIST classifier")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=1024, help="Limit dataset for quick runs")
    parser.add_argument("--lr", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs, labels = get_mnist_data(limit=args.limit, seed=args.seed)
    model = build_default_model(lr=args.lr)
    model.callbacks.append(PrintCallback(every=5))
    train(model, inputs, labels, batch_size=args.batch_size, epochs=args.epochs, seed=args.seed)
    acc = model.evaluate(inputs, labels)
    print(f"[oo] final accuracy={acc:.3f}")


if __name__ == "__main__":
    main()
