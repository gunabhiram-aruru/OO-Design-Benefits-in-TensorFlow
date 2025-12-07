"""Training loop for the procedural MNIST classifier.

This file stays procedural (no custom classes) to contrast with the OO design.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Tuple

import numpy as np

# Allow running as a script: python src/proc/train_proc.py
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.proc.forward import (
        accuracy,
        apply_gradients,
        compute_gradients,
        compute_loss,
        forward,
        initialize_weights,
    )
else:
    from .forward import accuracy, apply_gradients, compute_gradients, compute_loss, forward, initialize_weights


@dataclass
class Batch:
    inputs: np.ndarray
    labels: np.ndarray


def get_mnist_data(limit: int | None = None, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Synthetic MNIST-style data for a numpy-only pipeline."""
    rng = np.random.default_rng(seed)
    limit = limit or 256
    num_classes = 10
    labels = np.arange(limit, dtype=int) % num_classes
    inputs = rng.normal(loc=0.0, scale=0.5, size=(limit, 28 * 28))
    inputs += (labels[:, None] * 0.1)  # class-dependent shift for learnability
    return inputs.astype(np.float32), labels


def iterate_minibatches(inputs: np.ndarray, labels: np.ndarray, batch_size: int, rng: np.random.Generator) -> Iterable[Batch]:
    """Yield shuffled mini-batches."""
    n = inputs.shape[0]
    indices = rng.permutation(n)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_idx = indices[start:end]
        yield Batch(inputs[batch_idx], labels[batch_idx])


def train_one_batch(params: dict[str, np.ndarray], batch: Batch, lr: float) -> float:
    """Run one SGD step and return the loss."""
    logits, cache = forward(params, batch.inputs)
    loss, _ = compute_loss(logits, batch.labels)
    grads = compute_gradients(params, cache, batch.labels)
    apply_gradients(params, grads, lr=lr)
    return loss


def train(
    params: dict[str, np.ndarray],
    train_inputs: np.ndarray,
    train_labels: np.ndarray,
    batch_size: int = 128,
    epochs: int = 1,
    lr: float = 0.1,
    seed: int = 0,
    callback: Callable[[int, float], None] | None = None,
) -> dict[str, np.ndarray]:
    """Full training loop over epochs and batches."""
    rng = np.random.default_rng(seed)
    steps_per_epoch = math.ceil(train_inputs.shape[0] / batch_size)
    for epoch in range(epochs):
        for step, batch in enumerate(iterate_minibatches(train_inputs, train_labels, batch_size, rng), start=1):
            loss = train_one_batch(params, batch, lr)
            if callback:
                global_step = epoch * steps_per_epoch + step
                callback(global_step, loss)
    return params


def evaluate(params: dict[str, np.ndarray], inputs: np.ndarray, labels: np.ndarray) -> float:
    return accuracy(params, inputs, labels)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train procedural MNIST classifier")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.2)
    parser.add_argument("--limit", type=int, default=1024, help="Limit dataset for quick runs")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs, labels = get_mnist_data(limit=args.limit, seed=args.seed)
    params = initialize_weights(seed=args.seed)
    train(params, inputs, labels, batch_size=args.batch_size, epochs=args.epochs, lr=args.lr, seed=args.seed,
          callback=lambda step, loss: print(f"[proc] step={step} loss={loss:.4f}"))
    acc = evaluate(params, inputs, labels)
    print(f"[proc] final accuracy={acc:.3f}")


if __name__ == "__main__":
    main()
