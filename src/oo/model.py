"""Object-oriented classifier composed of layers and strategies."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List

import numpy as np

from .layers import Callback, DenseConfig, DenseLayer, Layer, Optimizer, SGD, SGDConfig, SoftmaxLoss


@dataclass
class Batch:
    inputs: np.ndarray
    labels: np.ndarray


def loss_factory(name: str = "softmax") -> SoftmaxLoss:
    """Factory Method: create loss strategy by name."""
    if name.lower() == "softmax":
        return SoftmaxLoss()
    raise ValueError(f"Unknown loss '{name}'")


def optimizer_factory(name: str = "sgd", lr: float = 0.1) -> Optimizer:
    """Factory Method: create optimizer strategy by name/params."""
    if name.lower() == "sgd":
        return SGD(SGDConfig(lr=lr))
    raise ValueError(f"Unknown optimizer '{name}'")


class ClassifierModel:
    """Composite classifier built from a list of layers plus strategy objects.

    Composite: model owns and sequences Layer instances.
    Strategy: interchangeable loss_fn and optimizer objects.
    Template Method: train_step defines the fixed training skeleton.
    Observer: callbacks are notified after each batch.
    """

    def __init__(
        self,
        layers: List[Layer],
        loss_fn: SoftmaxLoss | None = None,
        optimizer: Optimizer | None = None,
        callbacks: Iterable[Callback] | None = None,
    ) -> None:
        self.layers = layers
        self.loss_fn = loss_fn or loss_factory()
        self.optimizer = optimizer or optimizer_factory()
        self.callbacks = list(callbacks) if callbacks else []

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """Composite traversal: apply each Layer in sequence."""
        out = inputs
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def _backward(self, grad_logits: np.ndarray) -> None:
        grad = grad_logits
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def _apply(self) -> None:
        for layer in self.layers:
            self.optimizer.apply(layer)

    def train_step(self, batch: Batch, step: int) -> float:
        """Template Method implementing forward -> loss -> backward -> update."""
        # Template Method pattern: subclasses could override steps while keeping order.
        logits = self.forward(batch.inputs)
        loss, probs = self.loss_fn(logits, batch.labels)
        grad_logits = self.loss_fn.gradient(probs, batch.labels)
        self._backward(grad_logits)
        self._apply()
        for cb in self.callbacks:
            cb.on_batch_end(step, loss)
        return loss

    def trainStep(self, batch: Batch, step: int) -> float:  # pragma: no cover - legacy alias
        return self.train_step(batch, step)

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        logits = self.forward(inputs)
        return logits.argmax(axis=1)

    def evaluate(self, inputs: np.ndarray, labels: np.ndarray) -> float:
        preds = self.predict(inputs)
        return float((preds == labels).mean())


def build_default_model(input_dim: int = 784, hidden_dim: int = 128, num_classes: int = 10, lr: float = 0.1) -> ClassifierModel:
    """Factory: construct a simple two-layer classifier with SGD."""
    layers: List[Layer] = [
        DenseLayer(DenseConfig(input_dim=input_dim, output_dim=hidden_dim, activation="tanh")),
        DenseLayer(DenseConfig(input_dim=hidden_dim, output_dim=num_classes, activation="linear")),
    ]
    return ClassifierModel(layers=layers, optimizer=optimizer_factory(lr=lr))


def iterate_minibatches(
    inputs: np.ndarray, labels: np.ndarray, batch_size: int, rng: np.random.Generator
) -> Iterable[Batch]:
    """Yield shuffled mini-batches."""
    n = inputs.shape[0]
    indices = rng.permutation(n)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        idx = indices[start:end]
        yield Batch(inputs=inputs[idx], labels=labels[idx])


def train(
    model: ClassifierModel,
    train_inputs: np.ndarray,
    train_labels: np.ndarray,
    batch_size: int = 128,
    epochs: int = 1,
    seed: int = 0,
) -> ClassifierModel:
    """Train model over epochs using the Template Method defined in train_step."""
    rng = np.random.default_rng(seed)
    steps_per_epoch = math.ceil(train_inputs.shape[0] / batch_size)
    step = 0
    for _ in range(epochs):
        for batch in iterate_minibatches(train_inputs, train_labels, batch_size, rng):
            step += 1
            model.train_step(batch, step)
    return model


def get_mnist_data(limit: int | None = None, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic MNIST-like dataset for numpy-only demonstration."""
    rng = np.random.default_rng(seed)
    limit = limit or 256
    num_classes = 10
    labels = np.arange(limit, dtype=int) % num_classes
    inputs = rng.normal(loc=0.0, scale=0.5, size=(limit, 28 * 28))
    inputs += (labels[:, None] * 0.1)
    return inputs.astype(np.float32), labels


def main() -> None:
    inputs, labels = get_mnist_data(limit=1024, seed=1)
    model = build_default_model()
    train(model, inputs, labels, batch_size=256, epochs=2, seed=1)
    acc = model.evaluate(inputs, labels)
    print(f"[oo] final accuracy={acc:.3f}")


if __name__ == "__main__":
    main()
