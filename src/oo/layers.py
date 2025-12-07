"""Layer abstractions and dense layer implementation."""
from __future__ import annotations

import abc
from dataclasses import dataclass
import numpy as np


class Layer(abc.ABC):
    """Abstract layer interface to support polymorphic composition."""

    @abc.abstractmethod
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        ...

    @abc.abstractmethod
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        ...

    @abc.abstractmethod
    def parameters(self) -> dict[str, np.ndarray]:
        ...

    @abc.abstractmethod
    def gradients(self) -> dict[str, np.ndarray]:
        ...


@dataclass
class DenseConfig:
    input_dim: int
    output_dim: int
    activation: str = "tanh"
    seed: int | None = 1
    weight_scale: float = 0.05


class DenseLayer(Layer):
    """Fully-connected layer with configurable activation."""

    def __init__(self, config: DenseConfig):
        rng = np.random.default_rng(config.seed)
        self.W = rng.normal(0.0, config.weight_scale, size=(config.input_dim, config.output_dim))
        self.b = np.zeros(config.output_dim)
        self.activation = config.activation
        self._cache_inputs: np.ndarray | None = None
        self._cache_pre: np.ndarray | None = None
        self._grads: dict[str, np.ndarray] = {"W": np.zeros_like(self.W), "b": np.zeros_like(self.b)}

    def _activate(self, x: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return np.maximum(0, x)
        if self.activation == "linear":
            return x
        return np.tanh(x)

    def _activation_grad(self, x: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return (x > 0).astype(x.dtype)
        if self.activation == "linear":
            return np.ones_like(x)
        return 1.0 - np.tanh(x) ** 2

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self._cache_inputs = inputs
        pre = inputs @ self.W + self.b
        self._cache_pre = pre
        return self._activate(pre)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        assert self._cache_inputs is not None and self._cache_pre is not None, "Call forward first"
        activation_grad = self._activation_grad(self._cache_pre) * grad_output
        self._grads["W"] = self._cache_inputs.T @ activation_grad
        self._grads["b"] = activation_grad.sum(axis=0)
        grad_input = activation_grad @ self.W.T
        return grad_input

    def parameters(self) -> dict[str, np.ndarray]:
        return {"W": self.W, "b": self.b}

    def gradients(self) -> dict[str, np.ndarray]:
        return self._grads


class SoftmaxLoss:
    """Softmax cross-entropy as a callable strategy."""

    def __call__(self, logits: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray]:
        probs = self._softmax(logits)
        n = labels.shape[0]
        loss = -np.log(probs[np.arange(n), labels] + 1e-9).mean()
        return float(loss), probs

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def gradient(self, probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
        n = labels.shape[0]
        probs = probs.copy()
        probs[np.arange(n), labels] -= 1.0
        return probs / n


class Optimizer(abc.ABC):
    """Optimizer strategy base class."""

    @abc.abstractmethod
    def apply(self, layer: Layer) -> None:
        ...


@dataclass
class SGDConfig:
    lr: float = 0.1


class SGD(Optimizer):
    """Stochastic gradient descent optimizer."""

    def __init__(self, config: SGDConfig):
        self.lr = config.lr

    def apply(self, layer: Layer) -> None:
        for name, param in layer.parameters().items():
            grad = layer.gradients()[name]
            param -= self.lr * grad


class Callback(abc.ABC):
    """Observer base class for training events."""

    def on_batch_end(self, step: int, loss: float) -> None:  # pragma: no cover - interface default
        ...


class PrintCallback(Callback):
    """Simple console logger that prints every N batches."""

    def __init__(self, every: int = 10):
        self.every = every

    def on_batch_end(self, step: int, loss: float) -> None:
        if step % self.every == 0:
            print(f"[oo] step={step} loss={loss:.4f}")
