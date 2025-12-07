"""Procedural MNIST model pieces built with NumPy arrays.

No custom classes are used here to emphasize a purely functional baseline.
"""
from __future__ import annotations

import numpy as np

DEFAULT_SEED = 42


def initialize_weights(
    input_dim: int = 784,
    hidden_dim: int = 128,
    num_classes: int = 10,
    seed: int | None = DEFAULT_SEED,
) -> dict[str, np.ndarray]:
    """Initialize weights for a single hidden-layer MLP."""
    rng = np.random.default_rng(seed)
    params = {
        "W1": rng.normal(0, 0.05, size=(input_dim, hidden_dim)),
        "b1": np.zeros(hidden_dim),
        "W2": rng.normal(0, 0.05, size=(hidden_dim, num_classes)),
        "b2": np.zeros(num_classes),
    }
    return params


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def forward(params: dict[str, np.ndarray], inputs: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Forward pass returning logits and an activation cache for backprop."""
    z1 = inputs @ params["W1"] + params["b1"]
    a1 = np.tanh(z1)
    logits = a1 @ params["W2"] + params["b2"]
    cache = {"inputs": inputs, "z1": z1, "a1": a1, "logits": logits}
    return logits, cache


def compute_loss(logits: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray]:
    probs = _softmax(logits)
    n = labels.shape[0]
    log_likelihood = -np.log(probs[np.arange(n), labels] + 1e-9)
    loss = float(log_likelihood.mean())
    return loss, probs


def compute_gradients(
    params: dict[str, np.ndarray],
    cache: dict[str, np.ndarray],
    labels: np.ndarray,
) -> dict[str, np.ndarray]:
    logits = cache["logits"]
    probs = _softmax(logits)
    n = labels.shape[0]

    probs[np.arange(n), labels] -= 1.0
    dlogits = probs / n

    dW2 = cache["a1"].T @ dlogits
    db2 = dlogits.sum(axis=0)

    da1 = dlogits @ params["W2"].T
    dz1 = da1 * (1.0 - cache["a1"] ** 2)
    dW1 = cache["inputs"].T @ dz1
    db1 = dz1.sum(axis=0)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def apply_gradients(params: dict[str, np.ndarray], grads: dict[str, np.ndarray], lr: float = 0.1) -> None:
    for key, grad in grads.items():
        params[key] -= lr * grad


def predict(params: dict[str, np.ndarray], inputs: np.ndarray) -> np.ndarray:
    logits, _ = forward(params, inputs)
    return logits.argmax(axis=1)


def accuracy(params: dict[str, np.ndarray], inputs: np.ndarray, labels: np.ndarray) -> float:
    """Compute classification accuracy for given params."""
    preds = predict(params, inputs)
    return float((preds == labels).mean())
