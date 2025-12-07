from __future__ import annotations

import numpy as np

from src.proc.forward import accuracy, initialize_weights
from src.proc.train_proc import Batch as ProcBatch, train as proc_train
from src.oo.layers import DenseConfig, DenseLayer
from src.oo.model import Batch as OOBatch, ClassifierModel, train as oo_train


def make_easy_data(n_samples: int = 64, input_dim: int = 8, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    half = n_samples // 2
    pos = rng.normal(loc=1.0, scale=0.3, size=(half, input_dim))
    neg = rng.normal(loc=-1.0, scale=0.3, size=(n_samples - half, input_dim))
    inputs = np.vstack([pos, neg]).astype(np.float32)
    labels = np.concatenate([np.ones(half, dtype=int), np.zeros(n_samples - half, dtype=int)])
    return inputs, labels


def test_procedural_smoke_reaches_accuracy():
    inputs, labels = make_easy_data()
    params = initialize_weights(input_dim=inputs.shape[1], hidden_dim=12, num_classes=2, seed=1)
    proc_train(params, inputs, labels, batch_size=16, epochs=15, lr=0.2, seed=0)
    acc = accuracy(params, inputs, labels)
    assert acc >= 0.8


def test_oo_smoke_reaches_accuracy():
    inputs, labels = make_easy_data(seed=1)
    layers = [
        DenseLayer(DenseConfig(input_dim=inputs.shape[1], output_dim=12, activation="tanh", seed=2)),
        DenseLayer(DenseConfig(input_dim=12, output_dim=2, activation="linear", seed=3)),
    ]
    model = ClassifierModel(layers)
    oo_train(model, inputs, labels, batch_size=16, epochs=15, seed=1)
    acc = model.evaluate(inputs, labels)
    assert acc >= 0.8
