from __future__ import annotations

import numpy as np

from src.proc.forward import forward as proc_forward, initialize_weights
from src.oo.layers import DenseConfig, DenseLayer
from src.oo.model import ClassifierModel


def test_proc_and_oo_forward_consistency():
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(5, 4)).astype(np.float32)

    params = initialize_weights(input_dim=4, hidden_dim=3, num_classes=2, seed=1)

    layers = [
        DenseLayer(DenseConfig(input_dim=4, output_dim=3, activation="tanh", seed=1)),
        DenseLayer(DenseConfig(input_dim=3, output_dim=2, activation="linear", seed=2)),
    ]
    model = ClassifierModel(layers)

    # Synchronize weights so both pipelines compute the same function
    layers[0].W[:] = params["W1"]
    layers[0].b[:] = params["b1"]
    layers[1].W[:] = params["W2"]
    layers[1].b[:] = params["b2"]

    proc_logits, _ = proc_forward(params, inputs)
    oo_logits = model.forward(inputs)

    assert np.allclose(proc_logits, oo_logits, atol=1e-7)
