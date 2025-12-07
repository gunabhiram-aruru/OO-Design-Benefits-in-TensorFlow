from __future__ import annotations

import numpy as np

from src.oo.layers import DenseConfig, DenseLayer, SGD, SGDConfig


def test_dense_forward_backward_shapes():
    layer = DenseLayer(DenseConfig(input_dim=4, output_dim=3, seed=0))
    x = np.ones((2, 4))
    out = layer.forward(x)
    assert out.shape == (2, 3)

    grad_out = np.ones_like(out)
    grad_in = layer.backward(grad_out)
    assert grad_in.shape == (2, 4)
    assert layer.gradients()["W"].shape == layer.parameters()["W"].shape


def test_sgd_updates_parameters():
    layer = DenseLayer(DenseConfig(input_dim=2, output_dim=2, seed=1))
    x = np.ones((1, 2))
    grad_out = np.ones((1, 2))
    layer.forward(x)
    layer.backward(grad_out)

    old_W = layer.parameters()["W"].copy()
    SGD(SGDConfig(lr=0.5)).apply(layer)
    assert not np.allclose(old_W, layer.parameters()["W"])  # parameters changed
