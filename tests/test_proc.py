from __future__ import annotations

import numpy as np

from src.proc.forward import compute_loss, forward, initialize_weights
from src.proc.train_proc import Batch, train


def test_forward_shapes_match():
    inputs = np.ones((4, 6), dtype=np.float32)
    params = initialize_weights(input_dim=6, hidden_dim=5, num_classes=3, seed=0)
    logits, cache = forward(params, inputs)
    assert logits.shape == (4, 3)
    assert cache["a1"].shape == (4, 5)


def test_loss_decreases_one_batch():
    rng = np.random.default_rng(1)
    inputs = rng.normal(size=(16, 6)).astype(np.float32)
    labels = rng.integers(0, 3, size=(16,))
    params = initialize_weights(input_dim=6, hidden_dim=5, num_classes=3, seed=2)

    batch = Batch(inputs=inputs, labels=labels)
    # Train two steps and compare losses
    logits, cache = forward(params, batch.inputs)
    initial_loss, _ = compute_loss(logits, batch.labels)
    trained = train(params, inputs, labels, batch_size=16, epochs=2, lr=0.2, seed=3)
    logits2, _ = forward(trained, batch.inputs)
    final_loss, _ = compute_loss(logits2, batch.labels)
    assert final_loss <= initial_loss or np.isclose(final_loss, initial_loss)
