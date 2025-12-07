from __future__ import annotations

import numpy as np

from src.oo.layers import DenseConfig, DenseLayer, PrintCallback
from src.oo.model import Batch, ClassifierModel, train


def test_train_step_reduces_loss():
    rng = np.random.default_rng(2)
    inputs = rng.normal(size=(32, 8)).astype(np.float32)
    labels = rng.integers(0, 10, size=(32,))

    layers = [
        DenseLayer(DenseConfig(input_dim=8, output_dim=12, activation="tanh", seed=3)),
        DenseLayer(DenseConfig(input_dim=12, output_dim=10, activation="linear", seed=4)),
    ]
    model = ClassifierModel(layers)

    batch = Batch(inputs, labels)
    initial_loss = model.train_step(batch, step=1)

    # Run a few more steps to encourage loss reduction
    for step in range(2, 11):
        _ = model.train_step(batch, step=step)

    logits = model.forward(inputs)
    final_loss, _ = model.loss_fn(logits, labels)
    assert final_loss <= initial_loss or np.isclose(final_loss, initial_loss)


def test_train_function_runs_callbacks():
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(16, 8)).astype(np.float32)
    labels = rng.integers(0, 10, size=(16,))

    class CounterCallback(PrintCallback):
        def __init__(self) -> None:
            super().__init__(every=1)
            self.count = 0

        def on_batch_end(self, step: int, loss: float) -> None:  # type: ignore[override]
            self.count += 1

    callback = CounterCallback()
    layers = [DenseLayer(DenseConfig(input_dim=8, output_dim=10, seed=1))]
    model = ClassifierModel(layers, callbacks=[callback])

    train(model, inputs, labels, batch_size=4, epochs=2, seed=0)
    assert callback.count == 8  # 2 epochs * 4 batches
