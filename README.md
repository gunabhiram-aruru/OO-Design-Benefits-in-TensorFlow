# Demonstrating OO Design Benefits in TensorFlow

This project contrasts a procedural MNIST-style classifier with an object-oriented version to highlight OO design advantages (encapsulation, inheritance, polymorphism, Composite, Strategy, Factory, Template Method, Observer). Both implementations use a small NumPy MLP and a deterministic synthetic dataset (no TensorFlow/PyTorch required).

## Layout
- `src/proc/` — procedural baseline (functions only): forward/backprop and training loop
- `src/oo/` — OO design: `Layer` abstractions, `ClassifierModel`, optimizer/loss strategies, callbacks
- `tests/` — unit tests for layers/model and smoke accuracy checks
- `tools/` — metrics utilities (LOC, diff/complexity) and GPU detection

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Running training
Procedural baseline:
```bash
python src/proc/train_proc.py --epochs 3 --batch-size 256 --lr 0.2 --limit 1024 --seed 0
```

OO design:
```bash
python src/oo/train_oo.py --epochs 3 --batch-size 256 --lr 0.2 --limit 1024 --seed 1
```

Both scripts print per-batch loss (via callbacks) and a final accuracy on the loaded dataset.

## Tests
```bash
python -m pytest -q
```
Smoke tests run short trainings on an easy synthetic dataset and assert reasonable accuracy.

## Tools and metrics
- LOC: `python tools/count_loc.py --per-file src/oo/train_oo.py src/proc/train_proc.py`
- Diff/complexity: `python tools/diff_analysis.py src/oo src/proc --with-complexity`
- GPU check: `python tools/gpu_check.py`

Example paper-style metrics:
- Files touched to add a layer: check `src/oo/layers.py` (OO) vs `src/proc/forward.py` (proc)
- LOC in entry points: see count_loc on `src/oo/train_oo.py` and `src/proc/train_proc.py`
- Cyclomatic complexity (approx.): `tools/diff_analysis.py --with-complexity` on individual files
- Lines changed to swap optimizer: run `tools/diff_analysis.py` on two versions of `src/oo/layers.py` or `src/oo/model.py`

## Reproducibility
Seeds are accepted on both training CLIs. Synthetic data generation and shuffling use `numpy.random.default_rng` seeded from CLI values.
