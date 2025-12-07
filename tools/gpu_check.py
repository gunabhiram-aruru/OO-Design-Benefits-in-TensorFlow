"""Check if a GPU is visible via TensorFlow or PyTorch."""
from __future__ import annotations


def main() -> None:
    try:
        import tensorflow as tf  # type: ignore

        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            print(f"TensorFlow GPUs: {[g.name for g in gpus]}")
            return
        print("TensorFlow loaded but no GPUs found")
        return
    except Exception:
        pass

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            print(f"PyTorch GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("PyTorch loaded but no GPUs found")
        return
    except Exception:
        pass

    print("No deep learning framework with GPU support detected")


if __name__ == "__main__":
    main()
