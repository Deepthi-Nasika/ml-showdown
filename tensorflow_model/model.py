import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # silence INFO/WARNING
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from data.preprocess import load_data

SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
LR = 1e-3
HIDDEN = 64


def main():
    tf.keras.utils.set_random_seed(SEED)

    X_train, X_test, y_train, y_test = load_data()

    X_train_np = X_train.to_numpy(dtype=np.float32)
    X_test_np = X_test.to_numpy(dtype=np.float32)
    y_train_np = y_train.to_numpy(dtype=np.float32)
    y_test_np = y_test.to_numpy(dtype=np.float32)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train_np.shape[1],)),
        tf.keras.layers.Dense(HIDDEN, activation="relu"),
        tf.keras.layers.Dense(1),  # logits
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
    )

    model.fit(
        X_train_np,
        y_train_np,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=2,
    )

    # Warm-up so timing excludes graph-trace/lazy-init overhead.
    _ = model.predict(X_test_np[:1], verbose=0)
    start = time.perf_counter()
    logits = model.predict(X_test_np, verbose=0)
    inference_ms = (time.perf_counter() - start) * 1000
    y_pred = (tf.sigmoid(logits).numpy().ravel() >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n=== TensorFlow/Keras 2-layer MLP ===")
    print(f"Accuracy:       {acc:.4f}")
    print(f"F1 score:       {f1:.4f}")
    print(f"Inference time: {inference_ms:.2f} ms  ({inference_ms / len(X_test):.4f} ms/sample)")

    return {"name": "TensorFlow MLP", "accuracy": acc, "f1": f1, "inference_ms": inference_ms}


if __name__ == "__main__":
    main()
