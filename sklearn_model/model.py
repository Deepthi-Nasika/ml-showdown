import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from data.preprocess import load_data


def main():
    X_train, X_test, y_train, y_test = load_data()

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    start = time.perf_counter()
    y_pred = model.predict(X_test)
    inference_ms = (time.perf_counter() - start) * 1000

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("=== scikit-learn Random Forest ===")
    print(f"Accuracy:       {acc:.4f}")
    print(f"F1 score:       {f1:.4f}")
    print(f"Inference time: {inference_ms:.2f} ms  ({inference_ms / len(X_test):.4f} ms/sample)")

    return {"name": "scikit-learn RF", "accuracy": acc, "f1": f1, "inference_ms": inference_ms}


if __name__ == "__main__":
    main()
