from sklearn_model.model import main as run_sklearn
from pytorch_model.model import main as run_pytorch
from tensorflow_model.model import main as run_tensorflow


def main():
    results = [run_sklearn(), run_pytorch(), run_tensorflow()]

    name_w = max(len("Model"), max(len(r["name"]) for r in results))
    header = f"| {'Model':<{name_w}} | {'Accuracy':>8} | {'F1':>6} | {'Inference (ms)':>14} |"
    sep = f"|{'-' * (name_w + 2)}|{'-' * 10}|{'-' * 8}|{'-' * 16}|"

    print("\n\n=== Side-by-side comparison ===")
    print(header)
    print(sep)
    for r in results:
        print(
            f"| {r['name']:<{name_w}} | {r['accuracy']:>8.4f} | "
            f"{r['f1']:>6.4f} | {r['inference_ms']:>14.2f} |"
        )


if __name__ == "__main__":
    main()
