import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score

from data.preprocess import load_data

SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
LR = 1e-3
HIDDEN = 64


class ChurnNet(nn.Module):
    def __init__(self, in_features, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


def to_tensor(df_or_series, dtype=torch.float32):
    return torch.tensor(df_or_series.to_numpy(), dtype=dtype)


def main():
    torch.manual_seed(SEED)

    X_train, X_test, y_train, y_test = load_data()

    X_train_t = to_tensor(X_train)
    X_test_t = to_tensor(X_test)
    y_train_t = to_tensor(y_train).unsqueeze(1)
    y_test_t = to_tensor(y_test).unsqueeze(1)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = ChurnNet(in_features=X_train.shape[1])
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        avg_loss = total_loss / len(train_loader.dataset)
        print(f"Epoch {epoch:2d}/{EPOCHS}  loss={avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        # Warm-up forward pass so timing isn't dominated by lazy init.
        _ = model(X_test_t[:1])
        start = time.perf_counter()
        logits = model(X_test_t)
        inference_ms = (time.perf_counter() - start) * 1000
        y_pred = (torch.sigmoid(logits) >= 0.5).int().numpy().ravel()

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n=== PyTorch 2-layer MLP ===")
    print(f"Accuracy:       {acc:.4f}")
    print(f"F1 score:       {f1:.4f}")
    print(f"Inference time: {inference_ms:.2f} ms  ({inference_ms / len(X_test):.4f} ms/sample)")

    return {"name": "PyTorch MLP", "accuracy": acc, "f1": f1, "inference_ms": inference_ms}


if __name__ == "__main__":
    main()
