import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from app.models.risknet import RiskNet

DATA_DIR      = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR     = Path(__file__).resolve().parent.parent / "saved_models"
EPOCHS        = 100
BATCH_SIZE    = 32
LEARNING_RATE = 0.001
TEST_SPLIT    = 0.2
RANDOM_SEED   = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def load_data():
    X = np.load(DATA_DIR / "X.npy")
    y = np.load(DATA_DIR / "y.npy")
    print(f"Loaded → X: {X.shape}, y: {y.shape}")
    return X, y


def normalize(X):
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X_norm = (X - X_min) / (X_max - X_min + 1e-8)
    np.save(DATA_DIR / "X_min.npy", X_min)
    np.save(DATA_DIR / "X_max.npy", X_max)
    print("Scaler saved → X_min.npy, X_max.npy")
    return X_norm


def split_data(X, y):
    split = int(len(X) * (1 - TEST_SPLIT))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test


def create_loaders(X_train, X_test, y_train, y_test):
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t  = torch.tensor(X_test,  dtype=torch.float32)
    y_test_t  = torch.tensor(y_test,  dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(X_test_t, y_test_t),
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    return train_loader, test_loader


def train(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        logits = model.network[:-1](X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader):
    model.eval()
    correct = 0
    total   = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            preds        = model(X_batch)
            pred_level   = torch.where(preds < 0.3, 0,
                           torch.where(preds < 0.7, 1, 2))
            actual_level = torch.where(y_batch < 0.3, 0,
                           torch.where(y_batch < 0.7, 1, 2))
            correct += (pred_level == actual_level).sum().item()
            total   += len(y_batch)
    return correct / total


def main():
    print("\n" + "="*45)
    print("      DeployLens — RiskNet Training")
    print("="*45 + "\n")

    X, y = load_data()
    X    = normalize(X)

    X_train, X_test, y_train, y_test = split_data(X, y)
    train_loader, test_loader        = create_loaders(
                                         X_train, X_test,
                                         y_train, y_test
                                       )

    model     = RiskNet(input_size=5)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=10, factor=0.5
    )

    print("Training started...\n")
    best_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        loss = train(model, train_loader, optimizer, criterion)
        scheduler.step(loss)

        if epoch % 10 == 0:
            acc = evaluate(model, test_loader)
            print(f"Epoch {epoch:>3}/{EPOCHS} "
                  f"| Loss: {loss:.4f} "
                  f"| Accuracy: {acc*100:.1f}%")

        if loss < best_loss:
            best_loss = loss
            MODEL_DIR.mkdir(exist_ok=True)
            torch.save(model.state_dict(), MODEL_DIR / "risknet.pt")

    final_acc = evaluate(model, test_loader)
    print(f"\n{'='*45}")
    print(f"Training Complete")
    print(f"Best Loss     : {best_loss:.4f}")
    print(f"Final Accuracy: {final_acc*100:.1f}%")
    print(f"Model saved   → saved_models/risknet.pt")
    print(f"{'='*45}\n")


if __name__ == "__main__":
    main()