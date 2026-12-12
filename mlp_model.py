import copy
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from veri import X_train_hazir, X_val_hazir, y_train, y_val


def to_dense_array(values):
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values, dtype=np.float32)


X_train = torch.from_numpy(to_dense_array(X_train_hazir))
X_val = torch.from_numpy(to_dense_array(X_val_hazir))
y_train_tensor = torch.tensor(
    np.asarray(y_train, dtype=np.float32).reshape(-1, 1)
)
y_val_array = np.asarray(y_val, dtype=np.int64)
y_val_tensor = torch.from_numpy(y_val_array.astype(np.float32).reshape(-1, 1))

seed_results = []
histories = []
first_seed_predictions = None

for seed in (42, 43, 44):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = nn.Sequential(
        nn.Linear(X_train.shape[1], 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(X_train, y_train_tensor),
        batch_size=256,
        shuffle=True,
        generator=generator,
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_macro_f1": [],
        "val_macro_f1": [],
    }
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(30):
        model.train()
        train_loss_sum = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = loss_function(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(batch_X)

        model.eval()
        with torch.no_grad():
            train_logits = model(X_train)
            val_logits = model(X_val)
            val_loss = loss_function(val_logits, y_val_tensor).item()

        train_predictions = (
            torch.sigmoid(train_logits).numpy().ravel() >= 0.5
        ).astype(np.int64)
        val_predictions = (
            torch.sigmoid(val_logits).numpy().ravel() >= 0.5
        ).astype(np.int64)
        train_loss = train_loss_sum / len(X_train)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_macro_f1"].append(
            f1_score(y_train_tensor.numpy().ravel(), train_predictions, average="macro")
        )
        history["val_macro_f1"].append(
            f1_score(y_val_array, val_predictions, average="macro")
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= 5:
                break

    print(f"Seed {seed}: training stopped after {len(history['train_loss'])} epochs")
    model.load_state_dict(best_weights)
    model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(model(X_val)).numpy().ravel()
    predictions = (probabilities >= 0.5).astype(np.int64)

    seed_results.append(
        {
            "accuracy": accuracy_score(y_val_array, predictions),
            "macro_f1": f1_score(y_val_array, predictions, average="macro"),
            "precision": precision_score(y_val_array, predictions, zero_division=0),
            "churn_recall": recall_score(y_val_array, predictions, pos_label=1),
        }
    )
    histories.append(history)
    if seed == 42:
        first_seed_predictions = predictions

for metric in ("accuracy", "macro_f1", "precision", "churn_recall"):
    values = [result[metric] for result in seed_results]
    print(f"{metric}: {np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}")

print(
    "Trainable parameters:",
    sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
)
print("Confusion matrix for seed 42 (rows: actual, columns: predicted):")
print(confusion_matrix(y_val_array, first_seed_predictions, labels=[0, 1]))

figure, (loss_axis, f1_axis) = plt.subplots(1, 2, figsize=(12, 4))
for seed, history in zip((42, 43, 44), histories):
    epochs = range(1, len(history["train_loss"]) + 1)
    loss_axis.plot(epochs, history["train_loss"], label=f"Train {seed}")
    loss_axis.plot(epochs, history["val_loss"], linestyle="--", label=f"Validation {seed}")
    f1_axis.plot(epochs, history["train_macro_f1"], label=f"Train {seed}")
    f1_axis.plot(epochs, history["val_macro_f1"], linestyle="--", label=f"Validation {seed}")

loss_axis.set(xlabel="Epoch", ylabel="BCE loss", title="Loss")
f1_axis.set(xlabel="Epoch", ylabel="Macro-F1", title="Macro-F1")
loss_axis.legend()
f1_axis.legend()
figure.tight_layout()
figure.savefig(Path(__file__).with_name("mlp_learning_curves_patience5.png"), dpi=150)
print("Learning curves saved to mlp_learning_curves_patience5.png")