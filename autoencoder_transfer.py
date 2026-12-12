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


class Autoencoder(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_size),
        )

    def forward(self, inputs):
        return self.decoder(self.encoder(inputs))


class ChurnClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.output = nn.Linear(32, 1)

    def forward(self, inputs):
        return self.output(self.encoder(inputs))


def train_classifier_epoch(
    classifier,
    data_loader,
    X_train,
    y_train_array,
    y_train_tensor,
    X_val,
    y_val_array,
    y_val_tensor,
    loss_function,
    optimizer,
):
    classifier.train()
    for batch_X, batch_y in data_loader:
        optimizer.zero_grad()
        logits = classifier(batch_X)
        loss = loss_function(logits, batch_y)
        loss.backward()
        optimizer.step()

    classifier.eval()
    with torch.no_grad():
        train_logits = classifier(X_train)
        val_logits = classifier(X_val)
        train_loss = loss_function(train_logits, y_train_tensor).item()
        val_loss = loss_function(val_logits, y_val_tensor).item()

    train_predictions = (
        torch.sigmoid(train_logits).numpy().ravel() >= 0.5
    ).astype(np.int64)
    val_predictions = (
        torch.sigmoid(val_logits).numpy().ravel() >= 0.5
    ).astype(np.int64)

    return (
        train_loss,
        val_loss,
        f1_score(y_train_array, train_predictions, average="macro"),
        f1_score(y_val_array, val_predictions, average="macro"),
    )


X_train = torch.from_numpy(to_dense_array(X_train_hazir))
X_val = torch.from_numpy(to_dense_array(X_val_hazir))
y_train_array = np.asarray(y_train, dtype=np.int64)
y_val_array = np.asarray(y_val, dtype=np.int64)
y_train_tensor = torch.from_numpy(y_train_array.astype(np.float32).reshape(-1, 1))
y_val_tensor = torch.from_numpy(y_val_array.astype(np.float32).reshape(-1, 1))

pretraining_epochs = 15
head_epochs = 5
finetune_max_epochs = 10
early_stopping_patience = 5
classifier_learning_rate = 0.001
seed_results = []
pretraining_histories = []
classifier_histories = []
first_seed_predictions = None

for seed in (42, 43, 44):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    autoencoder = Autoencoder(X_train.shape[1])
    reconstruction_loss = nn.MSELoss()
    pretraining_optimizer = torch.optim.Adam(autoencoder.parameters(), lr=0.001)
    unlabeled_loader = DataLoader(
        TensorDataset(X_train),
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    pretraining_history = []

    for _ in range(pretraining_epochs):
        autoencoder.train()
        epoch_loss = 0.0
        for (batch_X,) in unlabeled_loader:
            pretraining_optimizer.zero_grad()
            reconstructed = autoencoder(batch_X)
            loss = reconstruction_loss(reconstructed, batch_X)
            loss.backward()
            pretraining_optimizer.step()
            epoch_loss += loss.item() * len(batch_X)
        pretraining_history.append(epoch_loss / len(X_train))

    classifier = ChurnClassifier(copy.deepcopy(autoencoder.encoder))
    classification_loss = nn.BCEWithLogitsLoss()
    for parameter in classifier.encoder.parameters():
        parameter.requires_grad = False

    head_optimizer = torch.optim.Adam(
        classifier.output.parameters(), lr=classifier_learning_rate
    )
    labeled_loader = DataLoader(
        TensorDataset(X_train, y_train_tensor),
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 1),
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_macro_f1": [],
        "val_macro_f1": [],
    }
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(classifier.state_dict())
    best_epoch = 0

    for epoch in range(head_epochs):
        train_loss, val_loss, train_f1, val_f1 = train_classifier_epoch(
            classifier,
            labeled_loader,
            X_train,
            y_train_array,
            y_train_tensor,
            X_val,
            y_val_array,
            y_val_tensor,
            classification_loss,
            head_optimizer,
        )
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_macro_f1"].append(train_f1)
        history["val_macro_f1"].append(val_f1)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(classifier.state_dict())
            best_epoch = epoch + 1

    classifier.load_state_dict(best_weights)
    for parameter in classifier.encoder.parameters():
        parameter.requires_grad = True

    finetune_optimizer = torch.optim.Adam(
        classifier.parameters(), lr=classifier_learning_rate
    )
    epochs_without_improvement = 0
    finetune_epochs_done = 0

    for epoch in range(finetune_max_epochs):
        train_loss, val_loss, train_f1, val_f1 = train_classifier_epoch(
            classifier,
            labeled_loader,
            X_train,
            y_train_array,
            y_train_tensor,
            X_val,
            y_val_array,
            y_val_tensor,
            classification_loss,
            finetune_optimizer,
        )
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_macro_f1"].append(train_f1)
        history["val_macro_f1"].append(val_f1)
        finetune_epochs_done = epoch + 1

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(classifier.state_dict())
            best_epoch = head_epochs + epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stopping_patience:
                break

    print(
        f"Seed {seed}: head trained for {head_epochs} epochs, "
        f"encoder fine-tuned for {finetune_epochs_done}; best epoch: {best_epoch}"
    )
    classifier.load_state_dict(best_weights)
    classifier.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(classifier(X_val)).numpy().ravel()
    predictions = (probabilities >= 0.5).astype(np.int64)

    seed_results.append(
        {
            "accuracy": accuracy_score(y_val_array, predictions),
            "macro_f1": f1_score(y_val_array, predictions, average="macro"),
            "precision": precision_score(y_val_array, predictions, zero_division=0),
            "churn_recall": recall_score(y_val_array, predictions, pos_label=1),
        }
    )
    pretraining_histories.append(pretraining_history)
    classifier_histories.append(history)
    if seed == 42:
        first_seed_predictions = predictions

for metric in ("accuracy", "macro_f1", "precision", "churn_recall"):
    values = [result[metric] for result in seed_results]
    print(f"{metric}: {np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}")

print(
    "Trainable classifier parameters:",
    sum(parameter.numel() for parameter in classifier.parameters() if parameter.requires_grad),
)
print(
    f"Training settings: {pretraining_epochs} autoencoder epochs, "
    f"{head_epochs} frozen-head epochs, up to {finetune_max_epochs} fine-tuning "
    f"epochs; classifier learning rate {classifier_learning_rate:g}"
)
print("Autoencoder pretraining uses only X_train and no labels.")
print("Confusion matrix for seed 42 (rows: actual, columns: predicted):")
print(confusion_matrix(y_val_array, first_seed_predictions, labels=[0, 1]))

figure, (pretraining_axis, loss_axis, f1_axis) = plt.subplots(1, 3, figsize=(18, 4))
for seed, pretraining_history, history in zip(
    (42, 43, 44), pretraining_histories, classifier_histories
):
    pretraining_axis.plot(
        range(1, len(pretraining_history) + 1),
        pretraining_history,
        label=f"Train {seed}",
    )
    epochs = range(1, len(history["train_loss"]) + 1)
    loss_axis.plot(epochs, history["train_loss"], label=f"Train {seed}")
    loss_axis.plot(epochs, history["val_loss"], linestyle="--", label=f"Validation {seed}")
    f1_axis.plot(epochs, history["train_macro_f1"], label=f"Train {seed}")
    f1_axis.plot(epochs, history["val_macro_f1"], linestyle="--", label=f"Validation {seed}")

pretraining_axis.set(xlabel="Epoch", ylabel="MSE loss", title="Autoencoder pretraining")
loss_axis.set(xlabel="Epoch", ylabel="BCE loss", title="Classifier loss")
f1_axis.set(xlabel="Epoch", ylabel="Macro-F1", title="Classifier Macro-F1")
loss_axis.axvline(head_epochs + 0.5, color="black", linestyle=":", label="Encoder unfrozen")
f1_axis.axvline(head_epochs + 0.5, color="black", linestyle=":", label="Encoder unfrozen")
for axis in (pretraining_axis, loss_axis, f1_axis):
    axis.legend()
figure.tight_layout()
figure.savefig(
    Path(__file__).with_name("autoencoder_transfer_learning_curves_patience5.png"),
    dpi=150,
)
print("Learning curves saved to autoencoder_transfer_learning_curves_patience5.png")
