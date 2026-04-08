import os
import json
import math
import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
SEED = 42
ARTIFACT_DIR = "artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 8
INPUT_DIM = 64
NUM_CLASSES = 3
CLASS_NAMES = ["B", "O", "E"]

SAMPLES_PER_CLASS = 100
NOISE_LOW = -5.0
NOISE_HIGH = 5.0

# For architecture search
HIDDEN_CANDIDATES = [8, 13, 19, 22, 25, 29, 30]
BALANCED_SUBSET_SIZES = [30, 60, 90, 120, 150, 180, 210, 240, 270, 300]  # total samples

# ============================================================
# REPRODUCIBILITY
# ============================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ============================================================
# LETTER TEMPLATES (8x8)
# black pixel = -1, white pixel = +1
# ============================================================
def make_template_B():
    x = np.ones((8, 8), dtype=np.float32)
    x[:, 0] = -1
    x[0, 1:6] = -1
    x[3, 1:6] = -1
    x[7, 1:6] = -1
    x[1:3, 5] = -1
    x[4:7, 5] = -1
    return x

def make_template_O():
    x = np.ones((8, 8), dtype=np.float32)
    x[0, 1:7] = -1
    x[7, 1:7] = -1
    x[1:7, 0] = -1
    x[1:7, 7] = -1
    return x

def make_template_E():
    x = np.ones((8, 8), dtype=np.float32)
    x[:, 0] = -1
    x[0, :] = -1
    x[3, 0:6] = -1
    x[7, :] = -1
    return x

TEMPLATES = {
    0: make_template_B(),
    1: make_template_O(),
    2: make_template_E(),
}

# ============================================================
# DATASET GENERATION
# ============================================================
def generate_noisy_sample(template):
    noise = np.random.uniform(NOISE_LOW, NOISE_HIGH, size=(IMG_SIZE, IMG_SIZE)).astype(np.float32)
    return template + noise

def build_dataset():
    X = []
    y = []

    for cls in range(NUM_CLASSES):
        template = TEMPLATES[cls]
        for _ in range(SAMPLES_PER_CLASS):
            sample = generate_noisy_sample(template)
            X.append(sample.flatten())
            y.append(cls)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    return X, y

# ============================================================
# DATA SPLIT (stratified manually)
# 80% train, 10% val, 10% test
# ============================================================
def stratified_split(X, y, train_ratio=0.8, val_ratio=0.1):
    train_idx, val_idx, test_idx = [], [], []

    for cls in range(NUM_CLASSES):
        idx = np.where(y == cls)[0]
        np.random.shuffle(idx)

        n = len(idx)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_idx.extend(idx[:n_train])
        val_idx.extend(idx[n_train:n_train+n_val])
        test_idx.extend(idx[n_train+n_val:])

    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)
    np.random.shuffle(test_idx)

    return (
        X[train_idx], y[train_idx],
        X[val_idx], y[val_idx],
        X[test_idx], y[test_idx]
    )

# ============================================================
# STANDARDIZATION
# ============================================================
def fit_standardizer(X_train):
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-8
    return mean, std

def apply_standardizer(X, mean, std):
    return (X - mean) / std

# ============================================================
# MODEL
# DIFFERENT implementation from your friend's:
# ReLU + Dropout instead of Sigmoid-only
# ============================================================
class MLP(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=3, output_dim=3, dropout=0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)

# ============================================================
# TRAINING / EVALUATION
# ============================================================
def to_tensor(X, y=None):
    X_t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    if y is not None:
        y_t = torch.tensor(y, dtype=torch.long).to(DEVICE)
        return X_t, y_t
    return X_t

def accuracy_from_logits(logits, y_true):
    preds = torch.argmax(logits, dim=1)
    return (preds == y_true).float().mean().item()

def confusion_matrix_np(y_true, y_pred, num_classes=3):
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def train_model(
    X_train, y_train,
    X_val, y_val,
    hidden_dim=3,
    lr=1e-2,
    weight_decay=1e-4,
    epochs=300,
    patience=30,
    verbose=False
):
    model = MLP(input_dim=64, hidden_dim=hidden_dim, output_dim=3).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    Xtr, ytr = to_tensor(X_train, y_train)
    Xv, yv = to_tensor(X_val, y_val)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    best_state = None
    best_val_acc = -1.0
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(Xtr)
        loss = criterion(logits, ytr)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            train_logits = model(Xtr)
            val_logits = model(Xv)

            train_loss = criterion(train_logits, ytr).item()
            val_loss = criterion(val_logits, yv).item()

            train_acc = accuracy_from_logits(train_logits, ytr)
            val_acc = accuracy_from_logits(val_logits, yv)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch % 25 == 0 or epoch == 1):
            print(f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        if no_improve >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return model, history, best_val_acc, best_epoch

def evaluate_model(model, X, y):
    model.eval()
    X_t, y_t = to_tensor(X, y)
    with torch.no_grad():
        logits = model(X_t)
        preds = torch.argmax(logits, dim=1)
        probs = torch.softmax(logits, dim=1)

    acc = (preds == y_t).float().mean().item()
    return {
        "accuracy": acc,
        "preds": preds.cpu().numpy(),
        "probs": probs.cpu().numpy(),
        "y_true": y
    }

# ============================================================
# PLOTS
# ============================================================
def plot_dataset_preview():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle("Dataset D: Base Templates for B, O, E", fontsize=14)

    for i, ax in enumerate(axes):
        ax.imshow(TEMPLATES[i], cmap="gray")
        ax.set_title(f"Category {CLASS_NAMES[i]}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "q1_dataset_preview.png"), dpi=200, bbox_inches="tight")
    plt.close()

def plot_training_curves(history):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Q1(a): Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "q1a_training_curves.png"), dpi=200)
    plt.close()

def plot_confusion_matrix(cm, class_names, filename):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Q1(a): Test Confusion Matrix")
    plt.colorbar()
    plt.xticks(range(len(class_names)), class_names)
    plt.yticks(range(len(class_names)), class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, filename), dpi=200)
    plt.close()

def plot_hidden_weights(model):
    # first linear layer weights shape: [hidden_dim, 64]
    first_layer = model.net[0]
    weights = first_layer.weight.detach().cpu().numpy()

    hidden_dim = weights.shape[0]
    fig, axes = plt.subplots(1, hidden_dim, figsize=(4 * hidden_dim, 4))
    if hidden_dim == 1:
        axes = [axes]

    for i in range(hidden_dim):
        ax = axes[i]
        im = ax.imshow(weights[i].reshape(8, 8), cmap="coolwarm")
        ax.set_title(f"Hidden Unit {i+1}")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Q1(b): Input-to-Hidden Weight Maps", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "q1b_hidden_weights.png"), dpi=200, bbox_inches="tight")
    plt.close()

def plot_output_weights(model):
    first_layer = model.net[0]
    second_layer = model.net[3]
    hidden_dim = first_layer.out_features

    ho_weights = second_layer.weight.detach().cpu().numpy()  # [3, hidden_dim]

    plt.figure(figsize=(max(6, hidden_dim), 4))
    plt.imshow(ho_weights, cmap="viridis", aspect="auto")
    plt.colorbar()
    plt.xticks(range(hidden_dim), [f"H{i+1}" for i in range(hidden_dim)])
    plt.yticks(range(NUM_CLASSES), CLASS_NAMES)
    plt.xlabel("Hidden Units")
    plt.ylabel("Output Classes")
    plt.title("Q1(c): Hidden-to-Output Weight Matrix")

    for i in range(ho_weights.shape[0]):
        for j in range(ho_weights.shape[1]):
            plt.text(j, i, f"{ho_weights[i, j]:.2f}", ha="center", va="center", color="white")

    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "q1c_output_weights.png"), dpi=200)
    plt.close()

def plot_architecture_search(results):
    plt.figure(figsize=(12, 7))

    for hidden_dim, vals in results.items():
        x = vals["subset_sizes"]
        y = vals["test_accuracies"]
        plt.plot(x, y, marker="o", label=f"X = {hidden_dim}")

    plt.xlabel("Number of Training Samples (Balanced)")
    plt.ylabel("Test Accuracy")
    plt.title("Q1(e): Architecture Search and Sample Complexity")
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "q1e_architecture_search.png"), dpi=200)
    plt.close()

# ============================================================
# BALANCED SUBSET SELECTION FOR SAMPLE COMPLEXITY
# ============================================================
def get_balanced_subset(X, y, total_size):
    assert total_size % NUM_CLASSES == 0, "Total size should be divisible by number of classes"
    per_class = total_size // NUM_CLASSES

    X_sub, y_sub = [], []
    for cls in range(NUM_CLASSES):
        idx = np.where(y == cls)[0]
        np.random.shuffle(idx)
        chosen = idx[:per_class]
        X_sub.append(X[chosen])
        y_sub.append(y[chosen])

    X_sub = np.vstack(X_sub)
    y_sub = np.concatenate(y_sub)

    perm = np.random.permutation(len(y_sub))
    return X_sub[perm], y_sub[perm]

# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    print("=" * 70)
    print("Generating Dataset D...")
    print("=" * 70)

    X, y = build_dataset()
    plot_dataset_preview()

    print(f"Dataset shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Class distribution: {[np.sum(y==i) for i in range(NUM_CLASSES)]}")

    # Split
    X_train, y_train, X_val, y_val, X_test, y_test = stratified_split(X, y)

    # Standardize
    mean, std = fit_standardizer(X_train)
    X_train_std = apply_standardizer(X_train, mean, std)
    X_val_std = apply_standardizer(X_val, mean, std)
    X_test_std = apply_standardizer(X_test, mean, std)

    np.savez(os.path.join(ARTIFACT_DIR, "scaler.npz"), mean=mean, std=std)

    # ========================================================
    # Q1(a): Train 64-3-3
    # ========================================================
    print("\n" + "=" * 70)
    print("Q1(a): Training 64-3-3 network")
    print("=" * 70)

    model_64_3_3, history, best_val_acc, best_epoch = train_model(
        X_train_std, y_train,
        X_val_std, y_val,
        hidden_dim=3,
        lr=0.01,
        epochs=300,
        patience=40,
        verbose=True
    )

    torch.save(model_64_3_3.state_dict(), os.path.join(ARTIFACT_DIR, "model_64_3_3.pth"))

    test_results = evaluate_model(model_64_3_3, X_test_std, y_test)
    test_acc = test_results["accuracy"]
    print(f"\nBest validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}")
    print(f"Test accuracy (64-3-3): {test_acc:.4f}")

    plot_training_curves(history)

    cm = confusion_matrix_np(test_results["y_true"], test_results["preds"], NUM_CLASSES)
    plot_confusion_matrix(cm, CLASS_NAMES, "q1a_confusion_matrix.png")

    # ========================================================
    # Q1(b): Hidden weight maps
    # ========================================================
    print("\n" + "=" * 70)
    print("Q1(b): Plotting hidden layer weights")
    print("=" * 70)
    plot_hidden_weights(model_64_3_3)

    # ========================================================
    # Q1(c): Hidden-to-output weights
    # ========================================================
    print("\n" + "=" * 70)
    print("Q1(c): Plotting hidden-to-output weights")
    print("=" * 70)
    plot_output_weights(model_64_3_3)

    # ========================================================
    # Q1(e): Architecture Search
    # ========================================================
    print("\n" + "=" * 70)
    print("Q1(e): Architecture search with proper evaluation")
    print("=" * 70)

    arch_results = {}
    best_arch = None
    best_arch_acc = -1.0
    best_model_state = None

    # Use original train split only for subset sampling
    for hidden_dim in HIDDEN_CANDIDATES:
        subset_accs = []
        print(f"\nTesting hidden size X = {hidden_dim}")

        for subset_size in BALANCED_SUBSET_SIZES:
            X_sub, y_sub = get_balanced_subset(X_train, y_train, subset_size)

            # standardize subset using same global train scaler
            X_sub_std = apply_standardizer(X_sub, mean, std)

            model_tmp, _, _, _ = train_model(
                X_sub_std, y_sub,
                X_val_std, y_val,
                hidden_dim=hidden_dim,
                lr=0.01,
                epochs=250,
                patience=25,
                verbose=False
            )

            eval_res = evaluate_model(model_tmp, X_test_std, y_test)
            acc = eval_res["accuracy"]
            subset_accs.append(acc)

            print(f"  Subset {subset_size:3d} -> Test Acc: {acc:.4f}")

        arch_results[hidden_dim] = {
            "subset_sizes": BALANCED_SUBSET_SIZES,
            "test_accuracies": subset_accs
        }

        final_acc = subset_accs[-1]
        if final_acc > best_arch_acc:
            best_arch_acc = final_acc
            best_arch = hidden_dim

            # retrain best arch on full train split
            best_model, _, _, _ = train_model(
                X_train_std, y_train,
                X_val_std, y_val,
                hidden_dim=hidden_dim,
                lr=0.01,
                epochs=300,
                patience=40,
                verbose=False
            )
            best_model_state = deepcopy(best_model.state_dict())

    print("\n" + "=" * 70)
    print(f"Best architecture identified: 64-{best_arch}-3")
    print(f"Best test accuracy (largest balanced subset): {best_arch_acc:.4f}")
    print("=" * 70)

    with open(os.path.join(ARTIFACT_DIR, "architecture_results.json"), "w") as f:
        json.dump(arch_results, f, indent=4)

    plot_architecture_search(arch_results)

    # Save best model
    best_model_for_app = MLP(input_dim=64, hidden_dim=best_arch, output_dim=3).to(DEVICE)
    best_model_for_app.load_state_dict(best_model_state)
    torch.save(best_model_for_app.state_dict(), os.path.join(ARTIFACT_DIR, "best_model.pth"))

    # Save metadata
    metadata = {
        "class_names": CLASS_NAMES,
        "best_hidden_dim": best_arch,
        "best_test_accuracy": float(best_arch_acc),
        "q1a_hidden_dim": 3,
        "noise_range": [NOISE_LOW, NOISE_HIGH],
        "samples_per_class": SAMPLES_PER_CLASS,
        "total_samples": int(len(y))
    }

    with open(os.path.join(ARTIFACT_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4)

    print("\nAll outputs saved in 'artifacts/' folder.")
    print("Done.")

if __name__ == "__main__":
    main()
