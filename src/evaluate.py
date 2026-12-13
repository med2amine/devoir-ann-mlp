import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay, accuracy_score,
                             average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)


def predict_proba(model, X, device="cpu"):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, device=device)).squeeze(1)
    return torch.sigmoid(logits).cpu().numpy()


def compute_metrics(y_true, probs, threshold=0.5):
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    accuracy = accuracy_score(y_true, pred)
    return {"accuracy": accuracy,
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "specificity": tn / (tn + fp),
            "f1": f1_score(y_true, pred, zero_division=0),
            "error_rate": 1 - accuracy,
            "roc_auc": roc_auc_score(y_true, probs),
            "pr_auc": average_precision_score(y_true, probs)}


def best_threshold(y_val, probs_val):
    precision, recall, thresholds = precision_recall_curve(y_val, probs_val)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def _finish(fig, save_path):
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200)
    plt.show()


def plot_losses(history, title, save_path=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="Train")
    ax.plot(epochs, history["val_loss"], label="Validation")
    ax.set(title=title, xlabel="Epoch", ylabel="Binary cross-entropy")
    ax.legend()
    _finish(fig, save_path)


def plot_confusion(y_true, probs, threshold=0.5, save_path=None):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, (probs >= threshold).astype(int),
        display_labels=["no", "yes"], ax=ax)
    ax.set_title(f"Confusion matrix (threshold = {threshold:.2f})")
    _finish(fig, save_path)


def plot_roc_pr(y_true, probs, save_path=None):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(y_true, probs, ax=left)
    left.plot([0, 1], [0, 1], "--", color="gray")
    left.set_title("ROC curve")
    PrecisionRecallDisplay.from_predictions(y_true, probs, ax=right)
    right.axhline(np.mean(y_true), ls="--", color="gray")   # random model
    right.set_title("Precision-Recall curve")
    _finish(fig, save_path)