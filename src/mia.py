import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score


def _collect_losses(model, loader, device="cpu"):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="none")
    losses = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            batch_losses = criterion(model(x), y)
            losses.extend(batch_losses.cpu().numpy().tolist())
    return np.array(losses)


def evaluate_mia(model, train_loader, test_loader, device="cpu"):
    """
    Loss-based Membership Inference Attack.
    Lower loss -> higher likelihood that the sample was in the training set.
    Returns ROC-AUC (0.50 = random guessing / strong privacy, 1.00 = total leakage).
    """
    train_losses = _collect_losses(model, train_loader, device)
    test_losses = _collect_losses(model, test_loader, device)

    # Negate losses so higher score = predicted member
    scores = np.concatenate([-train_losses, -test_losses])
    labels = np.concatenate([np.ones_like(train_losses), np.zeros_like(test_losses)])

    return float(roc_auc_score(labels, scores))
