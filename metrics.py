"""Evaluation metrics for ARIA."""

import numpy as np
from scipy import stats


def mse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Mean Squared Error."""
    return float(np.mean((predictions - targets) ** 2))


def ranking_accuracy(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Pairwise ranking accuracy."""
    n = len(predictions)
    if n < 2:
        return 1.0
    correct = total = 0
    for i in range(n):
        for j in range(i + 1, n):
            if targets[i] == targets[j]:
                continue
            total += 1
            if (predictions[i] < predictions[j]) == (targets[i] < targets[j]):
                correct += 1
    return correct / total if total > 0 else 1.0


def spearman_correlation(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Spearman rank correlation coefficient."""
    if len(predictions) < 2:
        return 0.0
    corr, _ = stats.spearmanr(predictions, targets)
    return float(corr) if not np.isnan(corr) else 0.0
