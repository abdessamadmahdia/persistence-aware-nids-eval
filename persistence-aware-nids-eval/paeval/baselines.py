"""Previous-label reference and deployable baselines."""
import numpy as np


def persistence(y, idx):
    """Window = 1 persistence: each row in `idx` gets the label of the preceding row of `y`
    (for the first test row, the last training label). Needs the previous true label, so it is a
    reference for how much the label sequence predicts, not a deployable detector."""
    idx = np.asarray(idx)
    return np.asarray(y)[idx - 1]


def delayed_persistence(y, idx, d):
    """Label of the row d positions earlier (deployable when labels arrive with a delay of d rows)."""
    idx = np.asarray(idx)
    if np.any(idx - d < 0):
        raise ValueError("delay larger than the history available before the first test row")
    return np.asarray(y)[idx - d]


def majority_class(y_train, n):
    """Majority class of the training block, predicted for n rows."""
    return np.full(n, int(np.mean(y_train) > 0.5) if len(y_train) else 0, dtype=int)


def smooth_predictions(pred, k):
    """Causal majority vote over the last k predictions (including the current one) within a test block."""
    pred = np.asarray(pred).astype(np.int64)
    c = np.cumsum(np.concatenate([[0], pred]))
    i = np.arange(1, len(pred) + 1)
    lo = np.maximum(0, i - k)
    return ((c[i] - c[lo]) * 2 > (i - lo)).astype(int)
