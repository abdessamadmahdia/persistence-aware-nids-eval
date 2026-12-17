"""Label persistence of a binary label sequence ordered in time."""
import numpy as np


def _entropy(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def same_class_rate(y):
    """Share (%) of rows whose label equals that of the preceding row."""
    y = np.asarray(y)
    return float(np.mean(y[1:] == y[:-1]) * 100)


def uncertainty_coefficient(y):
    """U = I(y_t; y_{t-1}) / H(y_t) for binary labels (0: no information, 1: previous label determines it)."""
    y = np.asarray(y)
    a, b = y[1:], y[:-1]
    joint = np.array([[np.mean((a == i) & (b == j)) for j in (0, 1)] for i in (0, 1)])
    h = _entropy(joint.sum(1))
    mi = h + _entropy(joint.sum(0)) - _entropy(joint.ravel())
    return mi / h if h > 0 else float("nan")


def class_runs(y):
    """Start index, length and class of every maximal single-class run."""
    y = np.asarray(y)
    starts = np.concatenate([[0], np.flatnonzero(np.diff(y)) + 1])
    lengths = np.diff(np.concatenate([starts, [len(y)]]))
    return starts, lengths, y[starts]


def label_persistence(y):
    """Summary of the label persistence of a window."""
    y = np.asarray(y)
    _, L, cls = class_runs(y)
    return dict(rows=int(len(y)), attack_pct=float(np.mean(y) * 100), same_class_pct=same_class_rate(y),
                U=uncertainty_coefficient(y), n_runs=int(len(L)),
                longest_normal_run=int(L[cls == 0].max()) if (cls == 0).any() else 0,
                longest_attack_run=int(L[cls == 1].max()) if (cls == 1).any() else 0)
