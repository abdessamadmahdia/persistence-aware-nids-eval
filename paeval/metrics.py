"""Metrics: conventional scores, Kappa-Temporal, boundary-stratified accuracy, run-resampling bootstrap."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef


def classification_metrics(y_true, y_pred):
    """Accuracy, balanced accuracy and macro-F1 in %, and MCC. Macro-F1 averages over the labels present in
    y_true or y_pred (zero_division=0); MCC is 0 when undefined. Compute these once over all scored rows,
    not as a mean over test blocks that may contain a single class."""
    return dict(acc=accuracy_score(y_true, y_pred) * 100, bal_acc=balanced_accuracy_score(y_true, y_pred) * 100,
                f1=f1_score(y_true, y_pred, average="macro", zero_division=0) * 100,
                mcc=matthews_corrcoef(y_true, y_pred))


def kappa_temporal(acc, acc_persistence):
    """Kappa-Temporal = (acc - acc_p) / (1 - acc_p), with accuracies as fractions. Equals 1 - e / e_p for
    error rates e and e_p, so it is positive exactly when the method errs less often than persistence.
    Unbounded below."""
    return (acc - acc_persistence) / (1 - acc_persistence) if acc_persistence < 1 else float("nan")


def boundary_mask(y, idx):
    """True for rows of `idx` whose label differs from that of the preceding row (class transitions)."""
    y = np.asarray(y); idx = np.asarray(idx)
    return y[idx] != y[idx - 1]


def boundary_within_accuracy(y_true, y_pred, boundary):
    """Accuracy (%) on transition rows and within single-class blocks, and the share of errors in each."""
    y_true, y_pred, boundary = map(np.asarray, (y_true, y_pred, boundary))
    err = y_true != y_pred
    b = float(np.mean(~err[boundary]) * 100) if boundary.any() else float("nan")
    w = float(np.mean(~err[~boundary]) * 100) if (~boundary).any() else float("nan")
    share_within = float(err[~boundary].sum() / err.sum() * 100) if err.any() else float("nan")
    return dict(boundary_acc=b, within_acc=w, errors_within_pct=share_within, transitions=int(boundary.sum()))


def run_bootstrap_ci(y_true, y_pred, y_persistence, n_boot=2000, seed=42, level=95):
    """Interval for Kappa-Temporal that resamples whole class runs of y_true (errors cluster in time).
    Runs are treated as independent; with runs of very unequal length the interval is approximate."""
    y_true, y_pred, y_persistence = map(np.asarray, (y_true, y_pred, y_persistence))
    starts = np.concatenate([[0], np.flatnonzero(np.diff(y_true)) + 1])
    L = np.diff(np.concatenate([starts, [len(y_true)]]))
    cm = np.add.reduceat((y_pred == y_true).astype(np.int64), starts)
    cp = np.add.reduceat((y_persistence == y_true).astype(np.int64), starts)
    idx = np.random.default_rng(seed).integers(0, len(L), size=(n_boot, len(L)))
    n = L[idx].sum(1); am = cm[idx].sum(1) / n; ap = cp[idx].sum(1) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(ap < 1, (am - ap) / (1 - ap), np.nan)
    if np.all(np.isnan(k)):
        return float("nan"), float("nan")
    a = (100 - level) / 2
    return float(np.nanpercentile(k, a)), float(np.nanpercentile(k, 100 - a))
