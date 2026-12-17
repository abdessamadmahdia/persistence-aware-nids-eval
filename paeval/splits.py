"""Chronological splits and unique-row scoring."""
import numpy as np


def walk_forward(n, n_folds=10, first=0.50, last=0.90, test=0.10):
    """Expanding-window walk-forward folds: fold k trains on rows [0, tr_end) and tests on [tr_end, te_end).
    Training ends are equally spaced between `first` and `last` of the rows; test blocks cover `test` of the
    rows, so consecutive blocks overlap when (last - first) / (n_folds - 1) < test."""
    out = []
    for k, frac in enumerate(np.linspace(first, last, n_folds), 1):
        tr_end = int(round(n * frac))
        out.append((k, tr_end, min(n, int(round(tr_end + n * test)))))
    return out


def non_overlapping(n, fracs=(0.5, 0.6, 0.7, 0.8, 0.9), test=0.10):
    """Non-overlapping test blocks: train on [0, f*n), test on [f*n, (f + test)*n)."""
    return [(k, int(round(n * f)), min(n, int(round(n * (f + test))))) for k, f in enumerate(fracs, 1)]


def unique_row_predictions(n, fold_predictions):
    """Combine fold predictions so that every test row is scored once, by the model whose training block
    ends most recently before it. `fold_predictions` is a list of (tr_end, te_end, pred) in fold order
    (increasing tr_end). Returns an int array of length n with -1 for rows that are never tested."""
    out = np.full(n, -1, dtype=np.int64)
    for tr_end, te_end, pred in sorted(fold_predictions, key=lambda t: t[0]):
        out[tr_end:te_end] = np.asarray(pred)
    return out
