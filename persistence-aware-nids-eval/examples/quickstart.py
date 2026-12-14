"""Apply the persistence-aware protocol to any chronological predictions.

Replace the synthetic data below with your own: `y` is the binary label sequence of the evaluation window,
ordered by time; `fit_predict` trains a label-free detector on rows [0, tr_end) and predicts [tr_end, te_end).
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import paeval as pa

rng = np.random.default_rng(0)
n = 20_000
y = np.repeat(rng.integers(0, 2, 200), 100)                 # labels in single-class blocks of 100 rows
X = rng.normal(size=(n, 8)) + y[:, None] * rng.normal(0.8, 0.1, 8)


def fit_predict(tr_end, te_end):
    m = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    m.fit(X[:tr_end], y[:tr_end])
    return m.predict(X[tr_end:te_end])


print("Label persistence of the window:", pa.label_persistence(y))
folds = [(tr, te, fit_predict(tr, te)) for _, tr, te in pa.walk_forward(n)]
r = pa.evaluate_folds(y, folds)
print(f"accuracy {r['method']['acc']:.2f}%  persistence {r['persistence']['acc']:.2f}%")
print(f"Kappa-Temporal {r['kappa_t']:+.3f}  95% CI [{r['kappa_t_ci'][0]:+.3f}, {r['kappa_t_ci'][1]:+.3f}]"
      f"  balanced {r['kappa_t_balanced']:+.3f}")
print(f"boundary accuracy {r['boundary_acc']:.2f}%  within-block {r['within_acc']:.2f}%"
      f"  errors within blocks {r['errors_within_pct']:.1f}%")
for d in (10, 100, 1000):
    idx = np.arange(n // 2, n)
    acc_d = np.mean(pa.delayed_persistence(y, idx, d) == y[idx]) * 100
    print(f"delayed persistence d={d}: {acc_d:.2f}%")
