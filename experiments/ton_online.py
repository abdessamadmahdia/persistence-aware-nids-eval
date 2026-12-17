# TON-IoT: online learners (River) evaluated prequentially on all rows in timestamp order, metrics
# on the second half. ARF over several seeds, Hoeffding Tree with and without ADWIN reset, with
# and without feature standardisation, and under label delay d (the label of row t is learned
# after row t+d-1 has been predicted).
# Environment: RIVER_VERSION (stops if the installed version differs; results use 0.26.1),
#              BLOCKS, ARF_SEEDS, DELAYS, TAG (output prefix, default ton).
# Outputs: <TAG>_online_summary.csv, <TAG>_online_perrow.csv.gz, <TAG>_online_log.txt
import os, sys, time, subprocess
from collections import deque
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".")
from common import *
try:
    import river
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "river"]); import river
try:    from river.forest import ARFClassifier
except Exception: from river.ensemble import AdaptiveRandomForestClassifier as ARFClassifier
from river.tree import HoeffdingTreeClassifier
from river.drift import ADWIN

EVAL_FROM = 0.50; ARF_MODELS = 10
ARF_SEEDS = [int(s) for s in os.environ.get("ARF_SEEDS", "42,1,2,3,4,5,6,7,8,9").split(",")]
DELAYS = [int(s) for s in os.environ.get("DELAYS", "10,100,1000,10000").split(",")]
BLOCKS = os.environ.get("BLOCKS", "1,2,3").split(",")
TAG = os.environ.get("TAG", "ton")
sys.stdout = Tee(os.path.join(OUT_DIR, f"{TAG}_online_log.txt"))
print(f"river {river.__version__}")
WANT = os.environ.get("RIVER_VERSION")
if WANT and river.__version__ != WANT:
    raise SystemExit(f"River {WANT} requested but {river.__version__} is installed; stopping so that versions are not mixed.")

def make_arf(seed):
    try:    return ARFClassifier(n_models=ARF_MODELS, seed=seed)
    except TypeError: return ARFClassifier(n_models=ARF_MODELS, random_state=seed)

def prequential(make_model, Xd, y, feat, delay=1, adwin=None):
    """adwin: None | 'keep' (detector kept after a reset) | 'reinit' (detector re-initialised at each reset).
    delay=1 is ordinary predict-then-learn; delay=d means label t is learned after row t+d-1 is predicted."""
    model = make_model(); n = len(y); preds = np.empty(n, np.int8); adw = ADWIN() if adwin else None
    resets = 0; q = deque(); rows = Xd.tolist()
    for i in range(n):
        x = dict(zip(feat, rows[i])); yp = model.predict_one(x); yp = 0 if yp is None else int(yp)
        preds[i] = yp; q.append((i, x))
        while q and q[0][0] <= i + 1 - delay:
            j, xj = q.popleft(); model.learn_one(xj, int(y[j]))
            if adw is not None:
                adw.update(0.0 if preds[j] == y[j] else 1.0)
                if adw.drift_detected:
                    model = make_model(); resets += 1
                    if adwin == "reinit": adw = ADWIN()
    global LAST_MODEL; LAST_MODEL = model
    return preds, resets

LAST_MODEL = None
def tree_info(m):
    keys = ["n_nodes", "n_active_leaves", "n_inactive_leaves", "height"]
    return {k: getattr(m, k, None) for k in keys} if hasattr(m, "n_nodes") else {}

def boundary_ci(yt, yp, bm, n_boot=5000, seed=SEED):
    """95% percentile interval of accuracy on transition rows (transition rows resampled with replacement)."""
    c = (yp[bm] == yt[bm]).astype(np.float64)
    if len(c) == 0: return np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, len(c), size=(n_boot, len(c)))
    return tuple(float(v) for v in np.percentile(c[idx].mean(1) * 100, [2.5, 97.5]))

def diag(name, block, y, pred, efi, delay=1, resets=None, seconds=None):
    ev = np.arange(efi, len(y)); yt, yp = y[ev], pred[ev]; prev = y[ev - 1]; bm = yt != prev
    m = metrics(yt, yp); pa = accuracy_score(yt, prev); lo, hi = run_bootstrap(yt, yp, prev)
    bl, bh = boundary_ci(yt, yp, bm)
    r = dict(block=block, method=name, delay=delay, **m,
             boundary_acc=accuracy_score(yt[bm], yp[bm]) * 100, within_acc=accuracy_score(yt[~bm], yp[~bm]) * 100,
             boundary_ci_low=bl, boundary_ci_high=bh,
             kappaT=kappa_t(m["acc"] / 100, pa), kappaT_ci_low=lo, kappaT_ci_high=hi,
             kappaT_bal=kappa_t(m["bal_acc"] / 100, balanced_accuracy_score(yt, prev)),
             resets=resets, seconds=seconds, eval_rows=len(ev), boundary_rows=int(bm.sum()),
             pred_attack_pct=float(np.mean(yp == 1) * 100), true_attack_pct=float(np.mean(yt == 1) * 100))
    if delay > 1:
        pd_ = y[ev - delay]; r["delayed_persistence_acc"] = accuracy_score(yt, pd_) * 100
        r["kappaT_vs_delayed_persistence"] = kappa_t(m["acc"] / 100, accuracy_score(yt, pd_))
    return r

def main():
    T = time.time(); data = load_dataset("ton")
    if data is None: raise SystemExit("TON_IoT_Train_Test_Network.csv not found under /kaggle/input")
    X, y, ts, feat, _ = data; n = len(y); efi = int(round(n * EVAL_FROM))
    Xstd = StandardScaler().fit(X[:efi]).transform(X).astype(np.float32)
    print(f"rows={n:,} features={len(feat)} eval_from={efi:,} eval_rows={n-efi:,}")
    rows, perrow = [], {"y_true": y[efi:]}
    def save():
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, f"{TAG}_online_summary.csv"), index=False)
        pd.DataFrame(perrow).to_csv(os.path.join(OUT_DIR, f"{TAG}_online_perrow.csv.gz"), index=False, compression="gzip")
    def go(name, block, make, Xd, delay=1, adwin=None):
        t0 = time.time(); p, r = prequential(make, Xd, y, feat, delay, adwin); s = time.time() - t0
        rows.append(diag(name, block, y, p, efi, delay, r if adwin else None, round(s))); perrow[f"{block}|{name}|d{delay}"] = p[efi:]
        rows[-1].update(tree_info(LAST_MODEL)); rows[-1]["river"] = river.__version__
        # where does a constant predictor start? share of attack predictions per tenth of the stream
        tenths = [round(float(np.mean(p[a:a + n // 10] == 1)) * 100, 1) for a in range(0, n, n // 10)][:10]
        rows[-1]["pred_attack_pct_by_tenth"] = str(tenths)
        q = rows[-1]
        print(f"  [{block}] {name:38s} d={delay:<6d} acc={q['acc']:.3f} F1={q['f1']:.2f} bdry={q['boundary_acc']:.2f} "
              f"within={q['within_acc']:.2f} kT={q['kappaT']:+.3f} [{q['kappaT_ci_low']:+.3f},{q['kappaT_ci_high']:+.3f}]"
              + (f" resets={r}" if adwin else "") + (f" kT_vs_delayed={q['kappaT_vs_delayed_persistence']:+.3f}" if delay > 1 else "")
              + f" pred_attack={q['pred_attack_pct']:.1f}%" + (f" nodes={q.get('n_nodes')} inactive={q.get('n_inactive_leaves')}" if q.get('n_nodes') is not None else "")
              + f" ({s/60:.1f} min)")
        print(f"      attack predictions by tenth of the stream (%): {tenths}")
        save()
    prev = np.r_[y[0], y[:-1]]
    rows.append(diag("persistence W=1", "ref", y, prev, efi))
    rf = make_rf(); rf.fit(Xstd[:efi], y[:efi]); bp = np.r_[y[:efi], rf.predict(Xstd[efi:])]
    rows.append(diag("batch RF (trained on first half)", "ref", y, bp, efi)); perrow["ref|batch RF|d1"] = bp[efi:]
    for r in rows: print(f"  [ref] {r['method']:38s} acc={r['acc']:.3f} F1={r['f1']:.2f} kT={r['kappaT']:+.3f}")
    save()
    if "1" in BLOCKS:
        print("\n[1] MAIN SETTING (standardised), ARF seeds and HT variants")
        for sd in ARF_SEEDS: go(f"ARF seed {sd}", "1-std", lambda sd=sd: make_arf(sd), Xstd)
        go("HT + ADWIN reset (ADWIN kept)", "1-std", HoeffdingTreeClassifier, Xstd, adwin="keep")
        go("HT + ADWIN reset (ADWIN re-initialised)", "1-std", HoeffdingTreeClassifier, Xstd, adwin="reinit")
        go("Hoeffding tree", "1-std", HoeffdingTreeClassifier, Xstd)
        go("Hoeffding tree, max_size 2000 MiB", "1-std", lambda: HoeffdingTreeClassifier(max_size=2000.0), Xstd)
        a = pd.DataFrame([r for r in rows if r["block"] == "1-std" and r["method"].startswith("ARF")])
        print(f"  ARF over {len(a)} seeds: kappaT mean {a.kappaT.mean():+.3f} sd {a.kappaT.std():.3f} "
              f"min {a.kappaT.min():+.3f} max {a.kappaT.max():+.3f}; boundary acc mean {a.boundary_acc.mean():.2f} sd {a.boundary_acc.std():.2f}")
    if "2" in BLOCKS:
        print("\n[2] NO STANDARDISATION")
        Xraw = X.astype(np.float32)
        go("ARF seed 42", "2-raw", lambda: make_arf(42), Xraw)
        go("HT + ADWIN reset (ADWIN re-initialised)", "2-raw", HoeffdingTreeClassifier, Xraw, adwin="reinit")
        go("HT + ADWIN reset (ADWIN kept)", "2-raw", HoeffdingTreeClassifier, Xraw, adwin="keep")
        go("Hoeffding tree", "2-raw", HoeffdingTreeClassifier, Xraw)
        go("Hoeffding tree, max_size 2000 MiB", "2-raw", lambda: HoeffdingTreeClassifier(max_size=2000.0), Xraw)
    if "3" in BLOCKS:
        print("\n[3] LABEL DELAY (standardised)")
        for d in DELAYS:
            go("ARF seed 42", "3-delay", lambda: make_arf(42), Xstd, delay=d)
            go("HT + ADWIN reset (ADWIN kept)", "3-delay", HoeffdingTreeClassifier, Xstd, delay=d, adwin="keep")
            go("Hoeffding tree", "3-delay", HoeffdingTreeClassifier, Xstd, delay=d)
    print("\n" + "=" * 78 + "\nSUMMARY\n" + "=" * 78)
    cols = ["block", "method", "delay", "acc", "f1", "mcc", "boundary_acc", "boundary_ci_low", "boundary_ci_high", "within_acc", "kappaT", "kappaT_ci_low",
            "kappaT_ci_high", "kappaT_bal", "resets", "pred_attack_pct", "n_nodes", "kappaT_vs_delayed_persistence"]
    print(pd.DataFrame(rows).reindex(columns=cols).round(3).to_string(index=False))
    print(f"\nDone in {(time.time()-T)/60:.1f} min. Files: {TAG}_online_summary.csv, {TAG}_online_perrow.csv.gz, {TAG}_online_log.txt")

if __name__ == "__main__":
    main()
