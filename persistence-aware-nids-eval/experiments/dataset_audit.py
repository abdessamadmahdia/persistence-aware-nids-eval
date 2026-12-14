# Dataset audit for the NetFlow v3 datasets and the corrected CIC-IDS2017:
#   [A] label persistence of the full file and of the modelling window, [B] exact feature list,
#   [C] pooled metrics on unique test rows with deployable baselines and run-resampling intervals
#       under both protocols, [D] duplicate and TTL checks.
# Environment: DATASET = tonv3 | cic | unsw | botiot | cic17
#              TARGET_UNIQUE (NF-ToN-IoT-v3: 500000), KEEP_TAIL (default 500000),
#              LABEL_MODE (cic17: attempted_as_benign, default, or attempted_as_attack).
# Outputs: audit_<dataset>_log.txt, _dataset_stats.csv, _features.txt, _window_search.csv,
#          _per_fold.csv, _summary.csv, _checks.csv
import os, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".")
import common as rc

DATASET = os.environ.get("DATASET", "tonv3")          # "tonv3" | "cic17" | "cic" | "unsw" | "botiot"
SEED = 42; N_FOLDS = 10; TEST_BLOCK = 0.10
RF_N_TREES = int(os.environ.get("RF_N_TREES", 300)); RF_MAX_DEPTH = 12; RF_MIN_LEAF = 5
SMOOTH_K = [5, 25, 101]; DELAYS = [1, 10, 100, 1000, 10000, 50000]; N_BOOT = 2000
TTL_COLS = ["MIN_TTL", "MAX_TTL"]
OUT_DIR = rc.OUT_DIR
CFG = dict(name=rc.DATASETS[DATASET]["name"])
TAG = "audit_" + CFG["name"].replace("-", "_")
sys.stdout = rc.Tee(os.path.join(OUT_DIR, f"{TAG}_log.txt"))
def out(name): return os.path.join(OUT_DIR, f"{TAG}_{name}")

# ============================================================================
# MODELS AND METRICS (identical probe to the paper)
# ============================================================================
def make_relationship(X, a, b):
    da, db = X - a, X - b
    return np.hstack([da, db, np.abs(da), np.abs(db),
                      np.linalg.norm(da, axis=1)[:, None], np.linalg.norm(db, axis=1)[:, None]]).astype(np.float32)

def make_rf():
    return RandomForestClassifier(n_estimators=RF_N_TREES, max_depth=RF_MAX_DEPTH, min_samples_leaf=RF_MIN_LEAF,
                                  random_state=SEED, n_jobs=-1, class_weight="balanced_subsample", max_features="sqrt")

def metrics(yt, yp):
    return dict(acc=accuracy_score(yt, yp) * 100, bal_acc=balanced_accuracy_score(yt, yp) * 100,
                f1_default=f1_score(yt, yp, average="macro", zero_division=0) * 100,
                f1_fixed=f1_score(yt, yp, labels=[0, 1], average="macro", zero_division=0) * 100,
                mcc=matthews_corrcoef(yt, yp))

def smooth(pred, k):
    c = np.cumsum(np.concatenate([[0], pred.astype(np.int64)]))
    i = np.arange(1, len(pred) + 1); lo = np.maximum(0, i - k)
    return ((c[i] - c[lo]) * 2 > (i - lo)).astype(int)

def kappa_t(a, p): return (a - p) / (1 - p) if p < 1 else float("nan")

def run_bootstrap(y_true, preds, pers):
    change = np.flatnonzero(np.diff(y_true)) + 1
    starts = np.concatenate([[0], change]); ends = np.concatenate([change, [len(y_true)]]); L = ends - starts
    cm = np.add.reduceat((preds == y_true).astype(np.int64), starts)
    cp = np.add.reduceat((pers == y_true).astype(np.int64), starts)
    idx = np.random.default_rng(SEED).integers(0, len(L), size=(N_BOOT, len(L)))
    n = L[idx].sum(1); am = cm[idx].sum(1) / n; ap = cp[idx].sum(1) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(ap < 1, (am - ap) / (1 - ap), np.nan)
    if np.all(np.isnan(k)): return np.nan, np.nan, len(L)
    return np.nanpercentile(k, 2.5), np.nanpercentile(k, 97.5), len(L)

def fold_plan(n, protocol):
    if protocol == "walkforward10":
        for k, frac in enumerate(np.linspace(0.50, 1.0 - TEST_BLOCK, N_FOLDS), 1):
            tr_end = int(round(n * frac)); yield k, tr_end, min(n, int(round(tr_end + n * TEST_BLOCK)))
    else:
        for k, frac in enumerate([0.5, 0.6, 0.7, 0.8, 0.9], 1):
            yield k, int(round(n * frac)), min(n, int(round(n * (frac + 0.1))))

# ============================================================================
# [C] METRIC AUDIT
# ============================================================================
def audit(X, y):
    n = len(y); per_fold, summary = [], []
    for protocol in ["walkforward10", "nonoverlap5"]:
        print("\n" + "=" * 78 + f"\n[C] METRIC AUDIT - {protocol}\n" + "=" * 78)
        first_te, uniq, foldacc = None, {}, {}
        for k, tr_end, te_end in fold_plan(n, protocol):
            te_idx = np.arange(tr_end, te_end); y_te = y[te_idx]
            if first_te is None: first_te = tr_end
            n_att = int(y_te.sum()); n_nor = len(y_te) - n_att; n_tr = int(np.sum(y_te != y[te_idx - 1]))
            print(f"fold {k}: train={tr_end:,} test={len(te_idx):,} normal={n_nor:,} attack={n_att:,} "
                  f"transitions={n_tr} single_class={'YES' if min(n_nor, n_att) == 0 else 'no'}")
            ytr = y[:tr_end]
            preds = {}
            if ytr.min() != ytr.max():
                sc = StandardScaler().fit(X[:tr_end]); Xs = sc.transform(X).astype(np.float32)
                aM, nM = Xs[:tr_end][ytr == 1].mean(0), Xs[:tr_end][ytr == 0].mean(0)
                for c, Zc in (("raw X", Xs), ("static", make_relationship(Xs, np.tile(aM, (n, 1)), np.tile(nM, (n, 1))))):
                    rf = make_rf(); rf.fit(Zc[:tr_end], ytr); preds[c] = rf.predict(Zc[te_idx]).astype(int)
                del Xs
                for kk in SMOOTH_K: preds[f"raw X smoothed k={kk}"] = smooth(preds["raw X"], kk)
            else:
                print("   training block has one class only: RF conditions skipped for this fold")
            preds["majority class (training)"] = np.full(len(te_idx), int(ytr.mean() >= 0.5))
            for dd in DELAYS:
                if dd <= tr_end:
                    preds["persistence W=1" if dd == 1 else f"delayed persistence d={dd}"] = y[te_idx - dd]
            for c, p in preds.items():
                m = metrics(y_te, p)
                per_fold.append(dict(dataset=CFG["name"], protocol=protocol, fold=k, train_rows=tr_end,
                                     test_rows=len(te_idx), n_normal=n_nor, n_attack=n_att, n_transitions=n_tr,
                                     single_class=min(n_nor, n_att) == 0, condition=c, **m))
                foldacc.setdefault(c, []).append(m["acc"] / 100)
                uniq.setdefault(c, np.full(n, -1, dtype=np.int8))[te_idx] = p
        ri = np.arange(first_te, n); y_u, pers_u = y[ri], y[ri - 1]
        acc_p_u = accuracy_score(y_u, pers_u); pa_fold = np.mean(foldacc["persistence W=1"])
        dfp = pd.DataFrame([r for r in per_fold if r["protocol"] == protocol])
        for c, arr in uniq.items():
            p_u = arr[ri].astype(int); valid = p_u >= 0
            if not valid.all():
                print(f"   note: {c} has {np.sum(~valid)} unscored rows (skipped folds); pooled metrics on scored rows")
            mu = metrics(y_u[valid], p_u[valid]); sub = dfp[dfp.condition == c]
            lo, hi, nr = run_bootstrap(y_u[valid], p_u[valid], pers_u[valid])
            acc_p_valid = accuracy_score(y_u[valid], pers_u[valid])
            summary.append(dict(dataset=CFG["name"], protocol=protocol, condition=c,
                foldmean_f1_default=sub.f1_default.mean(), foldsd_f1_default=sub.f1_default.std(ddof=0),
                foldmean_f1_fixed=sub.f1_fixed.mean(), foldmean_mcc=sub.mcc.mean(),
                kappaT_paper_pooled=kappa_t(np.mean(foldacc[c]), pa_fold),
                unique_rows=int(valid.sum()), pooled_acc=mu["acc"], pooled_bal_acc=mu["bal_acc"],
                pooled_f1=mu["f1_default"], pooled_mcc=mu["mcc"],
                kappaT_unique=kappa_t(mu["acc"] / 100, acc_p_valid), kappaT_ci_low=lo, kappaT_ci_high=hi,
                n_class_runs=nr))
    return pd.DataFrame(per_fold), pd.DataFrame(summary)

# ============================================================================
# [D] DUPLICATE AND SHORTCUT CHECKS (raw-feature RF, walk-forward10)
# ============================================================================
def row_hash(A):
    return pd.util.hash_pandas_object(pd.DataFrame(A), index=False).to_numpy()

def checks(X, y, feats):
    print("\n" + "=" * 78 + "\n[D] DUPLICATE AND SHORTCUT CHECKS (raw-feature RandomForest, 10-fold walk-forward)\n" + "=" * 78)
    rows = []
    # feature-level duplicates in the whole modelling set
    h = row_hash(X); hy = row_hash(np.column_stack([X, y]))
    n_feat_dup = len(h) - pd.Series(h).nunique(); n_feat_label_dup = len(hy) - pd.Series(hy).nunique()
    conflict = pd.DataFrame({"h": h, "y": y}).groupby("h").y.nunique()
    print(f"rows={len(y):,}  feature-identical duplicates={n_feat_dup:,}  identical incl. label={n_feat_label_dup:,}  "
          f"feature vectors with conflicting labels={int((conflict > 1).sum()):,}")
    ttl = [c for c in TTL_COLS if c in feats]
    variants = {"as in paper": dict(dedup=False, drop=[]),
                "feature-level de-duplication": dict(dedup=True, drop=[]),
                "without TTL fields": dict(dedup=False, drop=ttl),
                "feature de-dup + without TTL": dict(dedup=True, drop=ttl)}
    for name, v in variants.items():
        keep_cols = [i for i, f in enumerate(feats) if f not in v["drop"]]
        Xv, yv = X[:, keep_cols], y
        if v["dedup"]:
            hv = row_hash(np.column_stack([Xv, yv])); first = ~pd.Series(hv).duplicated().to_numpy()
            Xv, yv = Xv[first], yv[first]
        n = len(yv); accs, paccs, f1s, overlap = [], [], [], []
        y_all_te, p_all_te, prev_all_te = [], [], []
        hrow = row_hash(Xv)
        for k, tr_end, te_end in fold_plan(n, "walkforward10"):
            te_idx = np.arange(tr_end, te_end); ytr = yv[:tr_end]
            seen = set(hrow[:tr_end].tolist()); overlap.append(np.mean([x in seen for x in hrow[te_idx]]) * 100)
            if ytr.min() == ytr.max(): continue
            sc = StandardScaler().fit(Xv[:tr_end])
            rf = make_rf(); rf.fit(sc.transform(Xv[:tr_end]), ytr)
            p = rf.predict(sc.transform(Xv[te_idx])).astype(int)
            accs.append(accuracy_score(yv[te_idx], p)); paccs.append(accuracy_score(yv[te_idx], yv[te_idx - 1]))
            f1s.append(f1_score(yv[te_idx], p, average="macro", zero_division=0) * 100)
            y_all_te.append(yv[te_idx]); p_all_te.append(p); prev_all_te.append(yv[te_idx - 1])
        yy, pp, ppv = np.concatenate(y_all_te), np.concatenate(p_all_te), np.concatenate(prev_all_te)
        r = dict(dataset=CFG["name"], variant=name, rows=n, features=len(keep_cols), dropped_features=",".join(v["drop"]),
                 test_rows_seen_in_training_pct=float(np.mean(overlap)),
                 foldmean_f1_default=float(np.mean(f1s)), foldmean_acc=float(np.mean(accs)) * 100,
                 persistence_acc=float(np.mean(paccs)) * 100, kappaT_paper_pooled=kappa_t(np.mean(accs), np.mean(paccs)),
                 pooled_f1_overlapping=f1_score(yy, pp, average="macro", zero_division=0) * 100,
                 pooled_mcc_overlapping=matthews_corrcoef(yy, pp))
        rows.append(r)
        print(f"{name:32s} rows={n:,} feat={len(keep_cols)}  seen-in-train={r['test_rows_seen_in_training_pct']:.2f}%  "
              f"F1={r['foldmean_f1_default']:.2f}  acc={r['foldmean_acc']:.2f}  pers_acc={r['persistence_acc']:.2f}  "
              f"kappaT={r['kappaT_paper_pooled']:+.2f}")
    extra = dict(feature_identical_duplicates=n_feat_dup, identical_incl_label=n_feat_label_dup,
                 conflicting_label_vectors=int((conflict > 1).sum()))
    return pd.DataFrame(rows), extra

# ============================================================================
# MAIN
# ============================================================================
def run():
    t0 = time.time()
    D = rc.load_window(DATASET); X, y, ts, feats, info = D["X"], D["y"], D["ts"], D["feats"], D["info"]
    tail = rc.label_stats_full(y)
    print(f"\nMODELLING SET ({info['window_rule']}): rows={len(y):,} features={len(feats)} attack={y.mean()*100:.2f}% "
          f"same-class={tail['same_class_pct']:.2f}% U={tail['U']:.3f}")
    print(f"exact duplicates removed={info['exact_duplicates_removed']:,}  dropped columns={info['dropped_columns']}  "
          f"zero-variance dropped={info['zero_variance_dropped']}  label={info['label_mode']}")
    leak = [f for f in feats if any(s in f.upper() for s in ("MILLISECONDS", "TIMESTAMP", " IP", "PORT"))
            and "DURATION" not in f.upper()]
    print(f"identifier / absolute-time columns left among features: {leak if leak else 'NONE'}")
    with open(out("features.txt"), "w") as f:
        f.write(f"{CFG['name']}: {len(feats)} modelling features (identical in every fold)\nwindow: {info['window_rule']}\n"
                f"label: {info['label_mode']}\ndropped before modelling: {info['dropped_columns']}\n"
                f"zero-variance in the modelling window: {info['zero_variance_dropped']}\n\n" + "\n".join(feats) + "\n")
    if info["window_trace"]: pd.DataFrame(info["window_trace"]).to_csv(out("window_search.csv"), index=False)
    srows = [dict(dataset=CFG["name"], scope="full file", label=info["label_mode"], **D["full"]),
             dict(dataset=CFG["name"], scope=f"modelling window ({info['window_rule']}, de-duplicated)",
                  label=info["label_mode"], **tail, distinct_timestamps=int(np.unique(ts).size))]
    labelsets = [(info["label_mode"], y)]
    if D["y_alt"] is not None:
        alt = "attempted_as_attack" if info["label_mode"] == "attempted_as_benign" else "attempted_as_benign"
        srows += [dict(dataset=CFG["name"], scope="full file", label=alt, **D["full_alt"]),
                  dict(dataset=CFG["name"], scope=f"modelling window ({info['window_rule']}, de-duplicated)", label=alt,
                       **rc.label_stats_full(D["y_alt"]), distinct_timestamps=int(np.unique(ts).size))]
        labelsets.append((alt, D["y_alt"]))
    stats = pd.DataFrame(srows)
    ppfs, smms = [], []
    for lab, yy in labelsets:
        print("\n" + "#" * 78 + f"\nLABELS: {lab}\n" + "#" * 78)
        ppf, smm = audit(X, yy); ppf.insert(1, "label", lab); smm.insert(1, "label", lab); ppfs.append(ppf); smms.append(smm)
        pd.concat(ppfs).to_csv(out("per_fold.csv"), index=False); pd.concat(smms).to_csv(out("summary.csv"), index=False)
    ppf, smm = pd.concat(ppfs), pd.concat(smms)
    chk, extra = checks(X, y, feats); chk.insert(1, "label", info["label_mode"])
    for k, v in extra.items(): stats.loc[stats.scope != "full file", k] = v
    stats.to_csv(out("dataset_stats.csv"), index=False); chk.to_csv(out("checks.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\n" + "=" * 78 + "\nDATASET STATISTICS\n" + "=" * 78); print(stats.round(4).to_string(index=False))
    cols = ["label", "protocol", "condition", "unique_rows", "pooled_acc", "pooled_f1", "pooled_mcc",
            "kappaT_unique", "kappaT_ci_low", "kappaT_ci_high", "foldmean_f1_default"]
    print("\n" + "=" * 78 + "\nSUMMARY\n" + "=" * 78); print(smm[cols].round(3).to_string(index=False))
    print("\n" + "=" * 78 + "\nCHECKS\n" + "=" * 78); print(chk.round(3).to_string(index=False))
    print(f"\nRuntime: {time.time()-t0:.0f}s   Outputs in {OUT_DIR}")

if __name__ == "__main__":
    run()
