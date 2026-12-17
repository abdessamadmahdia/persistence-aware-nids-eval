# TON-IoT: prototype conditions of Table III with unique-row pooled scoring.
#   PART=A : ordering audit (file order vs timestamp order, timestamp ties, within-timestamp
#            shuffles, traffic-type blocks), raw features, static prototype, leaked prototype
#            (B = 50/100/200), shuffled leaked prototype, time-conditioned prototype, mixed-bin counts.
#   PART=B : recency prototype (W = 50/250/1000) and its shuffled controls.
# Both protocols (10-fold walk-forward, five non-overlapping blocks); boundary and within-block
# accuracy for every condition.
import os, sys, time
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".")
from common import *

PART = os.environ.get("PART", "A").upper()
PROTOCOLS = os.environ.get("PROTOCOLS", "walkforward10,nonoverlap5").split(",")
RECENCY_WINDOWS = [50, 250, 1000]
ORACLE_BINS = [50, 100, 200]
TAG = f"ton_prototypes_{PART}"
sys.stdout = Tee(os.path.join(OUT_DIR, f"{TAG}_log.txt"))

# ---------------------------------------------------------------- prototype constructions (paper code)
def rel(X, a, b):
    da, db = X - a, X - b
    return np.hstack([da, db, np.abs(da), np.abs(db),
                      np.linalg.norm(da, axis=1)[:, None], np.linalg.norm(db, axis=1)[:, None]]).astype(np.float32)

def bin_ids(ts, B):
    e = np.quantile(ts, np.linspace(0, 1, B + 1)); e[0] -= 1; e[-1] += 1
    return np.clip(np.searchsorted(e, ts, side="right") - 1, 0, B - 1)

def oracle(Xs, y, ts, B):
    bid = bin_ids(ts, B)
    ga = Xs[y == 1].mean(0) if (y == 1).any() else Xs.mean(0)
    gn = Xs[y == 0].mean(0) if (y == 0).any() else Xs.mean(0)
    aM = np.tile(ga, (B, 1)).astype(np.float32); nM = np.tile(gn, (B, 1)).astype(np.float32)
    for k in range(B):
        m = bid == k; ma, mn = m & (y == 1), m & (y == 0)
        if ma.any(): aM[k] = Xs[ma].mean(0)
        if mn.any(): nM[k] = Xs[mn].mean(0)
    return aM[bid], nM[bid]

def recency(Xs, y, W, fa, fb):
    n, d = Xs.shape
    yA = (y == 1).astype(np.float64); yN = (y == 0).astype(np.float64)
    csA = np.vstack([np.zeros((1, d)), np.cumsum(Xs * yA[:, None], 0)])
    csN = np.vstack([np.zeros((1, d)), np.cumsum(Xs * yN[:, None], 0)])
    cA = np.concatenate([[0], np.cumsum(yA)]); cN = np.concatenate([[0], np.cumsum(yN)])
    hi = np.arange(n); lo = np.maximum(0, hi - W)
    def bd(cs, cnt, fb):
        sw = cs[hi] - cs[lo]; cw = cnt[hi] - cnt[lo]; se = cs[hi]; ce = cnt[hi]
        o = np.tile(fb, (n, 1)).astype(np.float64); mw = cw > 0; o[mw] = sw[mw] / cw[mw][:, None]
        me = (~mw) & (ce > 0); o[me] = se[me] / ce[me][:, None]; return o.astype(np.float32)
    return bd(csA, cA, fa), bd(csN, cN, fb)

def quad_proto(Xs, y, ts, tr):
    tmin, tmax = ts[tr].min(), ts[tr].max(); u = (ts - tmin) / max(tmax - tmin, 1e-9)
    out = []
    for c in (1, 0):
        m = tr & (y == c); Phi = np.column_stack([u[m], u[m] ** 2])
        r = Ridge(alpha=1.0).fit(Phi, Xs[m]); out.append(r.predict(np.column_stack([u, u ** 2])).astype(np.float32))
    return out[0], out[1]

# ---------------------------------------------------------------- PART A: ordering audit
def ordering_audit(path):
    print("\n" + "=" * 78 + "\n[ORDERING AUDIT] TON-IoT Train_Test\n" + "=" * 78)
    raw = pd.read_csv(path, low_memory=False); raw.columns = [c.strip() for c in raw.columns]
    rows = []
    def add(name, y, extra=None):
        s = label_stats(y); s.update(variant=name, rows=len(y)); s.update(extra or {}); rows.append(s)
        print(f"  {name:48s} same-class={s['same_class_pct']:6.2f}%  U={s['U']:.3f}  runs={s['n_runs']:,}  "
              f"longest N/A={s['longest_normal_run']:,}/{s['longest_attack_run']:,}")
    add("file order, before de-duplication", raw["label"].astype(int).to_numpy())
    obj = raw.select_dtypes(include="object").columns
    df = raw.copy(); df[obj] = df[obj].apply(lambda s: s.astype(str).str.strip()).replace({"-": "n/a"})
    df = df.drop_duplicates().reset_index(drop=True)
    yf = df["label"].astype(int).to_numpy(); tf = pd.to_numeric(df["ts"], errors="coerce").ffill().fillna(0).to_numpy()
    add("file order, after de-duplication", yf)
    o = np.argsort(tf, kind="mergesort"); ys, ts, types = yf[o], tf[o], df["type"].astype(str).to_numpy()[o]
    add("sorted by ts (stable), after de-duplication = paper", ys)
    print(f"  file already sorted by ts: {bool(np.all(np.diff(tf) >= 0))};  "
          f"rows moved by sorting: {int((o != np.arange(len(o))).sum()):,}")
    tie = np.r_[False, ts[1:] == ts[:-1]]
    print(f"  distinct ts: {len(np.unique(ts)):,};  rows tied with previous row: {tie.sum():,} ({tie.mean()*100:.1f}%)")
    grp = np.r_[0, np.cumsum(~tie[1:])]                       # tie-group id
    mixed = pd.Series(ys).groupby(grp).nunique(); print(f"  tie groups containing both classes: {(mixed > 1).sum():,} of {len(mixed):,}")
    # within-timestamp shuffles: labels permuted inside each tie group only
    pers_acc = []
    for seed in range(10):
        r = np.random.default_rng(seed); key = r.random(len(ys))
        perm = np.lexsort((key, grp)); yp = ys[perm]
        add(f"within-timestamp shuffle, seed {seed}", yp)
        h = len(yp) // 2; pers_acc.append(np.mean(yp[h:] == yp[h - 1:-1]) * 100)
    print(f"  persistence accuracy on 2nd half under tie shuffles: mean {np.mean(pers_acc):.3f}%, "
          f"min {np.min(pers_acc):.3f}%, max {np.max(pers_acc):.3f}%  (paper order: "
          f"{np.mean(ys[len(ys)//2:] == ys[len(ys)//2-1:-1])*100:.3f}%)")
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "ton_prototypes_A_ordering_label_stats.csv"), index=False)

    # block map by attack type (runs of identical 'type' in the paper order)
    ch = np.flatnonzero(types[1:] != types[:-1]) + 1; st = np.r_[0, ch]; en = np.r_[ch, len(types)]
    bm = pd.DataFrame(dict(type=types[st], start_row=st, end_row=en - 1, length=en - st,
                           t_start=pd.to_datetime(ts[st], unit="s"), t_end=pd.to_datetime(ts[en - 1], unit="s")))
    bm["label"] = (bm["type"] != "normal").astype(int)
    bm.to_csv(os.path.join(OUT_DIR, "ton_prototypes_A_type_block_map.csv"), index=False)
    big = bm[bm.length >= 1000]
    print(f"\n  type runs: {len(bm):,}; runs with >= 1000 rows: {len(big):,} (cover {big.length.sum()/len(ts)*100:.1f}% of rows)")
    print(big.head(60).to_string(index=False))
    summ = bm.groupby("type").agg(runs=("length", "size"), rows=("length", "sum"), longest=("length", "max"),
                                  first=("t_start", "min"), last=("t_end", "max"))
    print("\n  per type:\n" + summ.to_string()); summ.to_csv(os.path.join(OUT_DIR, "ton_prototypes_A_type_summary.csv"))

    # per-fold composition by type, both protocols
    comp = []
    for proto in ["walkforward10", "nonoverlap5"]:
        for k, a, b in fold_plan(len(ys), proto):
            vc = pd.Series(types[a:b]).value_counts()
            comp.append(dict(protocol=proto, fold=k, test_start=a, test_end=b,
                             t_start=pd.to_datetime(ts[a], unit="s"), t_end=pd.to_datetime(ts[b - 1], unit="s"),
                             transitions=int((ys[a:b] != ys[a - 1:b - 1]).sum()), **vc.to_dict()))
    comp = pd.DataFrame(comp).fillna(0); comp.to_csv(os.path.join(OUT_DIR, "ton_prototypes_A_fold_composition.csv"), index=False)
    print("\n  fold composition:\n" + comp.to_string(index=False))

    # overlap with the NF-ToN-IoT-v3 time span (2019-04-23 onwards, inventory run)
    nf0 = pd.Timestamp("2019-04-23 00:00:00").timestamp()
    inside = ts >= nf0
    print(f"\n  rows on or after 2019-04-23 (NF-ToN-IoT-v3 span starts that day): {inside.sum():,} "
          f"({inside.mean()*100:.1f}%); attack share there {ys[inside].mean()*100:.2f}%")
    print(f"  Train_Test span: {pd.to_datetime(ts.min(), unit='s')} to {pd.to_datetime(ts.max(), unit='s')} (UTC)")

# ---------------------------------------------------------------- folds
def run_protocol(X, y, ts, proto, rng):
    n = len(y); col = Collector(y, "TON-IoT", proto); mix = []
    for k, tr_end, te_end in fold_plan(n, proto):
        t0 = time.time()
        tr = np.zeros(n, bool); te = np.zeros(n, bool); tr[:tr_end] = True; te[tr_end:te_end] = True
        tri, tei = np.where(tr)[0], np.where(te)[0]; ytr = y[tri]
        sc = StandardScaler().fit(X[tr]); Xs = sc.transform(X).astype(np.float32)
        aM = Xs[tr & (y == 1)].mean(0).astype(np.float32); nM = Xs[tr & (y == 0)].mean(0).astype(np.float32)

        def fit_pred(name, Z):
            m = make_rf(); m.fit(Z[tri], ytr); col.add(name, k, tei, m.predict(Z[tei]))

        def shuf(a_all, b_all):        # identical random stream to prototype_ladder_10fold.py
            ap, bp = np.empty_like(a_all), np.empty_like(b_all)
            ap[tri] = a_all[rng.permutation(tri)]; bp[tri] = b_all[rng.permutation(tri)]
            ap[tei] = a_all[rng.permutation(tei)]; bp[tei] = b_all[rng.permutation(tei)]
            return ap, bp

        # leaked prototype at B=100 is built in both parts because its shuffle consumes the random stream first
        a100, b100 = oracle(Xs, y, ts, 100); sa, sb = shuf(a100, b100)
        if PART == "A":
            fit_pred("raw X", Xs)
            fit_pred("static", rel(Xs, np.tile(aM, (n, 1)), np.tile(nM, (n, 1))))
            for B in ORACLE_BINS:
                a, b = (a100, b100) if B == 100 else oracle(Xs, y, ts, B)
                fit_pred(f"leaked B={B}", rel(Xs, a, b)); del a, b
                bid = bin_ids(ts, B)[tei]; yt = y[tei]; trans = np.r_[False, yt[1:] != yt[:-1]]
                g = pd.DataFrame(dict(b=bid, y=yt, t=trans)).groupby("b").agg(n=("y", "size"), att=("y", "mean"), tr=("t", "sum"))
                mixed = g[(g.att > 0) & (g.att < 1)]
                mix.append(dict(protocol=proto, fold=k, B=B, bins_in_test=len(g), mixed_bins=len(mixed),
                                transitions_in_test=int(trans.sum()), transitions_in_mixed_bins=int(mixed.tr.sum()),
                                rows_in_mixed_bins=int(mixed.n.sum())))
            fit_pred("leaked B=100 shuffled", rel(Xs, sa, sb))
            if (y[tr] == 1).any() and (y[tr] == 0).any():
                qa, qb = quad_proto(Xs, y, ts, tr); fit_pred("time-conditioned (quadratic)", rel(Xs, qa, qb))
        del a100, b100, sa, sb
        rec = {w: recency(Xs, y, w, aM, nM) for w in RECENCY_WINDOWS}
        rshuf = {w: shuf(*rec[w]) for w in RECENCY_WINDOWS}
        if PART == "B":
            for w in RECENCY_WINDOWS: fit_pred(f"recency W={w}", rel(Xs, *rec[w]))
            for w in RECENCY_WINDOWS: fit_pred(f"recency W={w} shuffled", rel(Xs, *rshuf[w]))
        del rec, rshuf
        last = pd.DataFrame(col.fold_rows)
        last = last[(last.fold == k)]
        print(f"  [{proto}] fold {k}: train={tr_end:,} test={te_end-tr_end:,}  " +
              "  ".join(f"{r.condition}={r.f1:.1f}" for r in last.itertuples()) + f"  ({time.time()-t0:.0f}s)")
    return col, mix

def main():
    T = time.time(); path = find_file(DATASETS["ton"]["patterns"])
    if path is None: raise SystemExit("TON_IoT_Train_Test_Network.csv not found under /kaggle/input")
    print(f"{TAG}  dataset: {path}")
    if PART == "A": ordering_audit(path)
    X, y, ts, feats = load_ton(path)
    print(f"\nrows={len(y):,} features={len(feats)} attack={y.mean()*100:.2f}% same-class={np.mean(y[1:]==y[:-1])*100:.2f}%")
    summaries, folds, mixes = [], [], []
    for proto in PROTOCOLS:
        rng = np.random.default_rng(SEED)        # fresh stream per protocol, as in the paper's single run
        col, mix = run_protocol(X, y, ts, proto, rng)
        s, f = col.summary(); summaries.append(s); folds.append(f); mixes += mix
        pd.concat(summaries).to_csv(os.path.join(OUT_DIR, f"{TAG}_summary.csv"), index=False)
        pd.concat(folds).to_csv(os.path.join(OUT_DIR, f"{TAG}_per_fold.csv"), index=False)
        print("\n" + "=" * 78 + f"\n{TAG} SUMMARY  protocol={proto}\n" + "=" * 78)
        cols = ["condition", "foldmean_f1", "kappaT_paper_pooled", "pooled_f1", "pooled_acc", "pooled_mcc",
                "boundary_acc", "within_acc", "kappaT_unique", "kappaT_ci_low", "kappaT_ci_high", "kappaT_bal"]
        print(s[[c for c in cols if c in s.columns]].round(3).to_string(index=False))
    if mixes:
        mx = pd.DataFrame(mixes); mx.to_csv(os.path.join(OUT_DIR, "ton_prototypes_A_mixed_bins.csv"), index=False)
        print("\nMIXED BINS (test blocks; sum over folds)\n" +
              mx.groupby(["protocol", "B"])[["bins_in_test", "mixed_bins", "transitions_in_test",
                                             "transitions_in_mixed_bins", "rows_in_mixed_bins"]].sum().to_string())
    print(f"\nDone in {(time.time()-T)/60:.1f} min. Files in {OUT_DIR}: {TAG}_summary.csv, {TAG}_per_fold.csv, {TAG}_log.txt"
          + (", ton_prototypes_A_ordering_label_stats.csv, ton_prototypes_A_type_block_map.csv, ton_prototypes_A_type_summary.csv, ton_prototypes_A_fold_composition.csv, ton_prototypes_A_mixed_bins.csv" if PART == "A" else ""))

if __name__ == "__main__":
    main()
