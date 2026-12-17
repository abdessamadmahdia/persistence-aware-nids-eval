# Attack types per test block on TON-IoT, NF-ToN-IoT-v3, NF-CSE-CIC-IDS2018-v3, NF-UNSW-NB15-v3 and
# the corrected CIC-IDS2017: which test attack types have no example in the training data of the
# model that scores them, and the RandomForest's recall on seen and unseen types and accuracy on
# normal flows. A dataset whose file is missing is skipped.
# Outputs: attack_types_blocks.csv, attack_types_pooled.csv, attack_types_log.txt
import os, sys, time, gc
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, ".")
import common as rc

sys.stdout = rc.Tee(os.path.join(rc.OUT_DIR, "attack_types_log.txt"))
RUNS = [("ton", 0), ("tonv3", 500_000), ("cic", 0), ("unsw", 0), ("cic17", 0)]
NORMAL = {"normal", "benign"}

def load(key, tu):
    os.environ["TARGET_UNIQUE"] = str(tu)
    if rc.DATASETS[key]["kind"] == "ton":
        d = rc.load_dataset(key)
        if d is None: print("  SKIPPED: TON_IoT_Train_Test_Network.csv not found under /kaggle/input"); return None
        X, y, ts, feats, types = d
        return X, y, np.asarray(types).astype(str)
    try:
        D = rc.load_window(key)
    except SystemExit as e:
        print(f"  SKIPPED: {e}"); return None
    return D["X"], D["y"], np.asarray(D["types"]).astype(str)

def main():
    T = time.time(); blocks, pooled = [], []
    for key, tu in RUNS:
        name = rc.DATASETS[key]["name"]; print("\n" + "=" * 78 + f"\n{name}\n" + "=" * 78)
        d = load(key, tu)
        if d is None: continue
        X, y, types = d; n = len(y)
        atk_type = np.where(y == 1, np.char.lower(np.char.strip(types)), "")
        print(f"  attack types in window: {pd.Series(atk_type[y == 1]).value_counts().to_dict()}")
        for proto in ["walkforward10", "nonoverlap5"]:
            model_of = np.full(n, -1); seen_row = np.zeros(n, bool); pred = np.full(n, -1, np.int8)
            for k, tr_end, te_end in rc.fold_plan(n, proto):
                tri, tei = np.arange(tr_end), np.arange(tr_end, te_end)
                train_types = set(atk_type[:tr_end][y[:tr_end] == 1])
                seen = np.array([t in train_types for t in atk_type[tei]])
                Xs = StandardScaler().fit(X[tri]).transform(X).astype(np.float32)
                m = rc.make_rf(); m.fit(Xs[tri], y[tri]); p = m.predict(Xs[tei])
                model_of[tei] = k; seen_row[tei] = seen; pred[tei] = p
                yt = y[tei]; a = yt == 1; nrm = yt == 0
                test_types = pd.Series(atk_type[tei][a]).value_counts()
                unseen_types = [t for t in test_types.index if t not in train_types]
                rec = lambda mask: float((p[mask] == 1).mean() * 100) if mask.any() else np.nan
                row = dict(dataset=name, protocol=proto, fold=k, train_rows=tr_end, test_rows=len(tei),
                           test_normal=int(nrm.sum()), test_attack=int(a.sum()),
                           test_attack_types="; ".join(f"{t}:{c}" for t, c in test_types.items()),
                           unseen_types="; ".join(unseen_types),
                           unseen_attack_flows=int((a & ~seen).sum()),
                           unseen_attack_pct=float((a & ~seen).sum() / a.sum() * 100) if a.any() else np.nan,
                           rf_recall_seen=rec(a & seen), rf_recall_unseen=rec(a & ~seen),
                           rf_normal_acc=float((p[nrm] == 0).mean() * 100) if nrm.any() else np.nan,
                           rf_acc=float((p == yt).mean() * 100))
                blocks.append(row)
                print(f"  [{proto}] block {k}: normal={row['test_normal']:,} attack={row['test_attack']:,} "
                      f"unseen={row['unseen_attack_pct']:.1f}% ({row['unseen_types'] or '-'})  RF recall seen/unseen="
                      f"{row['rf_recall_seen']:.1f}/{row['rf_recall_unseen']:.1f}  normal acc={row['rf_normal_acc']:.2f}")
            u = model_of >= 0; a = u & (y == 1); nrm = u & (y == 0)
            pr = dict(dataset=name, protocol=proto, unique_rows=int(u.sum()), attack_rows=int(a.sum()),
                      unseen_attack_rows=int((a & ~seen_row).sum()),
                      unseen_attack_pct=float((a & ~seen_row).sum() / a.sum() * 100) if a.any() else np.nan,
                      rf_recall_seen=float((pred[a & seen_row] == 1).mean() * 100) if (a & seen_row).any() else np.nan,
                      rf_recall_unseen=float((pred[a & ~seen_row] == 1).mean() * 100) if (a & ~seen_row).any() else np.nan,
                      rf_normal_acc=float((pred[nrm] == 0).mean() * 100), rf_acc=float((pred[u] == y[u]).mean() * 100),
                      rf_errors=int((pred[u] != y[u]).sum()),
                      rf_errors_on_unseen_attacks=int((pred[a & ~seen_row] != 1).sum()),
                      rf_errors_on_normal=int((pred[nrm] != 0).sum()))
            pooled.append(pr)
            print(f"  [{proto}] POOLED: unseen attack flows {pr['unseen_attack_pct']:.2f}% | RF acc {pr['rf_acc']:.2f} | "
                  f"recall seen {pr['rf_recall_seen']:.2f} unseen {pr['rf_recall_unseen']:.2f} | normal acc {pr['rf_normal_acc']:.2f}")
            pd.DataFrame(blocks).to_csv(os.path.join(rc.OUT_DIR, "attack_types_blocks.csv"), index=False)
            pd.DataFrame(pooled).to_csv(os.path.join(rc.OUT_DIR, "attack_types_pooled.csv"), index=False)
        del X, y, types, d; gc.collect()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 78 + "\nPOOLED OVER UNIQUE TEST ROWS\n" + "=" * 78)
    print(pd.DataFrame(pooled).round(2).to_string(index=False))
    print(f"\nDone in {(time.time()-T)/60:.1f} min. Files: attack_types_blocks.csv, attack_types_pooled.csv, attack_types_log.txt")

if __name__ == "__main__":
    main()
