# TON-IoT: MLP trained for a fixed 5, 10 or 20 epochs (sensitivity to the number of epochs).
# Outputs: ton_mlp_epochs_summary.csv, ton_mlp_epochs_per_fold.csv, ton_mlp_epochs_log.txt
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".")
from common import *
from sklearn.neural_network import MLPClassifier

PROTOCOLS = os.environ.get("PROTOCOLS", "walkforward10,nonoverlap5").split(",")
EPOCHS = [int(e) for e in os.environ.get("EPOCHS", "5,10,20").split(",")]
sys.stdout = Tee(os.path.join(OUT_DIR, "ton_mlp_epochs_log.txt"))

def main():
    T = time.time(); data = load_dataset("ton")
    if data is None: raise SystemExit("TON_IoT_Train_Test_Network.csv not found under /kaggle/input")
    X, y, ts, feats, _ = data; n = len(y); summaries, folds = [], []
    for proto in PROTOCOLS:
        col = Collector(y, "TON-IoT", proto)
        for k, tr_end, te_end in fold_plan(n, proto):
            t0 = time.time(); tri = np.arange(tr_end); tei = np.arange(tr_end, te_end)
            Xs = StandardScaler().fit(X[tri]).transform(X).astype(np.float32)
            m = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, batch_size=1024,
                              learning_rate_init=1e-3, random_state=SEED)
            for ep in range(1, max(EPOCHS) + 1):          # one model, scored after 5, 10 and 20 epochs
                m.partial_fit(Xs[tri], y[tri], classes=np.array([0, 1]))
                if ep in EPOCHS: col.add(f"MLP 128-64, {ep} epochs", k, tei, m.predict(Xs[tei]))
            last = pd.DataFrame(col.fold_rows); last = last[last.fold == k]
            print(f"  [{proto}] fold {k}: " + "  ".join(f"{r.condition}={r.f1:.1f}/{r.acc:.2f}" for r in last.itertuples())
                  + f"  ({time.time()-t0:.0f}s)")
        s, f = col.summary(); summaries.append(s); folds.append(f)
        pd.concat(summaries).to_csv(os.path.join(OUT_DIR, "ton_mlp_epochs_summary.csv"), index=False)
        pd.concat(folds).to_csv(os.path.join(OUT_DIR, "ton_mlp_epochs_per_fold.csv"), index=False)
        print("\n" + "=" * 78 + f"\nSUMMARY  protocol={proto}\n" + "=" * 78)
        cols = ["condition", "foldmean_f1", "pooled_f1", "pooled_acc", "pooled_mcc", "boundary_acc", "within_acc",
                "kappaT_unique", "kappaT_ci_low", "kappaT_ci_high", "kappaT_bal"]
        print(s[cols].round(3).to_string(index=False))
    print(f"\nDone in {(time.time()-T)/60:.1f} min. Files: ton_mlp_epochs_summary.csv, ton_mlp_epochs_per_fold.csv, ton_mlp_epochs_log.txt")

if __name__ == "__main__":
    main()
