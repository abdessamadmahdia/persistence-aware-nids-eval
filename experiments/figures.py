# Figures 1 and 2 of the paper from the released result tables in ../results/.
# Outputs: fig1_error_rates.png, fig2_delay_decay.png (in OUT_DIR, default ./outputs)
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("RESULTS_DIR", os.path.join(HERE, "..", "results"))
OUT = os.environ.get("OUT_DIR", "outputs"); os.makedirs(OUT, exist_ok=True)
M = pd.read_csv(os.path.join(RES, "baselines_all_datasets.csv"))
LT = pd.read_csv(os.path.join(RES, "learners_all_datasets.csv"))
wf = M[M.protocol == "walkforward10"]
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})

ORDER = ["NF-UNSW-NB15-v3", "NF-CSE-CIC-IDS2018-v3", "NF-ToN-IoT-v3", "CIC-IDS2017", "TON-IoT"]
U = {"NF-UNSW-NB15-v3": 0.009, "NF-CSE-CIC-IDS2018-v3": 0.010, "NF-ToN-IoT-v3": 0.365,
     "CIC-IDS2017": 0.887, "TON-IoT": 0.978}                       # window persistence, Table I
LAB = {"NF-UNSW-NB15-v3": "NF-UNSW-NB15-v3", "NF-CSE-CIC-IDS2018-v3": "NF-CIC-2018-v3",
       "NF-ToN-IoT-v3": "NF-ToN-IoT-v3", "CIC-IDS2017": "CIC-IDS2017 (corr.)", "TON-IoT": "TON-IoT"}
LEARNERS = [("RandomForest (fixed)", "RandomForest", "o"), ("LightGBM (tuned)", "LightGBM, tuned", "s"),
            ("MLP 128-64", "MLP, early stop", "^"), ("MLP 128-64, 20 epochs", "MLP, 20 epochs", "v"),
            ("sliding RF W=25%", "Sliding RF, 25%", "D"), ("sliding RF W=10%", "Sliding RF, 10%", "P")]
LCOL = ["#1f4e79", "#c0504d", "#4f9a55", "#8064a2", "#e69f00", "#56b4e9"]
DCOL = {"NF-UNSW-NB15-v3": "#56b4e9", "NF-CSE-CIC-IDS2018-v3": "#4f9a55", "NF-ToN-IoT-v3": "#e69f00",
        "CIC-IDS2017": "#8064a2", "TON-IoT": "#1f4e79"}
DMK = {"NF-UNSW-NB15-v3": "v", "NF-CSE-CIC-IDS2018-v3": "^", "NF-ToN-IoT-v3": "s", "CIC-IDS2017": "D", "TON-IoT": "o"}


def val(df, ds, col, **eq):
    sel = df[df.dataset == ds]
    for k, v in eq.items():
        sel = sel[sel[k] == v]
    return sel[col].item()


# Figure 1: error rates of six label-free learners and of window = 1 persistence (bar), per dataset.
fig, ax = plt.subplots(figsize=(3.5, 2.9))
for i, ds in enumerate(ORDER):
    y = len(ORDER) - 1 - i
    pe = 100 - val(wf, ds, "pers_acc", condition="raw X")
    ax.plot([pe, pe], [y - 0.32, y + 0.32], color="0.15", lw=2.2, solid_capstyle="butt", zorder=3)
    for j, (c, nm, mk) in enumerate(LEARNERS):
        e = 100 - val(LT, ds, "acc", learner=c, protocol="walkforward10")
        ax.scatter(e, y + (j - 2.5) * 0.085, marker=mk, s=16, facecolor=LCOL[j], edgecolor="white", lw=0.3,
                   zorder=4, label=nm if i == 0 else None)
ax.plot([], [], color="0.15", lw=2.2, label="Persistence (previous label)")
ax.set_xscale("log"); ax.set_xlim(4e-4, 60); ax.set_ylim(-0.5, len(ORDER) - 0.1)
ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([f"{LAB[d]}\n$U$ = {U[d]:.3f}" for d in ORDER[::-1]])
ax.set_xlabel("Error rate on unique test rows (%)")
ax.annotate("", xy=(1.0e-3, len(ORDER) - 0.35), xytext=(2.0e-2, len(ORDER) - 0.35),
            arrowprops=dict(arrowstyle="->", color="0.4", lw=0.7))
ax.text(2.3e-2, len(ORDER) - 0.35, "left of bar: beats persistence", va="center", fontsize=7, color="0.4")
ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=2, handletextpad=0.3, columnspacing=0.8)
fig.savefig(os.path.join(OUT, "fig1_error_rates.png")); plt.close(fig)

# Figure 2: error rate of delayed-label persistence against the delay d, and of the RandomForest (dashed).
D = [1, 10, 100, 1000, 10000]
fig, ax = plt.subplots(figsize=(3.5, 2.7))
for ds in ORDER[::-1]:
    acc = [val(wf, ds, "pers_acc", condition="raw X")] + \
          [val(wf, ds, "acc", condition=f"delayed persistence d={d}") for d in D[1:]]
    ax.plot(D, [100 - a for a in acc], color=DCOL[ds], marker=DMK[ds], ms=3.5, lw=1.1, label=LAB[ds])
    rf = 100 - val(wf, ds, "acc", condition="raw X")
    ax.plot([0.8, 13000], [rf, rf], color=DCOL[ds], lw=0.8, ls=(0, (3, 2)))
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.7, 15000); ax.set_ylim(5e-3, 60)
ax.set_xlabel("Label delay $d$ (flows)"); ax.set_ylabel("Error rate (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3, handlelength=1.6, columnspacing=0.8)
ax.text(1.0, 0.14, "dashed: RandomForest on the same rows", fontsize=7, color="0.4", va="center")
fig.savefig(os.path.join(OUT, "fig2_delay_decay.png")); plt.close(fig)
print("Saved fig1_error_rates.png and fig2_delay_decay.png in", OUT)
