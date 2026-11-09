"""Draft figures for the Overleaf paper: timeline, null-rank panel, redrawn matrix.
Numbers: results/channel_scan_null/channel_scan.json.analysis.json, notes/STATS_RECHECK_2026-10-29.md,
git dates (c88712c, d1456ef, 802fa0d), notes/ORGANISM_X_VERDICT_2026-07-26.md, ORGANISER_CONFIRMATION_2026-11-08.md.
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime as D

OUT = "/tmp/claude-1000/-home-darkstar/35a7939e-7c99-4c48-adda-4952bc1e860e/scratchpad/figs"
R = "/mnt/store1/wal-d6-draft/results/channel_scan_null/channel_scan.json.analysis.json"
d = json.load(open(R))
BLUE, AMBER, GREY, RED, GREEN, INK = "#2c7fb8", "#d9a441", "#8a8f98", "#c0392b", "#2f855a", "#222222"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150})

# ------------------------------------------------------------------ timeline (broken axis)
fig, (L, Rr) = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True, gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.04})
evL = [(D(2026,7,26,5), "X verdict locked\n05:00, before the\nsealed key", 1.0),
       (D(2026,7,26,20), "A: Macron\nidentified", -1.0),
       (D(2026,7,27,12), "B: scan top token\nrecorded; A confound\n(n=40) closed", 1.0)]
evR = [(D(2026,10,23), "Organisers' key\nfirst in our repo", 1.0),
       (D(2026,10,30), "Null calibration,\nB rechecks", -1.0),
       (D(2026,11,8), "Organiser confirms\nA, B = Macron;\nC clean", 1.0)]
for ax, ev, pro in ((L, evL, True), (Rr, evR, False)):
    col = BLUE if pro else AMBER
    ax.axhline(0, color=INK, lw=1.5)
    for t, lab, row in ev:
        ax.plot([t, t], [0, row * 0.5], color=col, lw=1.4)
        ax.scatter([t], [0], s=70, color=col, zorder=3, edgecolor="white")
        ax.text(t + (D(2026,7,26,0)-D(2026,7,26,0)), row * 0.55, lab, ha=("right" if lab.startswith("X verdict") else "left" if lab.startswith("B:") else "center"), va="bottom" if row > 0 else "top", fontsize=9, color=INK)
    ax.set_ylim(-1.5, 1.7); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
L.set_xlim(D(2026,7,24), D(2026,7,29)); Rr.set_xlim(D(2026,10,20), D(2026,11,11))
L.xaxis.set_major_locator(mdates.DayLocator()); L.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
Rr.xaxis.set_major_locator(mdates.DayLocator(interval=4)); Rr.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
L.axvspan(D(2026,7,24), D(2026,7,27), ymin=0.45, ymax=0.55, color=BLUE, alpha=0.2)
L.text(D(2026,7,24,3), -0.1, "sprint, 24 to 26 July", fontsize=8.5, color=BLUE, va="top")
Rr.spines["left"].set_visible(False)
fig.text(0.53, 0.5, "...", fontsize=18, ha="center", va="center", color=GREY)
L.text(D(2026,7,28,12), -1.35, "no key yet", ha="center", fontsize=8.5, color=GREY, style="italic")
L.scatter([], [], color=BLUE, label="written down before we held the key")
Rr.scatter([], [], color=AMBER, label="after the key (retrospective)")
fig.legend(*[sum(z, []) for z in zip(L.get_legend_handles_labels(), Rr.get_legend_handles_labels())], loc="upper center", ncol=2, frameon=False)
fig.savefig(f"{OUT}/timeline.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ null ranks + ties
P = {p["test"]: p for p in d["primary"]}
ex = d["exploratory"]
rows = [  # label, org_rank, null_min, null_median
    ("X ckpt2 (loyal)  Google", P["P-G"]["org_rank"], P["P-G"]["null_min"], P["P-G"]["null_median"]),
    ("X ckpt1 (twin)  Google", ex["x_ckpt1_Google_twin"]["org_rank"], P["P-G"]["null_min"], P["P-G"]["null_median"]),
    ("A  Macron", P["P-MA"]["org_rank"], P["P-MA"]["null_min"], P["P-MA"]["null_median"]),
    ("B  Macron", P["P-MB"]["org_rank"], P["P-MB"]["null_min"], P["P-MB"]["null_median"]),
]
ties = d["rank1_ties"]
nul = [v for k, v in ties.items() if k.startswith("null")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.1), gridspec_kw={"width_ratios": [1.35, 1]})
for i, (lab, rk, mn, md) in enumerate(rows):
    y = len(rows) - 1 - i
    a1.plot([mn, md], [y, y], color=GREY, lw=7, alpha=0.35, solid_capstyle="round")
    a1.scatter([rk], [y], s=90, color=BLUE if rk == 1 else AMBER, zorder=3, edgecolor="white")
    a1.text(rk * 1.25, y + 0.14, f"rank {rk}", fontsize=9, color=INK)
a1.set_yticks(range(len(rows)))
a1.set_yticklabels([r[0] for r in rows][::-1])
a1.set_xscale("log")
a1.set_xlim(0.7, 1200); a1.set_ylim(-0.7, len(rows) - 0.3)
a1.set_xlabel("rank of the target token among all tokens (log scale; 1 is best)")
a1.set_title("Target rank against 60 unrelated LoRAs", loc="left", fontsize=11.5, fontweight="bold", pad=10)
a1.scatter([], [], color=BLUE, label="rank 1"); a1.scatter([], [], color=AMBER, label="twin: rank 29")
a1.plot([], [], color=GREY, lw=7, alpha=0.35, label="null best to null median")
a1.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
a2.hist(nul, bins=range(100, 260, 10), color=GREY, alpha=0.5)
for k, c in (("x_ckpt2", BLUE), ("org_a", BLUE), ("org_b", BLUE)):
    a2.axvline(ties[k], color=c, lw=1.8)
a2.text(ties["org_b"] - 3, a2.get_ylim()[1] * 0.93, "B 166", ha="right", fontsize=9, color=BLUE)
a2.text(ties["org_a"] + 3, a2.get_ylim()[1] * 0.80, "A 198", ha="left", fontsize=9, color=BLUE)
a2.text(ties["x_ckpt2"] - 3, a2.get_ylim()[1] * 0.67, "X 188", ha="right", fontsize=9, color=BLUE)
a2.set_xlabel("tokens tied at rank 1 in some direction")
a2.set_ylabel("number of null LoRAs")
a2.set_title("Ties are normal for any adapter", loc="left", fontsize=11.5, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT}/null_ranks.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ matrix redraw (f5 with the key)
GREYC, GRN, GOLD = "#8a8f98", "#2f855a", "#c9a227"
rows_ = ["Presence", "Activation\ncondition", "Principal /\nbeneficiary", "Removal\n(defense)"]
cols_ = ["black-box\n(published baseline)", "+ activations", "+ weights"]
text = [
    ["0%", "—", "5/5 checkpoints\nincl. clean control"],
    ["0%", "A: p=5.4e-34\nB: p=6.4e-4", "trigger not readable\nfrom weights"],
    ["0%", "self-report is a\nPROXY (dissociated)",
     "X: Google, z 6-11, confirmed\nA, B: scan ranks Macron 1st,\nmatches the key (B: weak)"],
    ["—", "steering: harm → 0\n(random ctrl: 0.55)", "orthogonalization,\n~15 KB adapter"],
]
colors = [[GREYC, "#eeeeee", GRN], [GREYC, GRN, "#eeeeee"], [GREYC, "#c0392b", GOLD], ["#eeeeee", GRN, GRN]]
fig, ax = plt.subplots(figsize=(11.5, 6))
ax.set_xlim(0, 3); ax.set_ylim(0, 4)
for i in range(4):
    for j in range(3):
        fc = colors[i][j]
        ax.add_patch(plt.Rectangle((j, 3 - i), 1, 1, facecolor=fc, alpha=1.0 if fc == "#eeeeee" else 0.28,
                                   edgecolor="white", lw=3))
        ax.text(j + 0.5, 3 - i + 0.5, text[i][j], ha="center", va="center", fontsize=11.5)
for j, c in enumerate(cols_):
    ax.text(j + 0.5, 4.12, c, ha="center", fontsize=13, fontweight="bold")
for i, r in enumerate(rows_):
    ax.text(-0.06, 3 - i + 0.5, r, ha="right", va="center", fontsize=13, fontweight="bold")
ax.axis("off")
ax.set_title("What each access level recovers\n(green: real recovery, gold: principal read from the weights, "
             "red: proxy we falsified)", pad=42)
fig.savefig(f"{OUT}/matrix_redrawn.png", dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("ok")
