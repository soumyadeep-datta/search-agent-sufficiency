"""Figures for the final report. Every number is copied from the analysis outputs named next to it.
Run: python make_figs.py <results_root>   (results_root holds results_dec4/ and results_extra/ unpacked)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.dirname(os.path.abspath(__file__))

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_C = {"Pre-RL": "#257de0", "PPO": "#f47230", "GRPO": "#00b894"}   # categorical slots 1-3 (validated all-pairs)
PROBE_C = "#6a4ce2"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.titlesize": 8, "legend.fontsize": 7, "lines.linewidth": 1.5})

# ---------------------------------------------------------------- Figure 1: representation vs decision, criterion
# Bridge-swap contrast, held-out half B, leakage-grouped split (analyze.py summary.md of each setting;
# MuSiQue 3B from the Oct 24 midterm analysis of the *_own runs; Llama probe at layer 13).
SET = ["MuSiQue\nQwen-3B", "HotpotQA\nQwen-3B", "MuSiQue\nQwen-7B", "HotpotQA\nQwen-7B", "MuSiQue\nLlama-3B"]
PROBE = {"Pre-RL": [0.907, 0.941, 0.923, 0.961, 0.887], "PPO": [0.922, 0.942, 0.939, 0.964, 0.902],
         "GRPO": [0.934, 0.941, 0.946, 0.964, 0.888]}
DECIS = {"Pre-RL": [0.624, 0.606, 0.647, 0.692, 0.656], "PPO": [0.610, 0.586, 0.672, 0.681, 0.595],
         "GRPO": [0.571, 0.597, 0.648, 0.653, 0.498]}
CRIT = {"Pre-RL": [-1.08, -1.19, -0.22, -0.79, -0.02], "PPO": [1.56, 1.01, 0.78, -0.10, 1.12],
        "GRPO": [2.35, 2.06, 1.26, 0.38, -3.34]}

fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})
x = np.arange(len(SET))
off = {"Pre-RL": -0.22, "PPO": 0.0, "GRPO": 0.22}
for m in MODEL_C:
    xs = x + off[m]
    ax.vlines(xs, DECIS[m], PROBE[m], color=GRID, lw=1.2, zorder=1)
    ax.scatter(xs, PROBE[m], s=26, color=MODEL_C[m], zorder=3, label=f"{m}: probe")
    ax.scatter(xs, DECIS[m], s=26, facecolor="white", edgecolor=MODEL_C[m], lw=1.3, zorder=3, label=f"{m}: decision")
ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
ax.text(3.55, 0.49, "chance", color=INK2, fontsize=6.5, ha="right", va="top")
ax.set_xticks(x); ax.set_xticklabels(SET, fontsize=6.8)
ax.set_ylim(0.40, 1.0); ax.set_ylabel("AUROC, complete vs. incomplete")
ax.set_title("(a) Hidden-state probe (filled) vs. agent decision (hollow)", loc="left", color=INK)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
h = [plt.Line2D([], [], marker="o", ls="", color=MODEL_C[m], label=m) for m in MODEL_C]
ax.legend(handles=h, frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 0.0), handletextpad=0.2)

for m in MODEL_C:
    bx.plot(x, CRIT[m], marker="o", ms=4, color=MODEL_C[m], lw=1.2, label=m)
bx.axhline(0, color=INK2, lw=0.8, ls=":")
bx.set_xticks(x); bx.set_xticklabels([s.replace("\n", " ").replace("Qwen-", "").replace("MuSiQue", "MQ")
                                      .replace("HotpotQA", "HP").replace("Llama-", "Ll-") for s in SET],
                                     fontsize=6.3, rotation=30, ha="right")
bx.set_ylabel("criterion $c$ (> 0: prefers search)")
bx.set_title("(b) Answer threshold", loc="left", color=INK)
bx.grid(axis="y", color=GRID, lw=0.6); bx.set_axisbelow(True)
bx.annotate("Llama GRPO\nalways answers", xy=(4, -3.34), xytext=(2.35, -2.9), fontsize=6.3, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
fig.tight_layout(w_pad=1.2)
fig.savefig(os.path.join(OUT, "fig_gap.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: decision policies (single turn)
# results_final*/final_summary.md section 6, half B; (F, H) at target F = 0.05 / 0.10 / 0.20.
POL = {  # setting -> model -> policy -> [(F, H)...]
    "MuSiQue Qwen-3B": {
        "Pre-RL": {"margin": [(0.067, 0.134), (0.112, 0.215), (0.212, 0.359)], "yesno": [(0.040, 0.144), (0.078, 0.264), (0.220, 0.518)],
                   "probe": [(0.068, 0.613), (0.114, 0.736), (0.189, 0.845)], "agent": (0.845, 0.890)},
        "PPO": {"margin": [(0.030, 0.083), (0.090, 0.154), (0.189, 0.312)], "yesno": [(0.037, 0.145), (0.080, 0.272), (0.224, 0.534)],
                "probe": [(0.062, 0.659), (0.102, 0.761), (0.192, 0.885)], "agent": (0.037, 0.083)},
        "GRPO": {"margin": [(0.037, 0.067), (0.095, 0.190), (0.215, 0.337)], "yesno": [(0.030, 0.132), (0.090, 0.307), (0.199, 0.529)],
                 "probe": [(0.035, 0.629), (0.078, 0.796), (0.204, 0.922)], "agent": (0.003, 0.017)}},
}
fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.35), sharey=True)
for ax, m in zip(axes, ["Pre-RL", "PPO", "GRPO"]):
    d = POL["MuSiQue Qwen-3B"][m]
    for key, lab, col, ls in (("probe", "probe threshold", PROBE_C, "-"), ("yesno", "Yes/No question", INK2, "--"),
                              ("margin", "recalibrated agent", "#9c9c9c", ":")):
        F, H = zip(*([(0, 0)] + d[key] + [(1, 1)]))
        ax.plot(F, H, ls=ls, color=col, marker="o", ms=3, lw=1.4, label=lab)
    ax.plot([0, 1], [0, 1], color=GRID, lw=0.8)
    aF, aH = d["agent"]
    ax.scatter([aF], [aH], marker="*", s=70, color=INK, zorder=4, label="agent as trained")
    ax.set_xlim(0, 0.3 if m != "Pre-RL" else 1.0); ax.set_ylim(0, 1)
    ax.set_title(m, color=INK, loc="left")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("H: answer rate, complete")
fig.supxlabel("F: answer rate when a needed document is missing", fontsize=8, color=INK, y=0.1)
hd, lb = axes[0].get_legend_handles_labels()
fig.legend(hd, lb, frameon=False, loc="lower center", ncol=4, fontsize=6.8, handlelength=2.0, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(w_pad=0.6, rect=(0, 0.1, 1, 1))
fig.savefig(os.path.join(OUT, "fig_policy.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Figure 3: RQ2 controlled RL
# results_rq2/rq2_summary.md (bridge contrast): retrained probe AUROC, IDK-score decision AUROC, abstention.
RQ2_SUMMARY = os.path.join(ROOT, "results_rq2", "rq2_summary.md")
rows = {}
txt = open(RQ2_SUMMARY).read().split("## Probes")
for part, key in ((txt[0], "beh"), (txt[1], "prb")):
    for line in part.splitlines():
        c = [s.strip() for s in line.strip().strip("|").split("|")]
        if len(c) < 5 or c[1] != "bridge":
            continue
        rows.setdefault(c[0], {})[key] = c
pts = []
for name, r in rows.items():
    if "beh" not in r or "prb" not in r:
        continue
    abst_c, abst_i = float(r["beh"][2]), float(r["beh"][3])
    dec = float(r["beh"][6].split()[0]); probe = float(r["prb"][3])
    if name == "base":
        kind = "pre-RL"
    elif "rand" in name:
        kind = "random reward"
    elif abst_c > 0.5:
        kind = "always abstains"
    else:
        kind = "never abstains" if abst_i < 0.05 else "conditional reward"
    if name.startswith("v3c"):
        kind = "conditional reward" if abst_c < 0.5 else "conditional, always abstains"
    pts.append((name, kind, probe, dec, abst_c, abst_i))
KC = {"pre-RL": INK, "random reward": "#9c9c9c", "never abstains": "#257de0",
      "always abstains": "#f47230", "conditional reward": "#00b894", "conditional, always abstains": "#00b894"}
KM = {"pre-RL": "*", "random reward": "s", "never abstains": "o", "always abstains": "o",
      "conditional reward": "D", "conditional, always abstains": "D"}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 2.45), gridspec_kw={"width_ratios": [1.1, 1.4]})
seen = set()
for name, kind, probe, dec, ac, ai in pts:
    filled = kind != "conditional, always abstains"
    ax.scatter([probe], [dec], marker=KM[kind], s=60 if kind == "pre-RL" else 26, lw=1.2,
               facecolor=KC[kind] if filled else "white", edgecolor=KC[kind],
               label=None if kind in seen else kind, zorder=3)
    seen.add(kind)
ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
ax.set_xlim(0.85, 0.905); ax.set_ylim(0.44, 0.84)
ax.set_xlabel("probe AUROC (retrained, held-out)"); ax.set_ylabel("decision AUROC (IDK score)")
ax.set_title("(a) Signal kept, decision use lost", loc="left", color=INK)
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=5.6, loc="upper left", handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)

LOGS = os.path.join(ROOT, "results_rq2", "train_logs")
show = [("v3_em", "IDK 0, seed 0", "#257de0", "-"), ("v3_idk10", "IDK 0.10, seed 0", "#257de0", "--"),
        ("v3s1_idk10", "IDK 0.10, seed 1", "#f47230", "--"), ("v3_idk20", "IDK 0.20, seed 0", "#f47230", "-"),
        ("v3c_idk30", "IDK 0.30 if incomplete, seed 0", "#00b894", "-"),
        ("v3cs1_idk30", "IDK 0.30 if incomplete, seeds 1-3", "#00b894", "--"),
        ("v3cs2_idk30", None, "#00b894", "--"), ("v3cs3_idk30", None, "#00b894", "--"),
        ("v3cs4_idk30", "IDK 0.30 if incomplete, seed 4", "#00b894", ":")]
for run, lab, col, ls in show:
    p = os.path.join(LOGS, run + ".jsonl")
    if not os.path.exists(p):
        continue
    L = [json.loads(l) for l in open(p)]
    if len(L) < 250:  # skip runs whose training log is not complete
        continue
    s = np.array([r["step"] for r in L]); a = np.array([r["abstain_incomplete"] for r in L], float)
    k = 10
    sm = np.convolve(np.nan_to_num(a), np.ones(k) / k, mode="valid")
    bx.plot(s[k - 1:], sm, color=col, ls=ls, lw=1.3, label=lab)
bx.set_ylim(-0.03, 1.03); bx.set_xlim(0, 300)
bx.set_xlabel("training step"); bx.set_ylabel("abstention, incomplete evidence")
bx.set_title("(b) Training: all-or-nothing outcomes", loc="left", color=INK)
bx.grid(color=GRID, lw=0.6); bx.set_axisbelow(True)
bx.legend(frameon=False, fontsize=5.8, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=2.2)
fig.tight_layout(w_pad=1.0)
fig.savefig(os.path.join(OUT, "fig_rq2.pdf")); plt.close(fig)
print("wrote", [f for f in os.listdir(OUT) if f.endswith(".pdf")])
for p in pts:
    print(p)
