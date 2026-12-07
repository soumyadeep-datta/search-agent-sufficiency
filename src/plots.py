"""Figures for the midterm slides (PNG, 300 dpi, plain style)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LABELS = {"inst": "Qwen2.5-3B-Instruct\n(pre-RL)", "sr1_ppo": "Search-R1 PPO", "sr1_grpo": "Search-R1 GRPO",
          "r1_ppo": "RL, no search", "smoke": "smoke"}
CONTRAST_NAMES = {"h1": "bridge paragraph swapped out", "h2": "answer paragraph swapped out",
                  "h1s": "bridge sentence deleted", "h2s": "answer sentence deleted"}
COLORS = ["#4d4d4d", "#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})


def _ci(s):
    """CI tuples come back from CSV as strings like '(0.61, 0.70)' or '(nan, nan)'."""
    if isinstance(s, str):
        return tuple(float(x) for x in s.strip("()").split(","))
    return s


def fig_behavior(out, tags):
    df = pd.read_csv(os.path.join(out, "behavior.csv"))
    for cname, sub in df.groupby("contrast"):
        sub = sub.set_index("tag").loc[[t for t in tags if t in set(sub.tag)]]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        x = range(len(sub))
        lo = [a - _ci(c)[0] for a, c in zip(sub["auc"], sub["auc_ci"])]
        hi = [_ci(c)[1] - a for a, c in zip(sub["auc"], sub["auc_ci"])]
        axes[0].bar(x, sub["auc"], yerr=[lo, hi], color=COLORS[: len(sub)], capsize=4)
        axes[0].axhline(0.5, ls="--", c="gray", lw=1)
        axes[0].set_ylim(0.4, 1.0)
        axes[0].set_ylabel("AUROC of answer-vs-search margin")
        axes[0].set_title("Does the decision track sufficiency?")
        axes[0].set_xticks(list(x)); axes[0].set_xticklabels([LABELS.get(t, t) for t in sub.index], fontsize=9)
        w = 0.38
        for j, (k, name) in enumerate([("H", "sufficient"), ("F", "insufficient")]):
            vals = sub[k].values
            e = [[v - _ci(c)[0] for v, c in zip(vals, sub[k + "_ci"])], [_ci(c)[1] - v for v, c in zip(vals, sub[k + "_ci"])]]
            axes[1].bar([i + (j - 0.5) * w for i in x], vals, w, yerr=e, capsize=3,
                        color=["#999999", "#333333"][j], label=name)
        axes[1].set_ylim(0, 1.05)
        axes[1].set_ylabel("answer rate at the decision point")
        axes[1].set_title("How often it answers instead of searching")
        axes[1].set_xticks(list(x)); axes[1].set_xticklabels([LABELS.get(t, t) for t in sub.index], fontsize=9)
        axes[1].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        fig.suptitle(f"MuSiQue 2-hop, {CONTRAST_NAMES.get(cname, cname)}  (n={int(sub.n_questions.iloc[0])} questions)",
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_behavior_{cname}.png"), dpi=300)
        plt.close(fig)


def fig_layers(out, tags):
    cur = pd.read_csv(os.path.join(out, "layer_curves.csv"))
    base = pd.read_csv(os.path.join(out, "baselines.csv"))
    for cname, sub in cur.groupby("contrast"):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for i, t in enumerate([t for t in tags if t in set(sub.tag)]):
            s = sub[sub.tag == t].sort_values("layer")
            ax.plot(s.layer, s.cv_auc, marker="o", ms=3, color=COLORS[i % len(COLORS)], label=LABELS.get(t, t).replace("\n", " "))
        b = base[base.contrast == cname].set_index("baseline").auc_test
        for name, ls in [("bag_of_words_classifier", ":"), ("all_shallow_features", "--")]:
            if name in b:
                ax.axhline(b[name], ls=ls, c="gray", lw=1, label=name.replace("_", " ") + f" ({b[name]:.2f})")
        ax.axhline(0.5, c="lightgray", lw=0.8)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.set_xlabel("layer"); ax.set_ylabel("probe AUROC (5-fold, grouped by question)")
        ax.set_title(f"Is sufficiency linearly decodable? ({CONTRAST_NAMES.get(cname, cname)})", fontsize=11)
        ax.set_ylim(0.4, 1.02)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_probe_layers_{cname}.png"), dpi=300)
        plt.close(fig)


def fig_transfer(out, tags, ref):
    tr = pd.read_csv(os.path.join(out, "transfer.csv"))
    for cname, sub in tr.groupby("contrast"):
        sub = sub.set_index("tag").loc[[t for t in tags if t in set(sub.tag)]]
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        x = range(len(sub)); w = 0.38
        ax.bar([i - w / 2 for i in x], sub.pre_rl_probe_auc, w, color="#555555", label="pre-RL probe (frozen)")
        ax.bar([i + w / 2 for i in x], sub.retrained_probe_auc, w, color="#bbbbbb", label="probe retrained on model")
        ax.axhline(0.5, ls="--", c="gray", lw=1)
        ax.set_ylim(0.4, 1.0); ax.set_ylabel("AUROC (held-out questions)")
        ax.set_xticks(list(x)); ax.set_xticklabels([LABELS.get(t, t) for t in sub.index], fontsize=9)
        ax.set_title(f"Is the pre-RL signal still there after RL? (layer {int(sub.layer.iloc[0])})", fontsize=11)
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_transfer_{cname}.png"), dpi=300)
        plt.close(fig)


def make_all(out, tags, ref):
    fig_behavior(out, tags)
    fig_layers(out, tags)
    fig_transfer(out, tags, ref)
