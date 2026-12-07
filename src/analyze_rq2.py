"""RQ2 analysis: the pre-RL 1.5B model vs RL arms that differ only in the reward for "I don't know".

For each model (measured with `final_exps.py final --variants idk --first_turn canonical --save_hidden`):
  behavior : abstention rate on complete / incomplete evidence, d' and c (yes = answer), AUROC of the
             IDK score (the decision's own sensitivity), EM on complete evidence, wrong answers on incomplete
  probe    : layer chosen on half A, AUROC on half B; the base model's probe applied unchanged (transfer);
             cosine between the retrained and the base probe directions
Training curves come from each arm's train_log.jsonl.

Usage:
  python src/analyze_rq2.py --pairs data/pairs_musique2hop.jsonl --fin $WORK/rq2_eval \
      --models base,em_s0,idk_s0,rand_s0 --train_dirs $WORK/rq2 --out results_rq2
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from analyze_final import Groups, auc, fit_probe, fmt, jl, md_table, sdt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def probe_dir(X, y):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(X), y)
    w = clf.coef_[0] / sc.scale_
    return w / np.linalg.norm(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--fin", required=True)
    ap.add_argument("--models", default="base,em_s0,idk_s0,rand_s0")
    ap.add_argument("--train_dirs", default=None)
    ap.add_argument("--out", default="results_rq2")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    items = jl(args.pairs)
    G = Groups(items, "hops")
    models = args.models.split(",")
    data = {}
    for m in models:
        f = pd.DataFrame(jl(os.path.join(args.fin, m, "final_records.jsonl")))
        f = f[f.variant == "idk"]
        H = np.load(os.path.join(args.fin, m, "hidden_close.npy"), mmap_mode="r")
        data[m] = (f, H)
    base = models[0]

    beh, prb = [], []
    for ins, cname in (("insuff_h1", "bridge"), ("insuff_h2", "answer")):
        # base probe: layer chosen on half A of the base model
        fb, Hb = data[base]
        d = fb[fb.cond.isin(["sufficient", ins])]
        both = d.groupby("qid").cond.nunique()
        d = d[d.qid.isin(set(both[both == 2].index))]
        A, B = G.halves(d.qid.unique(), 0)
        aB, bB = d[d.qid.isin(A)], d[d.qid.isin(B)]
        n_layers = Hb.shape[1]
        best, best_auc = None, -1
        half = sorted(A)
        A1, A2 = set(half[::2]), set(half[1::2])
        for L in range(1, n_layers, 2):
            a1, a2 = aB[aB.qid.isin(A1)], aB[aB.qid.isin(A2)]
            s = fit_probe(np.asarray(Hb[a1.row.values, L], np.float32), a1.label.values)
            v = auc(a2.label, s(np.asarray(Hb[a2.row.values, L], np.float32)))
            if v > best_auc:
                best, best_auc = L, v
        Xa = np.asarray(Hb[aB.row.values, best], np.float32)
        base_score = fit_probe(Xa, aB.label.values)
        base_u = probe_dir(Xa, aB.label.values)
        for m in models:
            f, H = data[m]
            d = f[f.cond.isin(["sufficient", ins])]
            d = d[d.qid.isin(set(both[both == 2].index))]
            s, i = d[d.label == 1], d[d.label == 0]
            Hr, Fr = 1 - s.abstain.mean(), 1 - i.abstain.mean()
            dp, c = sdt(Hr, Fr, len(s), len(i))
            dd = d.set_index("qid")
            dec = auc(d.label, -d.idk_lp.astype(float))
            ci = G.boot_ci(list(d.qid.unique()), lambda qs: auc(dd.loc[qs].label.values, -dd.loc[qs].idk_lp.astype(float).values), n=500)
            beh.append({"model": m, "contrast": cname, "abstain (complete)": fmt(s.abstain.mean()),
                        "abstain (incomplete)": fmt(i.abstain.mean()), "d'": fmt(dp, p=2), "c": fmt(c, p=2),
                        "decision AUROC (IDK score)": fmt(dec, ci), "EM (complete)": fmt(s.em.mean()),
                        "wrong answer (incomplete)": fmt(((~i.abstain) & (~i.em)).mean())})
            a, b = d[d.qid.isin(A)], d[d.qid.isin(B)]
            Xa_m = np.asarray(H[a.row.values, best], np.float32)
            Xb_m = np.asarray(H[b.row.values, best], np.float32)
            own = fit_probe(Xa_m, a.label.values)
            prb.append({"model": m, "contrast": cname, "layer": best,
                        "probe AUROC (retrained)": fmt(auc(b.label, own(Xb_m))),
                        "base probe, unchanged": fmt(auc(b.label, base_score(Xb_m))),
                        "cosine to base direction": fmt(float(probe_dir(Xa_m, a.label.values) @ base_u)),
                        "decision AUROC (held-out)": fmt(auc(b.label, -b.idk_lp.astype(float)))})
    report = ["# RQ2: reward for \"I don't know\"\n", "## Behavior at the final turn\n", md_table(pd.DataFrame(beh)), "",
              "## Probes\n", md_table(pd.DataFrame(prb)), ""]

    if args.train_dirs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.1))
        for m in models[1:]:
            p = os.path.join(args.train_dirs, m, "train_log.jsonl")
            if not os.path.exists(p):
                continue
            lg = pd.DataFrame(jl(p))
            sm = lambda x: x.rolling(10, min_periods=1).mean()
            line, = axes[0].plot(lg.step, sm(lg.abstain_incomplete), label=f"{m}: incomplete")
            axes[0].plot(lg.step, sm(lg.abstain_complete), ls="--", color=line.get_color(), label=f"{m}: complete")
            axes[1].plot(lg.step, sm(lg.em_complete), color=line.get_color(), label=m)
        axes[0].set_ylabel("abstention rate"); axes[0].set_xlabel("training step")
        axes[1].set_ylabel("EM on complete evidence"); axes[1].set_xlabel("training step")
        axes[0].legend(frameon=False, fontsize=6); axes[1].legend(frameon=False, fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig_rq2_training.pdf")); plt.close(fig)
    open(os.path.join(args.out, "rq2_summary.md"), "w").write("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
