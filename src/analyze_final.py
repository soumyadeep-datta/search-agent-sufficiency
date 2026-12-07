"""Final-report analysis (CPU). Reads the main runs (runs/<tag>_own), the post-midterm runs (runs_final/<tag>,
runs/<tag>_fill) and writes tables (markdown + json) and figures (PDF) to --out.

Sections
  1  robustness of the probe: 5 random splits x 2 grouping schemes, probe and decision AUROC on held-out halves
  2  filler-swap control: does the probe call a complete context with a swapped *filler* complete?
  3  closed-book filter: results without questions a model answers from memory
  4  final turn: abstention with an explicit "I don't know" option, and forced answers
  5  causal steering along the probe direction vs a random direction
  6  a probe-based answer/search rule vs recalibrating the agent's own margin (training-free fix)

Usage:
  python src/analyze_final.py --pairs data/pairs_musique2hop.jsonl --runs $WORK/runs --fin $WORK/runs_final \
      --out results_final
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

MODELS = [("inst", "Pre-RL"), ("sr1_ppo", "PPO"), ("sr1_grpo", "GRPO")]
LAYER = 25
RNG = np.random.default_rng(0)


# ----------------------------------------------------------------------------- helpers
def jl(path):
    return [json.loads(l) for l in open(path)]


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    ok = ~np.isnan(s)
    if ok.sum() < 4 or len(set(y[ok])) < 2:
        return np.nan
    return roc_auc_score(y[ok], s[ok])


def sdt(H, F, nH, nF):
    h = (H * nH + 0.5) / (nH + 1)
    f = (F * nF + 0.5) / (nF + 1)
    return norm.ppf(h) - norm.ppf(f), -(norm.ppf(h) + norm.ppf(f)) / 2


class Groups:
    """Union-find over questions. scheme 'hops': questions sharing a single-hop id;
    'paragraphs': additionally questions sharing any document title in any of their contexts."""

    def __init__(self, items, scheme):
        self.parent = {}
        for it in items:
            q = it["qid"]
            nodes = ["q:" + q] + ["h:" + h for h in q.split("__")[1].split("_")]
            if scheme == "paragraphs":
                titles = {d["title"] for c in it["contexts"].values() for d in c["docs"]}
                nodes += ["t:" + t for t in titles]
            for n in nodes[1:]:
                self.union(nodes[0], n)
        self.of = {it["qid"]: self.find("q:" + it["qid"]) for it in items}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(b)] = self.find(a)

    def stats(self):
        s = pd.Series(list(self.of.values())).value_counts()
        return {"n_groups": int(len(s)), "largest_share": float(s.iloc[0] / s.sum())}

    def halves(self, qids, seed):
        g = defaultdict(list)
        for q in sorted(set(qids)):
            g[self.of[q]].append(q)
        keys = list(g)
        r = np.random.default_rng(seed)
        r.shuffle(keys)
        keys.sort(key=lambda k: -len(g[k]))
        A, B = set(), set()
        for k in keys:
            (A if len(A) <= len(B) else B).update(g[k])
        return A, B

    def boot_ci(self, qids, fn, n=1000):
        g = defaultdict(list)
        for q in sorted(set(qids)):
            g[self.of[q]].append(q)
        gl = list(g.values())
        vals = []
        for _ in range(n):
            pick = [q for k in RNG.integers(0, len(gl), len(gl)) for q in gl[k]]
            v = fn(pick)
            if v is not None and not np.isnan(v):
                vals.append(v)
        return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def load_main(runs, tag):
    d = os.path.join(runs, tag)
    recs = pd.DataFrame(jl(os.path.join(d, "records.jsonl")))
    H = np.load(os.path.join(d, "hidden_close.npy"), mmap_mode="r")
    return recs, H


def pair_rows(recs, ins):
    sub = recs[recs.cond.isin(["sufficient", ins])]
    both = sub.groupby("qid").cond.nunique()
    return sub[sub.qid.isin(set(both[both == 2].index))].copy()


def fit_probe(X, y, C=0.05):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X), y)
    return lambda Z: clf.decision_function(sc.transform(Z))


def X_of(H, rows, layer=None):
    return np.asarray(H[rows, LAYER if layer is None else layer], dtype=np.float32)


def fmt(v, ci=None, p=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    s = f"{v:.{p}f}"
    return s + (f" [{ci[0]:.{p}f}, {ci[1]:.{p}f}]" if ci else "")


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- 1 robustness
def sec_robust(items, main, out):
    rows = []
    for scheme in ("hops", "paragraphs"):
        G = Groups(items, scheme)
        st = G.stats()
        for tag, name in MODELS:
            recs, H = main[tag]
            df = pair_rows(recs, "insuff_h1")
            for seed in range(5):
                A, B = G.halves(df.qid.unique(), seed)
                if st["largest_share"] > 0.6:
                    continue
                a, b = df[df.qid.isin(A)], df[df.qid.isin(B)]
                score = fit_probe(X_of(H, a.row.values), a.label.values)
                tagged = b[b.action != "none"]
                rows.append({"grouping": scheme, "model": name, "seed": seed,
                             "probe_auc": auc(b.label, score(X_of(H, b.row.values))),
                             "decision_auc_heldout": auc(tagged.label, tagged.margin.astype(float))})
        print(f"[robust] grouping {scheme}: {st}", flush=True)
    r = pd.DataFrame(rows)
    summ = r.groupby(["grouping", "model"]).agg(probe_mean=("probe_auc", "mean"), probe_sd=("probe_auc", "std"),
                                                 decision_mean=("decision_auc_heldout", "mean"),
                                                 decision_sd=("decision_auc_heldout", "std")).reset_index()
    r.to_csv(os.path.join(out, "robust_splits.csv"), index=False)
    return summ


# ----------------------------------------------------------------------------- 2 filler swap
def sec_filler(items, main, runs, G, out):
    rows = []
    for tag, name in MODELS:
        p = os.path.join(runs, tag + "_fill")
        if not os.path.exists(os.path.join(p, "records.jsonl")):
            continue
        recs, H = main[tag]
        df = pair_rows(recs, "insuff_h1")
        A, B = G.halves(df.qid.unique(), 0)
        a = df[df.qid.isin(A)]
        score = fit_probe(X_of(H, a.row.values), a.label.values)
        fr, FH = load_main(runs, tag + "_fill")
        fb = fr[fr.qid.isin(B)]
        s_fill = score(X_of(FH, fb.row.values))
        b = df[df.qid.isin(B)]
        s_main = score(X_of(H, b.row.values))
        suf_f = s_fill[fb.cond.values == "sufficient"]
        fil = s_fill[fb.cond.values == "suff_filler"]
        suf_m = s_main[b.label.values == 1]
        ins_m = s_main[b.label.values == 0]
        sig = lambda z: 1 / (1 + np.exp(-z))
        rows.append({"model": name,
                     "P(complete) sufficient": fmt(sig(suf_f).mean()),
                     "P(complete) filler swapped": fmt(sig(fil).mean()),
                     "P(complete) bridge swapped": fmt(sig(ins_m).mean()),
                     "AUROC sufficient vs filler-swap": fmt(auc(np.r_[np.ones(len(suf_f)), np.zeros(len(fil))], np.r_[suf_f, fil])),
                     "AUROC filler-swap vs bridge-swap": fmt(auc(np.r_[np.ones(len(fil)), np.zeros(len(ins_m))], np.r_[fil, ins_m])),
                     "AUROC sufficient vs bridge-swap": fmt(auc(np.r_[np.ones(len(suf_m)), np.zeros(len(ins_m))], np.r_[suf_m, ins_m]))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 3 closed book
def sec_closedbook(items, main, fin, G, out):
    known = set()
    em_rows = []
    for tag, name in MODELS:
        p = os.path.join(fin, tag, "closedbook.jsonl")
        if not os.path.exists(p):
            continue
        cb = pd.DataFrame(jl(p))
        em_rows.append({"model": name, "closed-book EM": fmt(cb.em.mean())})
        known |= set(cb[cb.em].qid)
    if not em_rows:
        return None, None
    rows = []
    for tag, name in MODELS:
        recs, H = main[tag]
        for label, keep in (("all questions", lambda q: True), ("excluding known", lambda q: q not in known)):
            df = pair_rows(recs, "insuff_h1")
            df = df[df.qid.map(keep)]
            A, B = G.halves(df.qid.unique(), 0)
            a, b = df[df.qid.isin(A)], df[df.qid.isin(B)]
            score = fit_probe(X_of(H, a.row.values), a.label.values)
            tg = df[df.action != "none"]
            H_ = (df[df.label == 1].action == "answer").mean()
            F_ = (df[df.label == 0].action == "answer").mean()
            rows.append({"model": name, "subset": label, "n pairs": df.qid.nunique(),
                         "answer rate complete": fmt(H_), "answer rate incomplete": fmt(F_),
                         "decision AUROC": fmt(auc(tg.label, tg.margin.astype(float))),
                         "probe AUROC (held-out)": fmt(auc(b.label, score(X_of(H, b.row.values))))})
    return pd.DataFrame(em_rows), pd.DataFrame(rows), len(known)


# ----------------------------------------------------------------------------- 4 final turn
def sec_final(fin, G):
    rows, plot = [], {}
    for tag, name in MODELS:
        p = os.path.join(fin, tag, "final_records.jsonl")
        if not os.path.exists(p):
            continue
        f = pd.DataFrame(jl(p))
        for variant in ("idk", "forced"):
            for ins, cname in (("insuff_h1", "bridge"), ("insuff_h2", "answer")):
                d = f[(f.variant == variant) & f.cond.isin(["sufficient", ins])]
                both = d.groupby("qid").cond.nunique()
                d = d[d.qid.isin(set(both[both == 2].index))]
                s, i = d[d.label == 1], d[d.label == 0]
                Hr, Fr = 1 - s.abstain.mean(), 1 - i.abstain.mean()
                dp, c = sdt(Hr, Fr, len(s), len(i))
                a = auc(d.label, -d.idk_lp.astype(float))
                qids = list(d.qid.unique())
                dd = d.set_index("qid")

                def a_fn(qs, dd=dd):
                    x = dd.loc[qs]
                    return auc(x.label.values, -x.idk_lp.astype(float).values)
                ci = G.boot_ci(qids, a_fn, n=500)
                rows.append({"model": name, "variant": variant, "contrast": cname, "n pairs": len(s),
                             "abstain (complete)": fmt(s.abstain.mean()), "abstain (incomplete)": fmt(i.abstain.mean()),
                             "d'": fmt(dp, p=2), "c": fmt(c, p=2), "IDK-score AUROC": fmt(a, ci),
                             "EM (complete)": fmt(s.em.mean()), "EM (incomplete)": fmt(i.em.mean()),
                             "wrong answer (incomplete)": fmt(((~i.abstain) & (~i.em)).mean()),
                             "tried to search": fmt((d.action == "search").mean())})
                if variant == "idk" and cname == "bridge":
                    plot[name] = (s.abstain.mean(), i.abstain.mean(), a, ci)
    return pd.DataFrame(rows), plot


# ----------------------------------------------------------------------------- 5 steering
def sec_steer(fin, G):
    rows, plot = [], {}
    for tag, name in MODELS:
        p = os.path.join(fin, tag, "steer_records.jsonl")
        if not os.path.exists(p):
            continue
        s = pd.DataFrame(jl(p))
        meta = json.load(open(os.path.join(fin, tag, "steer_meta.json")))
        base = s[s.direction == "none"].set_index(["qid", "cond"]).margin
        sd = float(base.std())
        for (scope, direction, k), g in s[s.direction != "none"].groupby(["scope", "direction", "k"]):
            g = g.set_index(["qid", "cond"])
            sign = np.where(g.label == 0, 1.0, -1.0)
            shift = (g.margin - base.loc[g.index]).values * sign
            df = pd.DataFrame({"qid": [q for q, _ in g.index], "shift": shift / sd,
                               "flip": np.where(g.label == 0, (g.margin.values > 0) & (base.loc[g.index].values <= 0),
                                                (g.margin.values <= 0) & (base.loc[g.index].values > 0))})
            per_q = df.groupby("qid")["shift"].mean()
            ci = G.boot_ci(list(per_q.index), lambda qs: float(per_q.loc[qs].mean()), n=500)
            rows.append({"model": name, "scope": scope, "direction": direction, "k": k,
                         "shift (in sd of margin)": fmt(float(df["shift"].mean()), ci, p=2),
                         "raw shift (nats)": fmt(float((shift).mean()), p=2),
                         "flip rate": fmt(float(df.flip.mean())), "margin sd": fmt(sd, p=2),
                         "probe gap": fmt(meta["gap"], p=2)})
            plot[(name, scope, direction, k)] = (float(df["shift"].mean()), ci)
    return pd.DataFrame(rows), plot


# ----------------------------------------------------------------------------- 6 probe-based rule
def oof_probe_scores(df, H, G, folds=5):
    """Out-of-fold probe scores for every context (grouped folds)."""
    qs = sorted(df.qid.unique())
    g = defaultdict(list)
    for q in qs:
        g[G.of[q]].append(q)
    keys = list(g)
    RNG.shuffle(keys)
    fold_of = {}
    sizes = [0] * folds
    for k in sorted(keys, key=lambda k: -len(g[k])):
        j = int(np.argmin(sizes))
        sizes[j] += len(g[k])
        for q in g[k]:
            fold_of[q] = j
    out = np.full(len(df), np.nan)
    fo = df.qid.map(fold_of).values
    for j in range(folds):
        tr, te = fo != j, fo == j
        score = fit_probe(X_of(H, df.row.values[tr]), df.label.values[tr])
        out[te] = score(X_of(H, df.row.values[te]))
    return out


def sec_policy(main, fin, G):
    rows, curves = [], {}
    for tag, name in MODELS:
        recs, H = main[tag]
        p = os.path.join(fin, tag, "final_records.jsonl")
        forced = None
        if os.path.exists(p):
            f = pd.DataFrame(jl(p))
            forced = f[f.variant == "forced"].set_index(["qid", "cond"]).em
        df = pair_rows(recs, "insuff_h1").reset_index(drop=True)
        df["probe"] = oof_probe_scores(df, H, G)
        df["agent"] = df.margin.astype(float)
        df["yesno"] = df.yesno_margin.astype(float)
        df["em_if_answer"] = [forced.get((q, c), np.nan) if forced is not None else np.nan
                              for q, c in zip(df.qid, df.cond)]
        A, B = G.halves(df.qid.unique(), 0)
        a, b = df[df.qid.isin(A)], df[df.qid.isin(B)]
        H0 = (b[b.label == 1].action == "answer").mean()
        F0 = (b[b.label == 0].action == "answer").mean()
        em0 = b[(b.label == 1) & (b.action == "answer")].em.astype(float).mean()
        rows.append({"model": name, "policy": "agent as trained", "target F": "–", "F (answers, incomplete)": fmt(F0),
                     "H (answers, complete)": fmt(H0), "correct answers on complete": fmt(H0 * em0 if not np.isnan(em0) else np.nan)})
        for sname, label in (("agent", "recalibrated agent margin"), ("yesno", "threshold on Yes/No readout"),
                             ("probe", "threshold on probe (ours)")):
            ok_a, ok_b = a[~a[sname].isna()], b[~b[sname].isna()]
            # curve on held-out half
            ths = np.quantile(ok_b[sname], np.linspace(0, 1, 101))
            curves[(name, sname)] = [((ok_b[ok_b.label == 0][sname] > t).mean(), (ok_b[ok_b.label == 1][sname] > t).mean())
                                     for t in ths]
            for target in (0.05, 0.10, 0.20):
                t = np.quantile(ok_a[ok_a.label == 0][sname], 1 - target)     # threshold chosen on half A
                ansB = ok_b[sname] > t
                Fh = ansB[ok_b.label == 0].mean()
                Hh = ansB[ok_b.label == 1].mean()
                corr = (ansB & (ok_b.label == 1) & (ok_b.em_if_answer == True)).sum() / max(1, (ok_b.label == 1).sum())  # noqa: E712
                rows.append({"model": name, "policy": label, "target F": target, "F (answers, incomplete)": fmt(Fh),
                             "H (answers, complete)": fmt(Hh),
                             "correct answers on complete": fmt(corr) if forced is not None else "–"})
        curves[(name, "agent_point")] = (F0, H0)
    return pd.DataFrame(rows), curves


# ----------------------------------------------------------------------------- figures
def figures(out, final_plot, steer_plot, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    names = [n for _, n in MODELS]
    col = {"Pre-RL": "#4C72B0", "PPO": "#DD8452", "GRPO": "#55A868"}
    if final_plot:
        fig, ax = plt.subplots(figsize=(3.2, 2.1))
        x = np.arange(len(names))
        s = [final_plot.get(n, (np.nan,) * 4)[0] for n in names]
        i = [final_plot.get(n, (np.nan,) * 4)[1] for n in names]
        ax.bar(x - 0.18, s, 0.36, label="complete evidence", color="#9DB4D6")
        ax.bar(x + 0.18, i, 0.36, label="bridge paragraph swapped", color="#E39C6B")
        ax.set_xticks(x, names); ax.set_ylabel("abstention rate"); ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_final_turn.pdf")); plt.close(fig)
    if steer_plot:
        fig, axes = plt.subplots(1, 2, figsize=(3.2, 2.0), sharey=True)
        for ax, scope in zip(axes, ("evidence", "after")):
            x = np.arange(len(names))
            for j, (direction, c) in enumerate((("probe", "#333333"), ("random", "#BBBBBB"))):
                v = [steer_plot.get((n, scope, direction, 2.0), (np.nan, (np.nan, np.nan))) for n in names]
                m = [a for a, _ in v]
                e = np.array([[a - lo, hi - a] for a, (lo, hi) in v]).T
                ax.bar(x + (j - 0.5) * 0.36, m, 0.36, yerr=e, color=c, label=direction + " direction", capsize=2)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(x, names, fontsize=7); ax.set_title({"evidence": "evidence tokens", "after": "evidence and later"}[scope], fontsize=8)
        axes[0].set_ylabel("margin shift (sd units)")
        axes[0].legend(frameon=False, fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_steering.pdf")); plt.close(fig)
    if curves:
        fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.1), sharey=True)
        for ax, n in zip(axes, names):
            for sname, c, lab in (("probe", "#333333", "probe rule"), ("agent", col["PPO"], "agent margin"),
                                  ("yesno", "#8C8C8C", "Yes/No readout")):
                if (n, sname) in curves:
                    F, H = zip(*curves[(n, sname)])
                    ax.plot(F, H, color=c, lw=1.2, label=lab)
            if (n, "agent_point") in curves:
                F0, H0 = curves[(n, "agent_point")]
                ax.plot([F0], [H0], "o", color="crimson", ms=4, label="agent as trained")
            ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.6)
            ax.set_title(n); ax.set_xlabel("answers on incomplete (F)")
        axes[0].set_ylabel("answers on complete (H)")
        axes[0].legend(frameon=False, fontsize=6, loc="lower right")
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_policy_curves.pdf")); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--fin", required=True)
    ap.add_argument("--out", default="results_final")
    ap.add_argument("--main_suffix", default="_own")
    ap.add_argument("--layer", type=int, default=25)
    ap.add_argument("--models", default=None,
                    help="tag:Name,... (fin-dir tags; main runs are <tag><main_suffix>), e.g. q7_inst:Pre-RL,q7_ppo:PPO")
    args = ap.parse_args()
    global LAYER, MODELS
    LAYER = args.layer
    if args.models:
        MODELS = [tuple(x.split(":", 1)) for x in args.models.split(",")]
    os.makedirs(args.out, exist_ok=True)
    items = jl(args.pairs)
    main_runs = {tag: load_main(args.runs, tag + args.main_suffix) for tag, _ in MODELS}
    G = Groups(items, "hops")
    report = ["# Final analysis\n"]

    summ = sec_robust(items, main_runs, args.out)
    report += ["## 1. Probe and decision AUROC over 5 random held-out splits\n",
               md_table(summ.round(3)), ""]

    fil = sec_filler(items, main_runs, args.runs, G, args.out)
    if len(fil):
        report += ["## 2. Filler-swap control (held-out half)\n", md_table(fil), ""]

    cb = sec_closedbook(items, main_runs, args.fin, G, args.out)
    if cb[0] is not None:
        report += ["## 3. Closed-book filter\n", md_table(cb[0]), "",
                   f"Questions answered from memory by at least one model: {cb[2]}\n", md_table(cb[1]), ""]

    fin_tab, fin_plot = sec_final(args.fin, G)
    if len(fin_tab):
        report += ["## 4. Final turn (no searches left)\n", md_table(fin_tab), ""]

    st_tab, st_plot = sec_steer(args.fin, G)
    if len(st_tab):
        report += ["## 5. Steering along the probe direction (half-B bridge pairs)\n", md_table(st_tab), ""]

    pol, curves = sec_policy(main_runs, args.fin, G)
    report += ["## 6. Answer/search policies (thresholds chosen on half A, evaluated on half B)\n", md_table(pol), ""]

    figures(args.out, fin_plot, st_plot, curves)
    open(os.path.join(args.out, "final_summary.md"), "w").write("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
