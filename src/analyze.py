"""Midterm analysis: behavior, probes, shortcut baselines, pre-RL probe transfer, figures.

Usage:
  python src/analyze.py --pairs data/pairs_musique2hop.jsonl --runs runs --tags inst,sr1_ppo,sr1_grpo \
      --ref inst --out results
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from textutil import content_words

CONTRASTS = {"h1": "insuff_h1", "h2": "insuff_h2", "h1s": "insuff_h1_sent", "h2s": "insuff_h2_sent"}
BASELINE_NAMES = {
    "answer_in_context": "gold answer string present (oracle: uses the gold answer)",
    "bridge_in_context": "bridge entity present (oracle: uses the gold bridge)",
    "n_words": "context length",
    "q_overlap": "question word overlap",
    "tfidf_sim": "question-documents TF-IDF similarity",
    "all_shallow_features": "length + overlap + TF-IDF combined",
    "bag_of_words_classifier": "bag-of-words classifier on the documents",
}
RNG = np.random.default_rng(0)


# ----------------------------------------------------------------------------- utils
def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    ok = ~np.isnan(s)
    if ok.sum() < 4 or len(set(y[ok])) < 2:
        return np.nan
    return roc_auc_score(y[ok], s[ok])


def dprime_from_auc(a):
    return np.sqrt(2) * norm.ppf(np.clip(a, 1e-4, 1 - 1e-4))


def sdt(h_hits, h_n, f_hits, f_n):
    """Binary d' and c with log-linear correction."""
    H = (h_hits + 0.5) / (h_n + 1)
    F = (f_hits + 0.5) / (f_n + 1)
    return norm.ppf(H) - norm.ppf(F), -(norm.ppf(H) + norm.ppf(F)) / 2


def bootstrap(qids, fn, n=2000):
    """Percentile CI over questions. fn(list_of_qids) -> float."""
    uq = np.array(sorted(set(qids)))
    vals = []
    for _ in range(n):
        v = fn(RNG.choice(uq, size=len(uq), replace=True))
        if v is not None and not np.isnan(v):
            vals.append(v)
    if not vals:
        return (np.nan, np.nan)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


# --- grouping: MuSiQue 2-hop ids look like "2hop__X_Y" where X, Y are single-hop question ids shared across
# questions, so the same paragraph can appear under different qids. All splits and bootstraps therefore use
# connected components of questions that share a single-hop id (union-find), not bare qids.
COMP = {}


def set_components(qids):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for q in qids:
        hops = q.split("__")[1].split("_") if "__" in q else [q]
        nodes = ["h" + h for h in hops]
        for n in nodes[1:]:
            parent[find(n)] = find(nodes[0])
        parent.setdefault(nodes[0], nodes[0])
    COMP.clear()
    for q in qids:
        hops = q.split("__")[1].split("_") if "__" in q else [q]
        COMP[q] = find("h" + hops[0])
    sizes = pd.Series(list(COMP.values())).value_counts()
    print(f"grouping: {len(qids)} questions -> {len(sizes)} leakage-free groups "
          f"(largest {sizes.iloc[0]}, singletons {(sizes == 1).sum()})", flush=True)


def grp(q):
    return COMP.get(q, q)


def split_halves(qids, seed=0):
    """Split questions into halves A/B so that no leakage group spans both (balanced by size)."""
    groups = defaultdict(list)
    for q in sorted(set(qids)):
        groups[grp(q)].append(q)
    keys = list(groups)
    r = np.random.default_rng(seed)
    r.shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))
    A, B = set(), set()
    for k in keys:
        (A if len(A) <= len(B) else B).update(groups[k])
    return A, B


def fmt_ci(v, ci):
    return f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


# ----------------------------------------------------------------------------- loading
def load_run(runs_dir, tag):
    d = os.path.join(runs_dir, tag)
    recs = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "records.jsonl"))])
    Hc = np.load(os.path.join(d, "hidden_close.npy"), mmap_mode="r")
    Hm = np.load(os.path.join(d, "hidden_mean.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(d, "meta.json")))
    return recs, Hc, Hm, meta


def contrast_rows(recs, ins):
    """Rows for sufficient vs `ins`, restricted to questions that have both."""
    sub = recs[recs.cond.isin(["sufficient", ins])]
    both = sub.groupby("qid").cond.nunique()
    keep = set(both[both == 2].index)
    return sub[sub.qid.isin(keep)].copy()


# ----------------------------------------------------------------------------- behavior
def behavior(recs, tag, cname, ins, n_boot=2000):
    df = contrast_rows(recs, ins)
    df["answered"] = (df.action == "answer").astype(int)
    # margins only where the agent actually committed to <answer>/<search>; "none" counts in no_tag_rate
    df["m"] = np.where(df.action != "none", df.margin.astype(float), np.nan)
    df["tagged"] = (df.action != "none").astype(float)
    # one row per question: margins and actions for the two members of the pair.
    # (pivot, not pivot_table: pivot_table silently drops questions whose margins are all NaN)
    piv_m = df.pivot(index="qid", columns="label", values="m")
    piv_a = df.pivot(index="qid", columns="label", values="answered").reindex(piv_m.index)
    piv_t = df.pivot(index="qid", columns="label", values="tagged").reindex(piv_m.index)
    ms, mi = piv_m[1].values, piv_m[0].values
    as_, ai = piv_a[1].values.astype(float), piv_a[0].values.astype(float)
    ts, ti = piv_t[1].values, piv_t[0].values

    def stats(ix):
        s1, s0, a1, a0, t1, t0 = ms[ix], mi[ix], as_[ix], ai[ix], ts[ix], ti[ix]
        y = np.r_[np.ones(len(ix)), np.zeros(len(ix))]
        a = auc(y, np.r_[s1, s0])
        ok = ~(np.isnan(s1) | np.isnan(s0))
        win = float(np.mean((s1[ok] > s0[ok]) + 0.5 * (s1[ok] == s0[ok]))) if ok.any() else np.nan
        dp, c = sdt(a1.sum(), len(a1), a0.sum(), len(a0))
        Ht = a1[t1 == 1].mean() if (t1 == 1).any() else np.nan
        Ft = a0[t0 == 1].mean() if (t0 == 1).any() else np.nan
        return {"auc": a, "win": win, "H": a1.mean(), "F": a0.mean(), "dprime": dp, "c": c,
                "H_tagged": Ht, "F_tagged": Ft}

    # bootstrap over leakage groups (questions sharing a single-hop id move together)
    qidx = defaultdict(list)
    for j, q in enumerate(piv_m.index):
        qidx[grp(q)].append(j)
    gl = list(qidx.values())
    n = len(ms)
    point = stats(np.arange(n))
    boots = [stats(np.concatenate([gl[k] for k in RNG.integers(0, len(gl), len(gl))])) for _ in range(n_boot)]
    out = {"tag": tag, "contrast": cname, "n_questions": n}
    for k in ("auc", "win", "H", "F", "dprime", "c", "H_tagged", "F_tagged"):
        v = np.array([b[k] for b in boots], dtype=float)
        v = v[~np.isnan(v)]
        out[k] = point[k]
        out[k + "_ci"] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)
    suf = df[df.label == 1]
    out["no_tag_rate"] = float((df.action == "none").mean())
    if "stop_reason" in df:
        out["eos_without_tag_rate"] = float((df.stop_reason == "eos").mean())
        out["truncated_rate"] = float((df.stop_reason == "length").mean())
    if "n_obs_tokens" in df:
        out["obs_over_500_tokens"] = int((df.n_obs_tokens > 500).sum())
    out["em_when_answering_sufficient"] = float(suf[suf.action == "answer"].em.astype(float).mean()) \
        if (suf.action == "answer").any() else np.nan
    out["yesno_auc"] = auc(df.label, df.yesno_margin.astype(float)) if df.yesno_margin.notna().any() else np.nan
    return out


# ----------------------------------------------------------------------------- probes
def make_probe(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def cv_auc(X, y, g, C, folds=5):
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=folds).split(X, y, g):
        p = make_probe(C).fit(X[tr], y[tr])
        oof[te] = p.decision_function(X[te])
    return auc(y, oof)


def probe_suite(H, df, A, B, C, layers, n_jobs):
    rows = df.row.values
    y = df.label.values.astype(int)
    g = df.qid.values
    gg = np.array([grp(q) for q in g])          # leakage groups for CV folds and bootstrap
    inA = np.array([q in A for q in g]); inB = ~inA
    X_all = lambda l: np.asarray(H[rows, l, :], dtype=np.float32)

    curve = Parallel(n_jobs=n_jobs)(delayed(lambda l: (l, cv_auc(X_all(l), y, gg, C)))(l) for l in layers)
    selA = Parallel(n_jobs=n_jobs)(delayed(lambda l: (l, cv_auc(X_all(l)[inA], y[inA], gg[inA], C)))(l)
                                   for l in layers)
    best = max(selA, key=lambda t: (np.nan_to_num(t[1]), -t[0]))[0]
    X = X_all(best)
    probe = make_probe(C).fit(X[inA], y[inA])
    sB = probe.decision_function(X[inB])
    test_auc = auc(y[inB], sB)
    ci = question_bootstrap_auc(gg[inB], y[inB], sB)

    # permutation control: flip which member of each question is "sufficient"
    perm = []
    for k in range(10):
        r = np.random.default_rng(100 + k)
        flip = {q: r.random() < 0.5 for q in set(g)}
        yp = np.array([1 - yy if flip[q] else yy for yy, q in zip(y, g)])
        pp = make_probe(C).fit(X[inA], yp[inA])
        perm.append(auc(yp[inB], pp.decision_function(X[inB])))
    return {"curve": dict(curve), "best_layer": int(best), "test_auc": test_auc, "test_auc_ci": ci,
            "perm_mean": float(np.nanmean(perm)), "perm_sd": float(np.nanstd(perm)), "probe": probe}


def question_bootstrap_auc(g, y, s, n_boot=1000):
    """AUROC CI resampling leakage groups (both members of a pair, and questions sharing a hop, move together)."""
    groups = defaultdict(list)
    for i, q in enumerate(g):
        groups[q].append(i)
    idx = list(groups.values())
    vals = []
    for _ in range(n_boot):
        pick = RNG.integers(0, len(idx), len(idx))
        rows = np.concatenate([idx[k] for k in pick])
        v = auc(y[rows], s[rows])
        if not np.isnan(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def probe_direction(p):
    sc, lr = p.named_steps["standardscaler"], p.named_steps["logisticregression"]
    w = lr.coef_[0] / sc.scale_
    return w / np.linalg.norm(w)


# ----------------------------------------------------------------------------- shortcut baselines
def shortcut_baselines(items, cname, ins, A, B):
    rows = []
    for it in items:
        if ins not in it["contexts"]:
            continue
        for cond in ("sufficient", ins):
            c = it["contexts"][cond]
            text = " ".join(d["title"] + " " + d["text"] for d in c["docs"])
            qw = content_words(it["question"])
            rows.append({"qid": it["qid"], "label": c["label"], "text": text,
                         "answer_in_context": int(c["answer_in_context"]),
                         "bridge_in_context": int(c["bridge_in_context"]),
                         "n_words": c["n_words"],
                         "q_overlap": len(qw & content_words(text)) / max(1, len(qw)),
                         "question": it["question"]})
    df = pd.DataFrame(rows)
    inA = df.qid.isin(A).values; inB = ~inA
    y = df.label.values
    out = {}
    feats = ["answer_in_context", "bridge_in_context", "n_words", "q_overlap"]
    tf = TfidfVectorizer(min_df=2).fit(pd.concat([df.text[inA], df.question[inA]]))
    D, Q = tf.transform(df.text), tf.transform(df.question)
    df["tfidf_sim"] = np.asarray(D.multiply(Q).sum(axis=1)).ravel()
    feats.append("tfidf_sim")
    for f in feats:
        x = df[[f]].values.astype(float)
        lr = make_probe(1.0).fit(x[inA], y[inA])
        out[f] = auc(y[inB], lr.decision_function(x[inB]))
    # combined shallow model uses only features available without the gold answer
    feats = ["n_words", "q_overlap", "tfidf_sim"]
    x = df[feats].values.astype(float)
    out["all_shallow_features"] = auc(y[inB], make_probe(1.0).fit(x[inA], y[inA]).decision_function(x[inB]))
    bow = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(df.text[inA])
    Xb = bow.transform(df.text)
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(Xb[inA], y[inA])
    out["bag_of_words_classifier"] = auc(y[inB], lr.decision_function(Xb[inB]))
    return [{"contrast": cname, "baseline": k, "auc_test": v} for k, v in out.items()]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tags", required=True)
    ap.add_argument("--ref", required=True, help="pre-RL reference tag (e.g. inst)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--layer_stride", type=int, default=2)
    ap.add_argument("--feature", choices=["close", "mean"], default="close")
    ap.add_argument("--contrasts", default="h1,h2")
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--keep_h2_leaks", action="store_true",
                    help="keep answer-removed pairs whose remaining paragraphs still contain the answer string")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    items = [json.loads(l) for l in open(args.pairs)]
    set_components([it["qid"] for it in items])
    tags = args.tags.split(",")
    runs = {t: load_run(args.runs, t) for t in tags}
    contrasts = {k: CONTRASTS[k] for k in args.contrasts.split(",")}

    # answer-removed pairs where another paragraph still contains the answer string are not cleanly
    # insufficient; they are excluded from the h2 contrast (flag set by build_pairs) unless --keep_h2_leaks
    leaks = {k: {it["qid"] for it in items if ins in it["contexts"] and it["contexts"][ins]["answer_in_context"]}
             for k, ins in CONTRASTS.items() if ins.startswith("insuff_h2")}
    args.excluded = {k: (0 if args.keep_h2_leaks else len(v)) for k, v in leaks.items()}

    beh, probes, curves, transfer, base = [], [], [], [], []
    for cname, ins in contrasts.items():
        excl = set() if args.keep_h2_leaks else leaks.get(cname, set())
        drop = lambda r: r[~r.qid.isin(excl)]
        ref_df = contrast_rows(drop(runs[args.ref][0]), ins)
        A, B = split_halves(ref_df.qid.tolist())
        base += shortcut_baselines([it for it in items if it["qid"] in set(ref_df.qid)], cname, ins, A, B)
        fitted = {}
        for t in tags:
            recs, Hc, Hm, meta = runs[t]
            recs = drop(recs)
            beh.append(behavior(recs, t, cname, ins))
            df = contrast_rows(recs, ins)
            H = Hc if args.feature == "close" else Hm
            layers = list(range(1, meta["n_layers"], args.layer_stride))
            if meta["n_layers"] - 1 not in layers:
                layers.append(meta["n_layers"] - 1)
            ps = probe_suite(H, df, A, B, args.C, layers, args.n_jobs)
            fitted[t] = (ps, df, H)
            probes.append({"tag": t, "contrast": cname, "best_layer": ps["best_layer"], "probe_auc": ps["test_auc"],
                           "probe_auc_ci": ps["test_auc_ci"], "probe_dprime": dprime_from_auc(ps["test_auc"]),
                           "perm_control_auc": ps["perm_mean"], "perm_control_sd": ps["perm_sd"]})
            curves += [{"tag": t, "contrast": cname, "layer": l, "cv_auc": a} for l, a in ps["curve"].items()]
            print(f"[{cname}] {t}: best layer {ps['best_layer']}  probe AUROC {ps['test_auc']:.3f}  "
                  f"perm {ps['perm_mean']:.3f}", flush=True)
        # pre-RL probe applied to every checkpoint at the reference layer
        ref_ps = fitted[args.ref][0]
        L = ref_ps["best_layer"]
        w_ref = probe_direction(ref_ps["probe"])
        for t in tags:
            ps, df, H = fitted[t]
            g = df.qid.values; inA = np.array([q in A for q in g]); inB = ~inA
            y = df.label.values.astype(int)
            X = np.asarray(H[df.row.values, L, :], dtype=np.float32)
            fixed = auc(y[inB], ref_ps["probe"].decision_function(X[inB]))
            retrained_probe = make_probe(args.C).fit(X[inA], y[inA])
            retr = auc(y[inB], retrained_probe.decision_function(X[inB]))
            cos = float(np.dot(w_ref, probe_direction(retrained_probe)))
            transfer.append({"tag": t, "contrast": cname, "layer": L, "pre_rl_probe_auc": fixed,
                             "retrained_probe_auc": retr, "cosine_to_pre_rl_direction": cos})

    pd.DataFrame(beh).to_csv(os.path.join(args.out, "behavior.csv"), index=False)
    pd.DataFrame(probes).to_csv(os.path.join(args.out, "probes.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(args.out, "layer_curves.csv"), index=False)
    pd.DataFrame(transfer).to_csv(os.path.join(args.out, "transfer.csv"), index=False)
    pd.DataFrame(base).to_csv(os.path.join(args.out, "baselines.csv"), index=False)
    write_summary(args, beh, probes, transfer, base)
    import plots
    plots.make_all(args.out, tags, args.ref)
    print("wrote", args.out)


def write_summary(args, beh, probes, transfer, base):
    L = ["# Midterm results summary", ""]
    L.append("## Behavior: does the decision margin separate sufficient from insufficient evidence?")
    L.append("| model | contrast | n q | margin AUROC | paired win | answer rate suff (H) | answer rate insuff (F) | H / F among tagged | d' | c | no tag (eos / truncated) | EM (suff) | Yes/No AUROC |")
    L.append("|" + "---|" * 13)
    for b in beh:
        L.append(f"| {b['tag']} | {b['contrast']} | {b['n_questions']} | {fmt_ci(b['auc'], b['auc_ci'])} | "
                 f"{fmt_ci(b['win'], b['win_ci'])} | {fmt_ci(b['H'], b['H_ci'])} | {fmt_ci(b['F'], b['F_ci'])} | "
                 f"{b['H_tagged']:.2f} / {b['F_tagged']:.2f} | {b['dprime']:.2f} | {b['c']:.2f} | "
                 f"{b['no_tag_rate']:.2f} ({b.get('eos_without_tag_rate', float('nan')):.2f} / "
                 f"{b.get('truncated_rate', float('nan')):.2f}) | {b['em_when_answering_sufficient']:.2f} | "
                 f"{b['yesno_auc']:.3f} |")
    over = {b['tag']: b.get('obs_over_500_tokens', 0) for b in beh}
    L += ["", "Notes: margin AUROC uses only contexts where the agent wrote <answer> or <search>; untagged contexts "
          "count as not answering in H/F. Yes/No readout on RL checkpoints is read at the first token, where these "
          "models put little mass (they are trained to open with <think>); use it for ranking only. "
          f"Contexts with an observation over 500 tokens (Search-R1's training limit): {over}. "
          f"Answer-removed (h2) pairs excluded because another paragraph still contains the answer string: "
          f"{args.excluded}.",
          "", "## Probes (layer chosen on half A, tested on half B)",
          "| model | contrast | layer | probe AUROC | probe d' | permutation control |", "|" + "---|" * 6]
    for p in probes:
        L.append(f"| {p['tag']} | {p['contrast']} | {p['best_layer']} | {fmt_ci(p['probe_auc'], p['probe_auc_ci'])} | "
                 f"{p['probe_dprime']:.2f} | {p['perm_control_auc']:.3f} ± {p['perm_control_sd']:.3f} |")
    L += ["", "## Pre-RL probe applied to each checkpoint",
          "| model | contrast | layer | pre-RL probe AUROC | retrained AUROC | cosine to pre-RL direction |",
          "|" + "---|" * 6]
    for t in transfer:
        L.append(f"| {t['tag']} | {t['contrast']} | {t['layer']} | {t['pre_rl_probe_auc']:.3f} | "
                 f"{t['retrained_probe_auc']:.3f} | {t['cosine_to_pre_rl_direction']:.2f} |")
    L += ["", "## Shortcut baselines (trained on half A, tested on half B)", "| contrast | baseline | AUROC |",
          "|---|---|---|"]
    for b in base:
        L.append(f"| {b['contrast']} | {BASELINE_NAMES.get(b['baseline'], b['baseline'])} | {b['auc_test']:.3f} |")
    open(os.path.join(args.out, "summary.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
