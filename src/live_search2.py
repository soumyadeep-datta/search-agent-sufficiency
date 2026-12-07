"""Live search loop, version 2: a probe trained and calibrated on live multi-turn states.

Version 1 (live_search.py) trained the probe on single-turn constructed pairs (one block of 3 documents) and
applied it in a multi-turn loop where contexts hold 3-12 retrieved documents. Its scores drift upward as documents
accumulate, so the RL agents were stopped too early. Version 2 fixes the calibration with the same held-out design:

  1. Run the agent's own policy on half A. At every point where a decision is made after an <information> block,
     store the layer-L hidden state at the closing token and the label "both gold paragraphs retrieved so far".
  2. Train a logistic probe on these half-A live states. Choose two thresholds from 5-fold out-of-fold scores
     on half A (folds grouped by question):
        t_stop : answer when score >= t_stop; at most F of the half-A states without both gold paragraphs pass.
        t_veto : veto an answer when score < t_veto; at most V of the half-A states with both gold paragraphs fall below.
  3. On held-out half B, run
        probe_live : the probe alone decides (answer iff score >= t_stop), as in version 1 but with the live probe.
        assist     : the agent decides, except that the probe vetoes an answer when score < t_veto (premature answer)
                     and stops a search when score >= t_stop (over-search).
     The agent baseline is re-run on half B with this file's rollout code, so all policies share the same mechanics.

The half A / half B split is the same leakage-grouped split as version 1 and the main analysis (seed 0).

Usage:
  python src/live_search2.py --pairs data/pairs_musique2hop.jsonl --corpus data/musique/musique_ans_v1.0_dev.jsonl \
      --model PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2 --main_run $WORK/runs/sr1_grpo_own \
      --tag mq_grpo --layer 25 --out_dir $WORK/runs_live
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import set_components, split_halves  # noqa: E402
from final_exps import FINAL_NOTE, load  # noqa: E402
from live_search import (TfidfRetriever, detect_close_offset, extract_answer, extract_last_hidden,  # noqa: E402
                         extract_query, gold_titles)
from prompts import information_block, user_message  # noqa: E402
from run_models import ACTION_TAGS, batched, chat_prefix, enc, first_tag, generate  # noqa: E402
from textutil import exact_match  # noqa: E402


def halves(main_run, seed=0):
    """Same split as live_search.fit_half_a_probe (questions that have a sufficient and an insufficient context)."""
    recs = pd.DataFrame([json.loads(l) for l in open(os.path.join(main_run, "records.jsonl"))])
    sub = recs[recs.cond.isin(["sufficient", "insuff_h1", "insuff_h2"])]
    ok = set(sub[sub.cond == "sufficient"].qid) & set(sub[sub.cond != "sufficient"].qid)
    sub = sub[sub.qid.isin(ok)]
    set_components(sorted(recs.qid.unique()))
    A, B = split_halves(sub.qid.unique(), seed=seed)
    return set(A), set(B)


# ----------------------------------------------------------------------------- rollout
def rollout(policy, items, model, tok, retriever, args, device, close_offset, score_fn=None, t_stop=None,
            t_veto=None, collect=False):
    """policy: agent | probe_live | assist. collect=True stores (hidden, label, qid, turn) at every decision point."""
    t0 = time.time()
    n = len(items)
    S = [{"qid": it["qid"], "golds": [it["answer"], *it.get("aliases", [])], "gold": gold_titles(it),
          "seen": set(), "ids": enc(tok, chat_prefix(tok, user_message(it["question"]))), "q": it["question"],
          "done": False, "pred": "", "turns": 0, "queries": [], "scores": [], "labels": [], "agent_acts": [],
          "final_acts": [], "over": False} for it in items]
    bank = {"H": [], "y": [], "qid": [], "turn": []}

    def do_search(st, text_before, query):
        """Append '<search>query</search>' (text_before ends right before the tag) and the retrieved documents."""
        docs = retriever.retrieve(query, k=args.top_k)
        st["queries"].append(query)
        st["seen"].update(d["title"] for d in docs)
        st["turns"] += 1
        st["ids"] = st["ids"] + enc(tok, text_before + "<search>" + query + "</search>\n") + \
            enc(tok, information_block(docs, args.title_quotes))

    # turn 0: no evidence yet, every policy follows the model
    g0 = {}
    for chunk in batched(sorted(range(n), key=lambda i: len(S[i]["ids"])), args.batch_size):
        g, _, _ = generate(model, tok, [S[i]["ids"] for i in chunk], args.max_new_tokens, ["</search>", "</answer>"], device)
        g0.update(zip(chunk, g))
    for i in range(n):
        st, g = S[i], g0[i]
        act, cut = first_tag(g)
        if act == "answer":
            st["ids"] += enc(tok, g)
            st["pred"], st["done"] = extract_answer(g), True
        else:
            q = extract_query(g) or st["q"]
            do_search(st, g[:cut] if act == "search" else g + "\n", q)

    for turn in range(1, args.max_turns):
        active = [i for i in range(n) if not S[i]["done"]]
        if not active:
            break
        labels = {i: S[i]["gold"].issubset(S[i]["seen"]) for i in active}
        need_h = collect or policy != "agent"
        if need_h:
            H = extract_last_hidden(model, tok, [S[i]["ids"] for i in active], args.layer, args.batch_size, device,
                                    close_offset=close_offset)
            sc = score_fn(H) if score_fn is not None else np.full(len(active), np.nan)
            for j, i in enumerate(active):
                S[i]["scores"].append(float(sc[j]))
                S[i]["labels"].append(bool(labels[i]))
                if collect:
                    bank["H"].append(H[j]); bank["y"].append(int(labels[i]))
                    bank["qid"].append(S[i]["qid"]); bank["turn"].append(turn)
        # the model's own next step, cut right before its first action tag
        gen = {}
        for chunk in batched(sorted(active, key=lambda i: len(S[i]["ids"])), args.batch_size):
            g, _, _ = generate(model, tok, [S[i]["ids"] for i in chunk], args.max_new_tokens, ACTION_TAGS, device)
            gen.update(zip(chunk, g))
        decide = {}
        for j, i in enumerate(active):
            act, cut = first_tag(gen[i])
            think = gen[i][:cut] if act != "none" else gen[i]
            own = act if act != "none" else "answer"           # no tag: the agent is made to answer (as in v1)
            if policy == "agent":
                final = own
            elif policy == "probe_live":
                final = "answer" if S[i]["scores"][-1] >= t_stop else "search"
            else:  # assist
                s = S[i]["scores"][-1]
                final = own
                if own == "answer" and s < t_veto:
                    final = "search"
                elif own == "search" and s >= t_stop:
                    final = "answer"
            S[i]["agent_acts"].append(own)
            S[i]["final_acts"].append(final)
            decide[i] = (final, think)
        to_ans = [i for i in active if decide[i][0] == "answer"]
        to_sea = [i for i in active if decide[i][0] == "search"]
        if to_ans:
            P = {i: S[i]["ids"] + enc(tok, decide[i][1] + "<answer>") for i in to_ans}
            for chunk in batched(sorted(to_ans, key=lambda i: len(P[i])), args.batch_size):
                g, _, _ = generate(model, tok, [P[i] for i in chunk], 48, ["</answer>"], device)
                for i, x in zip(chunk, g):
                    S[i]["pred"], S[i]["done"] = x.split("</answer>")[0].strip(), True
        if to_sea:
            P = {i: S[i]["ids"] + enc(tok, decide[i][1] + "<search>") for i in to_sea}
            for chunk in batched(sorted(to_sea, key=lambda i: len(P[i])), args.batch_size):
                g, _, _ = generate(model, tok, [P[i] for i in chunk], 64, ["</search>"], device)
                for i, x in zip(chunk, g):
                    st = S[i]
                    if labels[i]:
                        st["over"] = True
                    do_search(st, decide[i][1], x.split("</search>")[0].strip() or st["q"])
        print(f"[{args.tag} {policy}{' (collect)' if collect else ''}] turn {turn}: "
              f"{sum(s['done'] for s in S)}/{n} done ({time.time()-t0:.0f}s)", flush=True)

    rem = [i for i in range(n) if not S[i]["done"]]           # out of turns: forced final answer (as in v1)
    if rem:
        base = {i: S[i]["ids"] + enc(tok, FINAL_NOTE["forced"]) for i in rem}
        th = {}
        for chunk in batched(sorted(rem, key=lambda i: len(base[i])), args.batch_size):
            g, _, _ = generate(model, tok, [base[i] for i in chunk], args.max_new_tokens, ACTION_TAGS, device)
            for i, x in zip(chunk, g):
                a, c = first_tag(x)
                th[i] = x[:c] if a != "none" else x
        P = {i: base[i] + enc(tok, th[i] + "<answer>") for i in rem}
        for chunk in batched(sorted(rem, key=lambda i: len(P[i])), args.batch_size):
            g, _, _ = generate(model, tok, [P[i] for i in chunk], 48, ["</answer>"], device)
            for i, x in zip(chunk, g):
                S[i]["pred"], S[i]["done"] = x.split("</answer>")[0].strip(), True

    recs = [{"qid": st["qid"], "policy": policy, "em": bool(exact_match(st["pred"], st["golds"])),
             "turns": st["turns"], "gold_both_retrieved": bool(st["gold"].issubset(st["seen"])),
             "over_searched": st["over"], "answer_pred": st["pred"], "gold_answer": st["golds"][0],
             "queries": st["queries"], "probe_scores": [round(s, 4) for s in st["scores"]],
             "labels_at_score": st["labels"], "agent_acts": st["agent_acts"], "final_acts": st["final_acts"]}
            for st in S]
    print(f"[{args.tag} {policy}] EM={np.mean([r['em'] for r in recs]):.3f} turns={np.mean([r['turns'] for r in recs]):.2f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return recs, bank


# ----------------------------------------------------------------------------- live probe
def fit_live_probe(bank, target_f, veto_v, seed=0):
    X = np.asarray(bank["H"], np.float32)
    y = np.asarray(bank["y"])
    if y.min() == y.max():
        raise SystemExit(f"live states on half A have only one label ({y.min()}); cannot train the live probe")
    qid = np.asarray(bank["qid"])
    qs = sorted(set(qid))
    rng = np.random.default_rng(seed)
    rng.shuffle(qs)
    fold = {q: i % 5 for i, q in enumerate(qs)}
    fo = np.array([fold[q] for q in qid])
    oof = np.zeros(len(y), np.float32)
    for k in range(5):
        tr, te = fo != k, fo == k
        if len(set(y[tr])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.decision_function(sc.transform(X[te]))
    auc = float(roc_auc_score(y, oof)) if len(set(y)) > 1 else float("nan")
    t_stop = float(np.quantile(oof[y == 0], 1.0 - target_f))
    t_veto = float(np.quantile(oof[y == 1], veto_v))
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit(sc.transform(X), y)
    stats = {"n_states": int(len(y)), "n_positive": int(y.sum()), "oof_auroc_half_a": auc,
             "t_stop": t_stop, "t_veto": t_veto, "target_f": target_f, "veto_v": veto_v}
    return (lambda Z: clf.decision_function(sc.transform(np.asarray(Z, np.float32)))), stats


def paired(a, b, rng):
    q = sorted(set(a) & set(b))
    ea = np.array([a[x]["em"] for x in q], float)
    eb = np.array([b[x]["em"] for x in q], float)
    d = eb - ea
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    w, l = int(((eb == 1) & (ea == 0)).sum()), int(((eb == 0) & (ea == 1)).sum())
    p = binomtest(w, w + l).pvalue if w + l else 1.0
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), w, l, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--main_run", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out_dir", default="runs_live")
    ap.add_argument("--layer", type=int, default=25)
    ap.add_argument("--target_f", type=float, default=0.10)
    ap.add_argument("--veto_v", type=float, default=0.10)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--policies", default="agent,probe_live,assist")
    ap.add_argument("--max_turns", type=int, default=4)
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--max_questions", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--title_quotes", type=int, default=int(os.environ.get("TITLE_QUOTES", "1")))
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--allow_cpu", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.join(args.out_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    all_items = [json.loads(l) for l in open(args.pairs)]
    A, B = halves(args.main_run, args.split_seed)
    items_a = [it for it in all_items if it["qid"] in A and "sufficient" in it["contexts"]]
    items_b = [it for it in all_items if it["qid"] in B and "sufficient" in it["contexts"]]
    if args.max_questions:
        items_a, items_b = items_a[: args.max_questions], items_b[: args.max_questions]
    print(f"[{args.tag}] half A {len(items_a)} questions (probe training), half B {len(items_b)} (evaluation)", flush=True)
    retriever = TfidfRetriever(args.corpus, all_items)
    tok, model, device = load(args)
    close_offset = detect_close_offset(tok, items_b[0], args.title_quotes)

    # 1-2: live states on half A, probe and thresholds
    _, bank = rollout("agent", items_a, model, tok, retriever, args, device, close_offset, collect=True)
    score_fn, stats = fit_live_probe(bank, args.target_f, args.veto_v, args.split_seed)
    print(f"[{args.tag}] live probe: {stats}", flush=True)
    np.savez_compressed(os.path.join(out_dir, "live2_halfA_states.npz"), y=np.array(bank["y"]),
                        turn=np.array(bank["turn"]), qid=np.array(bank["qid"]))

    # 3: half B
    # The agent is re-run with this file's rollout code so that every policy shares the same mechanics
    # (version 1's agent file is kept only for reference).
    results = {}
    pols = args.policies.split(",")
    if "agent" not in pols:
        pols = ["agent"] + pols
    for pol in pols:
        recs, _ = rollout(pol, items_b, model, tok, retriever, args, device, close_offset, score_fn=score_fn,
                          t_stop=stats["t_stop"], t_veto=stats["t_veto"])
        with open(os.path.join(out_dir, f"live2_{pol}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        results[pol] = {r["qid"]: r for r in recs}

    # live-probe quality on half-B states visited by the probe policies
    ys, ss = [], []
    for pol in [p for p in pols if p != "agent"]:
        for r in results[pol].values():
            ys += [int(x) for x in r["labels_at_score"]]
            ss += r["probe_scores"]
    stats["auroc_half_b_states"] = float(roc_auc_score(ys, ss)) if len(set(ys)) > 1 else float("nan")

    rng = np.random.default_rng(0)
    lines = [f"# Live search loop v2 (probe trained on live half-A states): {args.tag}",
             f"- Model `{args.model}`, layer {args.layer}, half-A live states {stats['n_states']} "
             f"({stats['n_positive']} with both gold paragraphs), OOF AUROC on half A {stats['oof_auroc_half_a']:.3f}, "
             f"AUROC on half-B states {stats['auroc_half_b_states']:.3f}",
             f"- t_stop {stats['t_stop']:.3f} (F={args.target_f}), t_veto {stats['t_veto']:.3f} (V={args.veto_v}); "
             f"half-B N={len(items_b)}", "",
             "| Policy | EM | EM change vs agent [95% CI] | wins / losses vs agent | McNemar p | Mean searches | Both gold retrieved | Over-search |",
             "|---|---|---|---|---|---|---|---|"]
    for pol, R in results.items():
        em = np.mean([r["em"] for r in R.values()])
        turns = np.mean([r["turns"] for r in R.values()])
        both = np.mean([r["gold_both_retrieved"] for r in R.values()])
        over = np.mean([r["over_searched"] for r in R.values()])
        if pol == "agent":
            lines.append(f"| agent | {em:.3f} | – | – | – | {turns:.2f} | {both:.3f} | {over:.3f} |")
        else:
            d, lo, hi, w, l, p = paired(results["agent"], R, rng)
            lines.append(f"| {pol} | {em:.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {w} / {l} | {p:.3g} | {turns:.2f} | "
                         f"{both:.3f} | {over:.3f} |")
    md = "\n".join(lines) + "\n"
    open(os.path.join(out_dir, "live2_summary.md"), "w").write(md)
    json.dump({"tag": args.tag, "model": args.model, "layer": args.layer, **stats}, open(os.path.join(out_dir, "live2_meta.json"), "w"), indent=2)
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
