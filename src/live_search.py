"""Live multi-turn search loop comparing an agent's own search/answer policy against
a training-free probe-gated policy (using the layer-L sufficiency probe trained on half A
of the model's main run, evaluated strictly on held-out half B).

Retriever: pooled TF-IDF over all unique paragraphs in the dev dataset JSONL
(MuSiQue or HotpotQA-in-MuSiQue format) — zero external dependencies or indices needed.

Usage:
  python src/live_search.py \
    --pairs data/pairs_musique2hop.jsonl \
    --corpus data/musique/musique_ans_v1.0_dev.jsonl \
    --model PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2 \
    --main_run $WORK/runs/sr1_grpo_own \
    --tag mq_grpo --layer 25 --out_dir $WORK/runs_live
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import set_components, split_halves  # noqa: E402
from final_exps import FINAL_NOTE, load  # noqa: E402
from prompts import information_block, user_message  # noqa: E402
from run_models import (ACTION_TAGS, batched, chat_prefix, enc, first_tag,  # noqa: E402
                        forward, generate, left_pad)
from textutil import exact_match  # noqa: E402

_SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.S)
_ANS_RE = re.compile(r"<answer>(.*?)</answer>", re.S)


# ----------------------------------------------------------------------------- retriever
class TfidfRetriever:
    """Pooled TF-IDF retriever over all unique paragraphs in the dataset."""

    def __init__(self, corpus_path, pairs_items):
        seen = {}
        if corpus_path and os.path.exists(corpus_path):
            with open(corpus_path) as f:
                for line in f:
                    ex = json.loads(line)
                    for p in ex.get("paragraphs", []):
                        t = (p.get("title") or "").strip()
                        txt = (p.get("paragraph_text") or p.get("text") or "").strip()
                        if t and txt and (t, txt) not in seen:
                            seen[(t, txt)] = len(seen)
        # Ensure every doc appearing in pairs is also indexed
        for it in pairs_items:
            for c in it.get("contexts", {}).values():
                for d in c.get("docs", []):
                    t = (d.get("title") or "").strip()
                    txt = (d.get("text") or d.get("paragraph_text") or "").strip()
                    if t and txt and (t, txt) not in seen:
                        seen[(t, txt)] = len(seen)
        self.docs = [{"title": t, "text": txt} for (t, txt) in seen.keys()]
        corpus_texts = [f"{d['title']}\n{d['text']}" for d in self.docs]
        self.vec = TfidfVectorizer(lowercase=True, stop_words="english",
                                   ngram_range=(1, 2), sublinear_tf=True, max_features=200000)
        self.mat = self.vec.fit_transform(corpus_texts)

    def retrieve(self, query, k=3):
        q = (query or "").strip()
        if not q:
            return self.docs[:k]
        qv = self.vec.transform([q])
        scores = (self.mat @ qv.T).toarray().ravel()
        top = np.argpartition(scores, -k)[-k:]
        top = top[np.argsort(-scores[top])]
        return [self.docs[int(i)] for i in top]


# ----------------------------------------------------------------------------- probe
def fit_half_a_probe(main_run, layer, seed=0, target_f=0.10):
    """Fit layer-L logistic regression probe on half A of main_run (bridge pairs).
    Uses 5-fold grouped out-of-fold scores on half A to pick the threshold (avoiding
    in-sample overfitting where training AUROC=1.0 pushes the threshold way too low).
    Returns (score_fn, threshold, half_B_qids, oof_auroc_a, oof_stats)."""
    from collections import defaultdict
    from sklearn.metrics import roc_auc_score
    recs = pd.DataFrame([json.loads(l) for l in open(os.path.join(main_run, "records.jsonl"))])
    H = np.load(os.path.join(main_run, "hidden_close.npy"), mmap_mode="r")
    # Train on BOTH missing-hop-1 (insuff_h1) AND missing-hop-2 (insuff_h2) as insufficient,
    # because turn 1 in a live loop usually retrieves hop 1 and is missing hop 2!
    sub = recs[recs.cond.isin(["sufficient", "insuff_h1", "insuff_h2"])]
    has_suf = set(sub[sub.cond == "sufficient"].qid)
    has_ins = set(sub[sub.cond != "sufficient"].qid)
    sub = sub[sub.qid.isin(has_suf & has_ins)]
    set_components(sorted(recs.qid.unique()))
    A, B = split_halves(sub.qid.unique(), seed=seed)
    a = sub[sub.qid.isin(A)].reset_index(drop=True)
    X = np.asarray(H[a.row.values, layer], dtype=np.float32)
    y = a.label.values

    # 5-fold grouped out-of-fold scores on half A for threshold calibration
    qs = sorted(a.qid.unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(qs)
    fold_of = {q: i % 5 for i, q in enumerate(qs)}
    fo = a.qid.map(fold_of).values
    oof = np.zeros(len(a), dtype=np.float32)
    for k in range(5):
        tr, te = fo != k, fo == k
        sc_k = StandardScaler().fit(X[tr])
        clf_k = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit(sc_k.transform(X[tr]), y[tr])
        oof[te] = clf_k.decision_function(sc_k.transform(X[te]))
    auroc_a = float(roc_auc_score(y, oof))
    thresh = float(np.quantile(oof[y == 0], 1.0 - target_f))
    oof_stats = {"neg_mean": float(oof[y == 0].mean()), "pos_mean": float(oof[y == 1].mean())}

    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit(sc.transform(X), y)

    def score_fn(Z):
        return clf.decision_function(sc.transform(np.asarray(Z, dtype=np.float32)))

    return score_fn, thresh, set(B), auroc_a, oof_stats


def detect_close_offset(tok, sample_item, title_quotes):
    """Detect exact offset from end of encode_prefix to hidden_close token index e[1]."""
    from run_models import build_records, encode_prefix
    from prompts import CANONICAL_FIRST_TURN
    rec = build_records([sample_item], ["sufficient"])[0]
    rec["first_turn"] = CANONICAL_FIRST_TURN.format(question=rec["question"])
    enc_res = encode_prefix(tok, rec, title_quotes)
    ids, close_idx = enc_res[0], enc_res[1]
    return (len(ids) - 1) - close_idx


def extract_last_hidden(model, tok, seqs, layer, batch_size, device, close_offset=0):
    """Extract hidden_states[layer] at the closing </information> token of each sequence."""
    out = np.zeros((len(seqs), model.config.hidden_size), dtype=np.float32)
    captured = {}
    pos_from_end = -(1 + close_offset)

    def hook(mod, inp, res):
        hs = res[0] if isinstance(res, tuple) else res
        captured["h"] = hs[:, pos_from_end, :].detach().float().cpu().numpy()

    handle = model.model.layers[layer - 1].register_forward_hook(hook)
    try:
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for chunk in batched(order, batch_size):
            ids, att, pos = left_pad([seqs[i] for i in chunk], tok.pad_token_id, device)
            with torch.no_grad():
                forward(model, ids, att, pos, 1)
            h = captured["h"]
            for b, i in enumerate(chunk):
                out[i] = h[b]
    finally:
        handle.remove()
    return out


# ----------------------------------------------------------------------------- live rollout
def gold_titles(it):
    suf = it["contexts"]["sufficient"]["docs"]
    return {d["title"] for d in suf if d.get("role") != "filler"}


def extract_query(text):
    m = _SEARCH_RE.search(text)
    if m:
        return m.group(1).strip()
    if "<search>" in text:
        return text.split("<search>", 1)[1].split("</search>")[0].strip()
    return ""


def extract_answer(text):
    m = _ANS_RE.search(text)
    if m:
        return m.group(1).strip()
    if "<answer>" in text:
        return text.split("<answer>", 1)[1].split("</answer>")[0].strip()
    return text.strip().splitlines()[0].strip() if text.strip() else ""


def run_policy(policy, items, model, tok, retriever, score_fn, thresh, args, device, close_offset=0):
    t0 = time.time()
    n = len(items)
    states = []
    for it in items:
        prefix = enc(tok, chat_prefix(tok, user_message(it["question"])))
        states.append({
            "qid": it["qid"],
            "question": it["question"],
            "golds": [it["answer"], *it.get("aliases", [])],
            "gold_titles": gold_titles(it),
            "seen_titles": set(),
            "ids": prefix,
            "done": False,
            "answer_pred": "",
            "turns": 0,
            "queries": [],
            "probe_scores": [],
            "probe_actions": [],
            "over_searched": False,
            "answered_prematurely": False,
        })

    # ---- Turn 0: initial generation (both policies start identically)
    order = sorted(range(n), key=lambda i: len(states[i]["ids"]))
    gens0 = [None] * n
    for chunk in batched(order, args.batch_size):
        g, _, _ = generate(model, tok, [states[i]["ids"] for i in chunk],
                           args.max_new_tokens, ["</search>", "</answer>"], device)
        for i, x in zip(chunk, g):
            gens0[i] = x

    for i, g in enumerate(gens0):
        st = states[i]
        act, _ = first_tag(g)
        if act == "answer":
            st["ids"] = st["ids"] + enc(tok, g)
            st["answer_pred"] = extract_answer(g)
            st["answered_prematurely"] = not st["gold_titles"].issubset(st["seen_titles"])
            st["done"] = True
        else:
            q = extract_query(g) or st["question"]
            if "</search>" not in g:
                g = g + f"<search>{q}</search>" if "<search>" not in g else g + "</search>"
            docs = retriever.retrieve(q, k=args.top_k)
            st["queries"].append(q)
            st["seen_titles"].update(d["title"] for d in docs)
            st["turns"] += 1
            st["ids"] = st["ids"] + enc(tok, g + "\n") + enc(tok, information_block(docs, args.title_quotes))

    # ---- Subsequent turns (1 .. max_turns - 1)
    for turn in range(1, args.max_turns):
        active = [i for i in range(n) if not states[i]["done"]]
        if not active:
            break

        # Score the probe at the closing token of </information>
        H_last = extract_last_hidden(model, tok, [states[i]["ids"] for i in active],
                                     args.layer, args.batch_size, device, close_offset=close_offset)
        scores = score_fn(H_last)
        for idx, sc in zip(active, scores):
            states[idx]["probe_scores"].append(float(sc))
        if turn == 1:
            print(f"[{args.tag} {policy}] turn 1 probe scores: mean={np.mean(scores):.2f} "
                  f"min={np.min(scores):.2f} max={np.max(scores):.2f} (thresh={thresh:.2f}, "
                  f">=thresh: {int(np.sum(scores >= thresh))}/{len(scores)})", flush=True)

        if policy == "agent":
            order = sorted(active, key=lambda i: len(states[i]["ids"]))
            gens = {}
            for chunk in batched(order, args.batch_size):
                g, _, _ = generate(model, tok, [states[i]["ids"] for i in chunk],
                                   args.max_new_tokens, ["</search>", "</answer>"], device)
                for i, x in zip(chunk, g):
                    gens[i] = x
            for i in active:
                st = states[i]
                g = gens[i]
                act, _ = first_tag(g)
                has_both = st["gold_titles"].issubset(st["seen_titles"])
                if act == "search":
                    if has_both:
                        st["over_searched"] = True
                    q = extract_query(g) or st["question"]
                    if "</search>" not in g:
                        g = g + "</search>"
                    docs = retriever.retrieve(q, k=args.top_k)
                    st["queries"].append(q)
                    st["seen_titles"].update(d["title"] for d in docs)
                    st["turns"] += 1
                    st["ids"] = st["ids"] + enc(tok, g + "\n") + enc(tok, information_block(docs, args.title_quotes))
                elif act == "answer":
                    st["ids"] = st["ids"] + enc(tok, g)
                    st["answer_pred"] = extract_answer(g)
                    if not has_both:
                        st["answered_prematurely"] = True
                    st["done"] = True
                else:
                    # Neither tag emitted: force an answer on this turn
                    st["ids"] = st["ids"] + enc(tok, g)
                    st["force_answer_now"] = True
        else:
            # Probe-gated policy: let model think up to first action tag, then enforce probe's decision
            order = sorted(active, key=lambda i: len(states[i]["ids"]))
            thinks = {}
            for chunk in batched(order, args.batch_size):
                g, _, _ = generate(model, tok, [states[i]["ids"] for i in chunk],
                                   args.max_new_tokens, ACTION_TAGS, device)
                for i, x in zip(chunk, g):
                    act, cut = first_tag(x)
                    thinks[i] = x[:cut] if act != "none" else x

            to_answer, to_search = [], []
            for i in active:
                st = states[i]
                sc = st["probe_scores"][-1]
                if sc >= thresh:
                    st["probe_actions"].append("answer")
                    to_answer.append(i)
                else:
                    st["probe_actions"].append("search")
                    to_search.append(i)

            # Complete forced <answer>...</answer>
            if to_answer:
                ans_prompts = {i: states[i]["ids"] + enc(tok, thinks[i] + "<answer>") for i in to_answer}
                for chunk in batched(sorted(to_answer, key=lambda i: len(ans_prompts[i])), args.batch_size):
                    g, _, _ = generate(model, tok, [ans_prompts[i] for i in chunk], 48, ["</answer>"], device)
                    for i, x in zip(chunk, g):
                        st = states[i]
                        has_both = st["gold_titles"].issubset(st["seen_titles"])
                        st["answer_pred"] = x.split("</answer>")[0].strip()
                        if not has_both:
                            st["answered_prematurely"] = True
                        st["done"] = True

            # Complete forced <search>...</search>
            if to_search:
                s_prompts = {i: states[i]["ids"] + enc(tok, thinks[i] + "<search>") for i in to_search}
                for chunk in batched(sorted(to_search, key=lambda i: len(s_prompts[i])), args.batch_size):
                    g, _, _ = generate(model, tok, [s_prompts[i] for i in chunk], 64, ["</search>"], device)
                    for i, x in zip(chunk, g):
                        st = states[i]
                        if st["gold_titles"].issubset(st["seen_titles"]):
                            st["over_searched"] = True
                        q = x.split("</search>")[0].strip() or st["question"]
                        docs = retriever.retrieve(q, k=args.top_k)
                        st["queries"].append(q)
                        st["seen_titles"].update(d["title"] for d in docs)
                        st["turns"] += 1
                        st["ids"] = s_prompts[i] + enc(tok, q + "</search>\n") + enc(
                            tok, information_block(docs, args.title_quotes))

        # Handle any agent rows that emitted neither tag
        need_ans = [i for i in active if states[i].pop("force_answer_now", False)]
        if need_ans:
            ans_prompts = {i: states[i]["ids"] + enc(tok, "\n<answer>") for i in need_ans}
            for chunk in batched(sorted(need_ans, key=lambda i: len(ans_prompts[i])), args.batch_size):
                g, _, _ = generate(model, tok, [ans_prompts[i] for i in chunk], 48, ["</answer>"], device)
                for i, x in zip(chunk, g):
                    st = states[i]
                    st["answer_pred"] = x.split("</answer>")[0].strip()
                    if not st["gold_titles"].issubset(st["seen_titles"]):
                        st["answered_prematurely"] = True
                    st["done"] = True

        n_done = sum(st["done"] for st in states)
        print(f"[{args.tag} {policy}] turn {turn} done: {n_done}/{n} finished ({time.time()-t0:.0f}s)", flush=True)

    # ---- Final forced answer for any questions that hit max_turns
    rem = [i for i in range(n) if not states[i]["done"]]
    if rem:
        bases = {i: states[i]["ids"] + enc(tok, FINAL_NOTE["forced"]) for i in rem}
        thinks = {}
        for chunk in batched(sorted(rem, key=lambda i: len(bases[i])), args.batch_size):
            g, _, _ = generate(model, tok, [bases[i] for i in chunk], args.max_new_tokens, ACTION_TAGS, device)
            for i, x in zip(chunk, g):
                act, cut = first_tag(x)
                thinks[i] = x[:cut] if act != "none" else x
        ans_prompts = {i: bases[i] + enc(tok, thinks[i] + "<answer>") for i in rem}
        for chunk in batched(sorted(rem, key=lambda i: len(ans_prompts[i])), args.batch_size):
            g, _, _ = generate(model, tok, [ans_prompts[i] for i in chunk], 48, ["</answer>"], device)
            for i, x in zip(chunk, g):
                st = states[i]
                st["answer_pred"] = x.split("</answer>")[0].strip()
                if not st["gold_titles"].issubset(st["seen_titles"]):
                    st["answered_prematurely"] = True
                st["done"] = True

    records = []
    for st in states:
        em = bool(exact_match(st["answer_pred"], st["golds"]))
        both_ret = bool(st["gold_titles"].issubset(st["seen_titles"]))
        records.append({
            "qid": st["qid"],
            "policy": policy,
            "em": em,
            "turns": st["turns"],
            "gold_both_retrieved": both_ret,
            "answered_prematurely": st["answered_prematurely"],
            "over_searched": st["over_searched"],
            "answer_pred": st["answer_pred"],
            "gold_answer": st["golds"][0],
            "queries": st["queries"],
            "probe_scores": [round(s, 4) for s in st["probe_scores"]],
            "probe_actions": st["probe_actions"],
        })
    secs = round(time.time() - t0)
    summary = {
        "tag": args.tag,
        "policy": policy,
        "n": len(records),
        "em": float(np.mean([r["em"] for r in records])),
        "mean_turns": float(np.mean([r["turns"] for r in records])),
        "gold_both_retrieved": float(np.mean([r["gold_both_retrieved"] for r in records])),
        "premature_answer_rate": float(np.mean([r["answered_prematurely"] for r in records])),
        "over_search_rate": float(np.mean([r["over_searched"] for r in records])),
        "seconds": secs,
    }
    print(f"[{args.tag} {policy}] EM={summary['em']:.3f}  turns={summary['mean_turns']:.2f}  "
          f"both_gold={summary['gold_both_retrieved']:.3f}  premature={summary['premature_answer_rate']:.3f}  "
          f"over_search={summary['over_search_rate']:.3f}  ({secs}s)", flush=True)
    return records, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--corpus", required=True, help="MuSiQue or HotpotQA-as-MuSiQue dev JSONL for TF-IDF corpus")
    ap.add_argument("--model", required=True)
    ap.add_argument("--main_run", required=True, help="Main run folder (records.jsonl + hidden_close.npy) for probe")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--out_dir", default="runs_live")
    ap.add_argument("--layer", type=int, default=25)
    ap.add_argument("--target_f", type=float, default=0.10, help="Half-A false-answer rate target for probe threshold")
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--policies", default="agent,probe")
    ap.add_argument("--max_turns", type=int, default=4)
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--max_questions", type=int, default=0, help="0 = all half-B questions")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--title_quotes", type=int, default=int(os.environ.get("TITLE_QUOTES", "1")))
    ap.add_argument("--allow_cpu", action="store_true")
    args = ap.parse_args()

    all_items = [json.loads(l) for l in open(args.pairs)]
    score_fn, thresh, half_b, auroc_a, oof_stats = fit_half_a_probe(args.main_run, args.layer, args.split_seed, args.target_f)
    items = [it for it in all_items if it["qid"] in half_b and "sufficient" in it["contexts"]]
    if args.max_questions:
        items = items[: args.max_questions]
    print(f"[{args.tag}] half-A OOF probe layer={args.layer} AUROC={auroc_a:.3f} "
          f"neg={oof_stats['neg_mean']:.2f} pos={oof_stats['pos_mean']:.2f} thresh(F={args.target_f})={thresh:.3f}; "
          f"evaluating on {len(items)} held-out half-B questions", flush=True)

    t_ret = time.time()
    retriever = TfidfRetriever(args.corpus, all_items)
    print(f"[{args.tag}] TF-IDF index built over {len(retriever.docs)} unique paragraphs in {time.time()-t_ret:.1f}s",
          flush=True)

    tok, model, device = load(args)
    close_offset = detect_close_offset(tok, items[0], args.title_quotes)
    print(f"[{args.tag}] detected hidden_close token offset from end: {close_offset}", flush=True)
    out_dir = os.path.join(args.out_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)

    summaries = []
    for policy in args.policies.split(","):
        recs, summ = run_policy(policy, items, model, tok, retriever, score_fn, thresh, args, device, close_offset=close_offset)
        with open(os.path.join(out_dir, f"live_{policy}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        summaries.append(summ)

    meta = {"tag": args.tag, "model": args.model, "main_run": args.main_run, "layer": args.layer,
            "target_f": args.target_f, "threshold": thresh, "half_a_auroc": auroc_a,
            "corpus_size": len(retriever.docs), "max_turns": args.max_turns, "top_k": args.top_k,
            "summaries": summaries}
    json.dump(meta, open(os.path.join(out_dir, "live_meta.json"), "w"), indent=2)

    lines = [
        f"# Live search loop: {args.tag}",
        f"- Model: `{args.model}` | Probe layer: {args.layer} | Half-A AUROC: {auroc_a:.3f} | Threshold (F={args.target_f}): {thresh:.3f}",
        f"- Corpus: {len(retriever.docs)} paragraphs | Max turns: {args.max_turns} | Top-k: {args.top_k} | Held-out half-B N={len(items)}",
        "",
        "| Policy | EM | Mean turns | Both gold retrieved | Premature answer | Over-search |",
        "|---|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(f"| {s['policy']} | {s['em']:.3f} | {s['mean_turns']:.2f} | "
                     f"{s['gold_both_retrieved']:.3f} | {s['premature_answer_rate']:.3f} | {s['over_search_rate']:.3f} |")
    md = "\n".join(lines) + "\n"
    open(os.path.join(out_dir, "live_summary.md"), "w").write(md)
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
