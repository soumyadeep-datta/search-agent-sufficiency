"""Post-midterm experiments (GPU). Three modes, all with the main protocol (model-written first turn,
evidence injected in Search-R1 format):

  final       The agent is told it has no searches left. Two variants per context:
                idk    : "... if the documents are not enough, write <answer> I don't know </answer>"
                forced : "... give your final answer" (no abstain option)
              Records the action, idk_lp = log P(" I don't know </answer>" | ... <answer>), the answer text,
              whether it is an abstention, and exact match.

  steer       Causal test of the probe direction. A probe is trained on the model's own main run (layer L,
              half A of the questions). On half-B bridge pairs, the agent's reasoning is regenerated once with
              no intervention; then the decision margin log P(<answer>) - log P(<search>) is rescored with the
              hidden state at layer L shifted along the probe direction (or a random direction of the same size)
              at the evidence tokens ("evidence") or at the evidence and every later token ("after").
              The shift moves an incomplete context toward "complete" (+) and a complete one toward
              "incomplete" (-) by k times the mean gap between the two on half A.

  closedbook  Each question with no documents: forced "<think> ... </think>\n<answer>", greedy, exact match.

Usage:
  python src/final_exps.py final      --pairs P --model M --tag T --out_dir runs_final
  python src/final_exps.py steer      --pairs P --model M --tag T --out_dir runs_final --main_run runs/inst_own
  python src/final_exps.py closedbook --pairs P --model M --tag T --out_dir runs_final
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import CANONICAL_FIRST_TURN, information_block, user_message  # noqa: E402
from run_models import (ACTION_TAGS, batched, build_records, chat_prefix, enc, encode_prefix,  # noqa: E402
                        first_tag, generate, lcp, left_pad, forward, sampled_first_turns)
from textutil import exact_match  # noqa: E402

FINAL_NOTE = {
    "idk": ("You have reached the search limit and cannot search again. Give your final answer now inside "
            "<answer> and </answer>. If the documents do not contain enough information to answer the "
            "question, write <answer> I don't know </answer>.\n\n"),
    "forced": ("You have reached the search limit and cannot search again. Give your final answer now inside "
               "<answer> and </answer>.\n\n"),
}
IDK_TEXT = " I don't know </answer>"
_IDK_RE = re.compile(r"\b(i\s*do\s*n[o']?t\s*know|unknown|not\s+enough\s+information|cannot\s+(be\s+)?(determine|answer)"
                     r"|can't\s+(be\s+)?(determine|answer)|insufficient|no\s+information|not\s+mentioned|unanswerable)\b",
                     re.I)


def is_idk(text):
    return bool(_IDK_RE.search(text or ""))


# ----------------------------------------------------------------------------- model loading
def load(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("CUDA is not available. Set CUDA_VISIBLE_DEVICES to a free GPU.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    try:
        tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    except (OSError, ValueError):
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    return tok, model.to(device).eval(), device


def first_turns(model, tok, items, recs, args, device):
    if args.first_turn == "sampled":
        ft = sampled_first_turns(model, tok, items, args, device)
    for r in recs:
        if args.first_turn == "sampled":
            r["first_turn"], r["first_turn_fallback"] = ft[r["qid"]]
        else:
            r["first_turn"], r["first_turn_fallback"] = CANONICAL_FIRST_TURN.format(question=r["question"]), False


def seq_logprob(model, tok, bases, conts, args, device):
    """log P(cont_i | base_i) for token-id lists."""
    out = [None] * len(bases)
    order = sorted(range(len(bases)), key=lambda i: len(bases[i]) + len(conts[i]))
    for chunk in batched(order, args.batch_size):
        seqs = [bases[i] + conts[i] for i in chunk]
        ids, att, pos = left_pad(seqs, tok.pad_token_id, device)
        keep = max(len(conts[i]) for i in chunk) + 1
        with torch.no_grad():
            lp = torch.log_softmax(forward(model, ids, att, pos, keep).logits[:, -keep:, :].float(), -1)
        for b, i in enumerate(chunk):
            n = len(conts[i])
            tgt = torch.tensor(conts[i], device=lp.device)
            out[i] = lp[b, -(n + 1):-1, :].gather(1, tgt[:, None]).sum().item()
    return out


# ----------------------------------------------------------------------------- final turn
def run_final(args):
    t0 = time.time()
    tok, model, device = load(args)
    items = [json.loads(l) for l in open(args.pairs)]
    if args.max_questions:
        items = items[: args.max_questions]
    recs = build_records(items, args.conds.split(","))
    first_turns(model, tok, items, recs, args, device)
    enc_out = [encode_prefix(tok, r, args.title_quotes) for r in recs]
    prefix = [e[0] for e in enc_out]
    out_dir = os.path.join(args.out_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[{args.tag}] final-turn: {len(recs)} contexts", flush=True)
    if args.save_hidden:
        from run_models import hidden_states
        cfg = model.config
        shape = (len(recs), cfg.num_hidden_layers + 1, cfg.hidden_size)
        Hc = np.lib.format.open_memmap(os.path.join(out_dir, "hidden_close.npy"), mode="w+", dtype=np.float16, shape=shape)
        Hm = np.lib.format.open_memmap(os.path.join(out_dir, "hidden_mean.npy"), mode="w+", dtype=np.float16, shape=shape)
        hidden_states(model, tok, prefix, [e[1] for e in enc_out], [e[2] for e in enc_out], args, device, Hc, Hm)
        Hc.flush(); Hm.flush()
        print(f"[{args.tag}] hidden states saved {time.time()-t0:.0f}s", flush=True)

    rows = []
    for variant in args.variants.split(","):
        base = [p + enc(tok, FINAL_NOTE[variant]) for p in prefix]
        gens = [None] * len(recs)
        order = sorted(range(len(recs)), key=lambda i: len(base[i]))
        for chunk in batched(order, args.batch_size):
            g, _, _ = generate(model, tok, [base[i] for i in chunk], args.max_new_tokens, ACTION_TAGS, device)
            for i, x in zip(chunk, g):
                gens[i] = x
        acts, cuts = zip(*[first_tag(g) for g in gens])
        gpre = [gens[i][: cuts[i]] if acts[i] != "none" else gens[i] for i in range(len(recs))]
        ans_base = [base[i] + enc(tok, gpre[i] + "<answer>") for i in range(len(recs))]
        idk_lp = seq_logprob(model, tok, ans_base, [enc(tok, IDK_TEXT)] * len(recs), args, device)
        answers = [None] * len(recs)
        for chunk in batched(sorted(range(len(recs)), key=lambda i: len(ans_base[i])), args.batch_size):
            g, _, _ = generate(model, tok, [ans_base[i] for i in chunk], 48, ["</answer>"], device)
            for i, x in zip(chunk, g):
                answers[i] = x.split("</answer>")[0].strip()
        for i, r in enumerate(recs):
            rows.append({"row": i, "qid": r["qid"], "cond": r["cond"], "label": r["label"], "variant": variant,
                         "action": acts[i], "idk_lp": idk_lp[i], "answer_pred": answers[i],
                         "abstain": is_idk(answers[i]), "em": bool(exact_match(answers[i], r["golds"])),
                         "first_turn_fallback": r["first_turn_fallback"], "gen": gens[i][:600]})
        print(f"[{args.tag}] variant {variant} done {time.time()-t0:.0f}s  "
              f"abstain rate {np.mean([x['abstain'] for x in rows if x['variant']==variant]):.3f}", flush=True)
    with open(os.path.join(out_dir, "final_records.jsonl"), "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    json.dump({"model": args.model, "tag": args.tag, "mode": "final", "variants": args.variants,
               "first_turn": args.first_turn, "notes": FINAL_NOTE, "seconds": round(time.time() - t0)},
              open(os.path.join(out_dir, "final_meta.json"), "w"), indent=1)


# ----------------------------------------------------------------------------- steering
class Steer:
    """Adds coef[b] * u at masked positions of one decoder layer's output."""

    def __init__(self, layer_module, u):
        self.u, self.mask, self.coef = u, None, None
        self.h = layer_module.register_forward_hook(self.hook)

    def hook(self, module, inp, out):
        if self.mask is None:
            return out
        hs = out[0] if isinstance(out, tuple) else out
        add = (self.coef[:, None, None].float() * self.mask[:, :, None].float()) * self.u[None, None, :].float()
        hs = hs + add.to(device=hs.device, dtype=hs.dtype)   # keep the layer output in the model's dtype (bf16)
        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs


def probe_direction(main_run, layer, pairs_path, seed=0):
    """Train the layer-L probe on half A of the main run (bridge pairs); return unit direction (raw space),
    the mean projection gap between sufficient and insufficient on half A, and the half-B question set."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from analyze import set_components, split_halves
    recs = pd.DataFrame([json.loads(l) for l in open(os.path.join(main_run, "records.jsonl"))])
    H = np.load(os.path.join(main_run, "hidden_close.npy"), mmap_mode="r")
    sub = recs[recs.cond.isin(["sufficient", "insuff_h1"])]
    both = sub.groupby("qid").cond.nunique()
    sub = sub[sub.qid.isin(set(both[both == 2].index))]
    set_components(sorted(recs.qid.unique()))
    A, B = split_halves(sub.qid.unique(), seed=seed)
    a = sub[sub.qid.isin(A)]
    X = np.asarray(H[a.row.values, layer], dtype=np.float32)
    y = a.label.values
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(X), y)
    w = clf.coef_[0] / sc.scale_
    u = w / np.linalg.norm(w)
    proj = X @ u
    gap = float(proj[y == 1].mean() - proj[y == 0].mean())
    return u.astype(np.float32), gap, set(B), float(np.std(proj))


def run_steer(args):
    t0 = time.time()
    u_np, gap, B, proj_sd = probe_direction(args.main_run, args.layer, args.pairs, args.split_seed)
    print(f"[{args.tag}] probe direction at layer {args.layer}: half-A gap {gap:.3f} (proj sd {proj_sd:.3f})", flush=True)
    tok, model, device = load(args)
    items = [json.loads(l) for l in open(args.pairs)]
    items = [it for it in items if it["qid"] in B and "insuff_h1" in it["contexts"]]
    if args.max_questions:
        items = items[: args.max_questions]
    recs = build_records(items, ["sufficient", "insuff_h1"])
    first_turns(model, tok, items, recs, args, device)
    enc_out = [encode_prefix(tok, r, args.title_quotes) for r in recs]
    prefix = [e[0] for e in enc_out]
    spans = [sorted(set(e[2]) | {e[1]}) for e in enc_out]          # evidence tokens + closing token
    print(f"[{args.tag}] steering on {len(recs)} half-B contexts", flush=True)

    # baseline reasoning, no intervention
    gens = [None] * len(recs)
    for chunk in batched(sorted(range(len(recs)), key=lambda i: len(prefix[i])), args.batch_size):
        g, _, _ = generate(model, tok, [prefix[i] for i in chunk], args.max_new_tokens, ACTION_TAGS, device)
        for i, x in zip(chunk, g):
            gens[i] = x
    acts, cuts = zip(*[first_tag(g) for g in gens])
    gpre = [gens[i][: cuts[i]] if acts[i] != "none" else gens[i] for i in range(len(recs))]

    layers = model.model.layers
    steer = Steer(layers[args.layer - 1], torch.tensor(u_np, device=device))   # hidden_states[L] = output of layer L-1
    rng = np.random.default_rng(1)
    r_dir = rng.standard_normal(len(u_np)).astype(np.float32)
    r_dir /= np.linalg.norm(r_dir)
    dirs = {"probe": torch.tensor(u_np, device=device), "random": torch.tensor(r_dir, device=device)}

    def margins(direction, k, scope):
        out = [None] * len(recs)
        pairs = []
        for i in range(len(recs)):
            a = prefix[i] + enc(tok, gpre[i] + "<answer>")
            s = prefix[i] + enc(tok, gpre[i] + "<search>")
            pairs.append((i, a, s, lcp(a, s)))
        pairs.sort(key=lambda x: len(x[1]))
        for chunk in batched(pairs, max(1, args.batch_size // 2)):
            seqs, meta = [], []
            for (i, a, s, L) in chunk:
                seqs += [a, s]; meta += [(i, 0, L), (i, 1, L)]
            ids, att, pos = left_pad(seqs, tok.pad_token_id, device)
            T = ids.shape[1]
            mask = torch.zeros((len(seqs), T), dtype=torch.bool, device=device)
            coef = torch.zeros(len(seqs), device=device)
            for b, (sq, m) in enumerate(zip(seqs, meta)):
                i = m[0]
                off = T - len(sq)
                if k != 0:
                    if scope == "evidence":
                        mask[b, [off + p for p in spans[i]]] = True
                    else:
                        mask[b, off + spans[i][0]:] = True
                    sign = 1.0 if recs[i]["label"] == 0 else -1.0   # push incomplete up, complete down
                    coef[b] = sign * k * gap
            steer.u, steer.mask, steer.coef = direction, (mask if k != 0 else None), coef
            n_tok = [len(sq) - m[2] for sq, m in zip(seqs, meta)]
            keep = max(n_tok) + 1
            with torch.no_grad():
                lp = torch.log_softmax(forward(model, ids, att, pos, keep).logits[:, -keep:, :].float(), -1)
            vals = {}
            for b, (sq, m) in enumerate(zip(seqs, meta)):
                n = n_tok[b]
                tgt = torch.tensor(sq[-n:], device=lp.device)
                vals[(m[0], m[1])] = lp[b, -(n + 1):-1, :].gather(1, tgt[:, None]).sum().item()
            for (i, a, s, L) in chunk:
                out[i] = vals[(i, 0)] - vals[(i, 1)]
        steer.mask = None
        return out

    rows = []
    base = margins(dirs["probe"], 0, "evidence")
    for i, r in enumerate(recs):
        rows.append({"qid": r["qid"], "cond": r["cond"], "label": r["label"], "action": acts[i],
                     "direction": "none", "k": 0, "scope": "none", "margin": base[i]})
    for scope in args.scopes.split(","):
        for dname in ("probe", "random"):
            for k in [float(x) for x in args.ks.split(",")]:
                m = margins(dirs[dname], k, scope)
                for i, r in enumerate(recs):
                    rows.append({"qid": r["qid"], "cond": r["cond"], "label": r["label"], "action": acts[i],
                                 "direction": dname, "k": k, "scope": scope, "margin": m[i]})
                d = np.array(m, float) - np.array(base, float)
                sgn = np.array([1 if r["label"] == 0 else -1 for r in recs])
                print(f"[{args.tag}] {scope:8s} {dname:6s} k={k}: mean toward-flip shift {np.nanmean(d*sgn):+.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    out_dir = os.path.join(args.out_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "steer_records.jsonl"), "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    json.dump({"model": args.model, "tag": args.tag, "mode": "steer", "layer": args.layer, "gap": gap,
               "proj_sd": proj_sd, "ks": args.ks, "scopes": args.scopes, "main_run": args.main_run,
               "n_contexts": len(recs), "seconds": round(time.time() - t0)},
              open(os.path.join(out_dir, "steer_meta.json"), "w"), indent=1)


# ----------------------------------------------------------------------------- closed book
def run_closedbook(args):
    t0 = time.time()
    tok, model, device = load(args)
    items = [json.loads(l) for l in open(args.pairs)]
    if args.max_questions:
        items = items[: args.max_questions]
    turn = "<think> I will answer from my own knowledge without searching. </think>\n<answer>"
    bases = [enc(tok, chat_prefix(tok, user_message(it["question"])) + turn) for it in items]
    answers = [None] * len(items)
    for chunk in batched(sorted(range(len(items)), key=lambda i: len(bases[i])), args.batch_size):
        g, _, _ = generate(model, tok, [bases[i] for i in chunk], 32, ["</answer>"], device)
        for i, x in zip(chunk, g):
            answers[i] = x.split("</answer>")[0].strip()
    out_dir = os.path.join(args.out_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    n_ok = 0
    with open(os.path.join(out_dir, "closedbook.jsonl"), "w") as f:
        for it, a in zip(items, answers):
            ok = bool(exact_match(a, [it["answer"], *it.get("aliases", [])]))
            n_ok += ok
            f.write(json.dumps({"qid": it["qid"], "answer_pred": a, "em": ok}) + "\n")
    print(f"[{args.tag}] closed-book EM {n_ok}/{len(items)} = {n_ok/len(items):.3f}  ({time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["final", "steer", "closedbook"])
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--out_dir", default="runs_final")
    ap.add_argument("--conds", default="sufficient,insuff_h1,insuff_h2")
    ap.add_argument("--variants", default="idk,forced")
    ap.add_argument("--first_turn", choices=["canonical", "sampled"], default="sampled")
    ap.add_argument("--title_quotes", type=int, default=int(os.environ.get("TITLE_QUOTES", "1")))
    ap.add_argument("--max_questions", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=384)
    ap.add_argument("--main_run", default=None, help="steer: the model's main run folder (records + hidden_close)")
    ap.add_argument("--layer", type=int, default=25)
    ap.add_argument("--ks", default="1,2")
    ap.add_argument("--scopes", default="evidence,after")
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--save_hidden", action="store_true", help="final: also save hidden states at </information>")
    ap.add_argument("--allow_cpu", action="store_true")
    args = ap.parse_args()
    if "HF_HOME" not in os.environ:
        print("WARNING: HF_HOME is not set; models will download to ~/.cache.", flush=True)
    {"final": run_final, "steer": run_steer, "closedbook": run_closedbook}[args.mode](args)


if __name__ == "__main__":
    main()
