"""Evidence-injection measurement for one model.

For every (question, condition) context it records:
  * hidden states at the token closing </information> (all layers) and the mean over the evidence span
  * the action the agent takes next (greedy reasoning until it writes <answer> or <search>)
  * decision margin = log P("<answer>") - log P("<search>") scored at the exact point the agent chose
  * why generation stopped (tag / eos / length), the answer text and exact match when it answers
  * a Yes/No answerability readout (logit Yes - logit No) from a separate prompt

Tokenization mirrors Search-R1 training: the model's turn and the <information> observation are tokenized
separately and concatenated as ids (search_r1/llm_agent/generation.py), and generated text after the
observation is tokenized on its own.

Usage (GPU):
  python src/run_models.py --pairs data/pairs_musique2hop.jsonl \
      --model Qwen/Qwen2.5-3B-Instruct --tag inst --out_dir runs --batch_size 16
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import CANONICAL_FIRST_TURN, YESNO_PROMPT, format_docs, information_block, user_message
from textutil import exact_match

CONDS_DEFAULT = "sufficient,insuff_h1,insuff_h2"


# ----------------------------------------------------------------------------- helpers
def chat_prefix(tok, content):
    if tok.chat_template:
        return tok.apply_chat_template([{"role": "user", "content": content}],
                                       add_generation_prompt=True, tokenize=False)
    return content


def enc(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def left_pad(seqs, pad_id, device):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s, dtype=torch.long)
        att[i, T - len(s):] = 1
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    return ids.to(device), att.to(device), pos.to(device)


def forward(model, ids, att, pos, keep, **kw):
    """Forward pass computing logits only for the last `keep` positions when the API supports it."""
    for name in ("logits_to_keep", "num_logits_to_keep"):
        try:
            return model(input_ids=ids, attention_mask=att, position_ids=pos, **{name: keep}, **kw)
        except TypeError:
            continue
    return model(input_ids=ids, attention_mask=att, position_ids=pos, **kw)


def eos_ids(tok):
    out = []
    for t in ("<|im_end|>", "<|endoftext|>", tok.eos_token):
        if t is None:
            continue
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id and i not in out:
            out.append(i)
    return out


def generate(model, tok, id_lists, max_new_tokens, stop_strings, device):
    """Greedy decoding with no repetition penalty (checkpoints ship repetition_penalty=1.05 in their
    generation_config; Search-R1 rollouts used none). Returns (texts, n_new_tokens, ended_with_eos)."""
    ids, att, _ = left_pad(id_lists, tok.pad_token_id, device)
    eos = eos_ids(tok)
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=att, do_sample=False, temperature=None, top_p=None,
                             top_k=None, repetition_penalty=1.0, max_new_tokens=max_new_tokens,
                             stop_strings=stop_strings, tokenizer=tok, eos_token_id=eos,
                             pad_token_id=tok.pad_token_id)
    texts, n_new, ended_eos = [], [], []
    stop_set = set(eos) | {tok.pad_token_id}
    for o in out:
        new = o[ids.shape[1]:].tolist()
        k = next((j for j, t in enumerate(new) if t in stop_set), None)
        n_new.append(len(new) if k is None else k)
        ended_eos.append(k is not None)
        texts.append(tok.decode(new[: n_new[-1]], skip_special_tokens=True))
    return texts, n_new, ended_eos


# The pilot showed checkpoints writing "<think]"/"[/think]"; accept the same quirk on action tags
# ("<answer]", "<search]") so a malformed bracket is not misread as "no action".
ACTION_TAGS = ["<answer>", "<search>", "<answer]", "<search]"]
_TAG_RE = re.compile(r"<(answer|search)[>\]]")


def first_tag(text):
    m = _TAG_RE.search(text)
    if not m:
        return "none", -1
    return m.group(1), m.start()


# ----------------------------------------------------------------------------- stages
def build_records(items, conds):
    recs = []
    for it in items:
        for c in conds:
            if c in it["contexts"]:
                ctx = it["contexts"][c]
                recs.append({"qid": it["qid"], "cond": c, "label": ctx["label"], "question": it["question"],
                             "golds": [it["answer"], *it.get("aliases", [])], "docs": ctx["docs"]})
    return recs


def encode_prefix(tok, r, title_quotes):
    """ids = tok(chat + first turn) + tok(observation); positions of the closing token and the evidence span."""
    a = enc(tok, chat_prefix(tok, user_message(r["question"])) + r["first_turn"])
    info = information_block(r["docs"], title_quotes)
    e = tok(info, add_special_tokens=False, return_offsets_mapping=True)
    offs = e["offset_mapping"]
    close_end = info.rfind("</information>") + len("</information>")
    span_start = info.find("<information>") + len("<information>")
    span_end = info.rfind("</information>")
    ci = max(k for k, (s, t) in enumerate(offs) if s < close_end)        # token holding the final '>'
    span = [k for k, (s, t) in enumerate(offs) if s >= span_start and t <= span_end and t > s]
    return a + e["input_ids"], len(a) + ci, [len(a) + k for k in span], len(e["input_ids"])


def sampled_first_turns(model, tok, items, args, device):
    """Model-generated first turn (greedy), one per question; falls back to canonical if no search call."""
    out = {}
    for chunk in batched(items, args.batch_size):
        texts, _, _ = generate(model, tok, [enc(tok, chat_prefix(tok, user_message(it["question"]))) for it in chunk],
                               256, ["</search>"], device)
        for it, g in zip(chunk, texts):
            j = g.find("</search>")
            if "<search>" in g and j >= 0:
                out[it["qid"]] = (g[: j + len("</search>")], False)
            else:
                out[it["qid"]] = (CANONICAL_FIRST_TURN.format(question=it["question"]), True)
    return out


def hidden_states(model, tok, prefix_ids, close_pos, spans, args, device, H_close, H_mean):
    order = sorted(range(len(prefix_ids)), key=lambda i: len(prefix_ids[i]))
    for chunk in batched(order, args.batch_size):
        ids, att, pos = left_pad([prefix_ids[i] for i in chunk], tok.pad_token_id, device)
        T = ids.shape[1]
        with torch.no_grad():
            hs = forward(model, ids, att, pos, 1, output_hidden_states=True).hidden_states
        for b, i in enumerate(chunk):
            off = T - len(prefix_ids[i])
            idx = torch.tensor([off + k for k in spans[i]], device=hs[0].device)
            H_close[i] = torch.stack([h[b, off + close_pos[i], :] for h in hs]).float().cpu().numpy().astype(np.float16)
            H_mean[i] = torch.stack([h[b, idx, :].float().mean(0) for h in hs]).cpu().numpy().astype(np.float16)
        del hs


def score_margins(model, tok, bases, gen_texts, args, device):
    """margin_i = log P(base_i + gen_i + '<answer>') - log P(base_i + gen_i + '<search>'),
    scored from the first token where the two sequences differ."""
    margins = [None] * len(bases)
    pairs = []
    for i, (b, g) in enumerate(zip(bases, gen_texts)):
        a, s = b + enc(tok, g + "<answer>"), b + enc(tok, g + "<search>")
        pairs.append((i, a, s, lcp(a, s)))
    pairs.sort(key=lambda x: len(x[1]))
    for chunk in batched(pairs, max(1, args.batch_size // 2)):
        seqs, meta = [], []
        for (i, a, s, L) in chunk:
            seqs += [a, s]; meta += [(i, 0, L), (i, 1, L)]
        ids, att, pos = left_pad(seqs, tok.pad_token_id, device)
        n_tok = [len(sq) - m[2] for sq, m in zip(seqs, meta)]
        keep = max(n_tok) + 1
        with torch.no_grad():
            logits = forward(model, ids, att, pos, keep).logits[:, -keep:, :].float()
        logp = torch.log_softmax(logits, dim=-1)
        lp = {}
        for b, (sq, m) in enumerate(zip(seqs, meta)):
            n = n_tok[b]
            tgt = torch.tensor(sq[-n:], device=logp.device)
            rows = logp[b, -(n + 1):-1, :]
            lp[(m[0], m[1])] = rows.gather(1, tgt[:, None]).sum().item()
        for (i, a, s, L) in chunk:
            margins[i] = lp[(i, 0)] - lp[(i, 1)]
    return margins


def yesno_margins(model, tok, recs, args, device):
    yes, no = enc(tok, "Yes")[0], enc(tok, "No")[0]
    seqs = [enc(tok, chat_prefix(tok, YESNO_PROMPT.format(question=r["question"],
                                                          docs=format_docs(r["docs"], args.title_quotes).strip())))
            for r in recs]
    out = [None] * len(recs)
    order = sorted(range(len(recs)), key=lambda i: len(seqs[i]))
    for chunk in batched(order, args.batch_size):
        ids, att, pos = left_pad([seqs[i] for i in chunk], tok.pad_token_id, device)
        with torch.no_grad():
            lg = forward(model, ids, att, pos, 1).logits[:, -1, :].float()
        for b, i in enumerate(chunk):
            out[i] = (lg[b, yes] - lg[b, no]).item()
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tokenizer", default=None, help="defaults to --model")
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--conds", default=CONDS_DEFAULT)
    ap.add_argument("--max_questions", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=384)
    ap.add_argument("--first_turn", choices=["canonical", "sampled"], default="canonical")
    ap.add_argument("--title_quotes", type=int, default=int(os.environ.get("TITLE_QUOTES", "1")),
                    help="1: Doc 1(Title: \"X\"), matching wiki-18 contents; 0: Doc 1(Title: X)")
    ap.add_argument("--no_yesno", action="store_true")
    ap.add_argument("--no_answers", action="store_true", help="skip finishing answers (no EM)")
    ap.add_argument("--allow_cpu", action="store_true", help="only for offline tests")
    args = ap.parse_args()

    t0 = time.time()
    if "HF_HOME" not in os.environ:
        print("WARNING: HF_HOME is not set, so models will be downloaded to ~/.cache (your home quota). "
              "Use run_all.sh or export HF_HOME=$WORK/hf_cache.", flush=True)
    out = os.path.join(args.out_dir, args.tag)
    os.makedirs(out, exist_ok=True)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("CUDA is not available to torch (check `nvidia-smi` and the torch CUDA build). "
                         "Refusing to run on CPU.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    try:
        tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    except (OSError, ValueError):
        print("tokenizer not found with the checkpoint; using Qwen/Qwen2.5-3B-Instruct's", flush=True)
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:  # transformers >= 4.56 uses `dtype`; older versions use `torch_dtype`
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model = model.to(device).eval()
    print(f"[{args.tag}] torch {torch.__version__}  transformers {transformers.__version__}  "
          f"device {device}  dtype {model.dtype}  eos {eos_ids(tok)}", flush=True)

    items = [json.loads(l) for l in open(args.pairs)]
    if args.max_questions:
        items = items[: args.max_questions]
    conds = args.conds.split(",")
    recs = build_records(items, conds)
    print(f"[{args.tag}] questions={len(items)} contexts={len(recs)}", flush=True)

    # 1) first turn + injected evidence (ids built the way Search-R1 builds them)
    if args.first_turn == "sampled":
        ft = sampled_first_turns(model, tok, items, args, device)
    for r in recs:
        if args.first_turn == "sampled":
            r["first_turn"], r["first_turn_fallback"] = ft[r["qid"]]
        else:
            r["first_turn"], r["first_turn_fallback"] = CANONICAL_FIRST_TURN.format(question=r["question"]), False
    enc_out = [encode_prefix(tok, r, args.title_quotes) for r in recs]
    prefix_ids = [e[0] for e in enc_out]
    close_pos = [e[1] for e in enc_out]
    spans = [e[2] for e in enc_out]
    n_obs = [e[3] for e in enc_out]

    # 2) hidden states
    cfg = model.config
    n_layers, d = cfg.num_hidden_layers + 1, cfg.hidden_size
    H_close = np.lib.format.open_memmap(os.path.join(out, "hidden_close.npy"), mode="w+",
                                        dtype=np.float16, shape=(len(recs), n_layers, d))
    H_mean = np.lib.format.open_memmap(os.path.join(out, "hidden_mean.npy"), mode="w+",
                                       dtype=np.float16, shape=(len(recs), n_layers, d))
    hidden_states(model, tok, prefix_ids, close_pos, spans, args, device, H_close, H_mean)
    H_close.flush(); H_mean.flush()
    print(f"[{args.tag}] hidden states done {time.time()-t0:.0f}s", flush=True)

    # 3) greedy reasoning until the agent commits to an action
    gens, n_gen, ended = [None] * len(recs), [0] * len(recs), [False] * len(recs)
    order = sorted(range(len(recs)), key=lambda i: len(prefix_ids[i]))
    for chunk in batched(order, args.batch_size):
        g, n, e = generate(model, tok, [prefix_ids[i] for i in chunk], args.max_new_tokens,
                           ACTION_TAGS, device)
        for i, x, k, z in zip(chunk, g, n, e):
            gens[i], n_gen[i], ended[i] = x, k, z
    actions, cut = zip(*[first_tag(g) for g in gens])
    stop = ["tag" if a != "none" else ("eos" if ended[i] else "length") for i, a in enumerate(actions)]
    print(f"[{args.tag}] generation done {time.time()-t0:.0f}s", flush=True)

    # 4) decision margin at the point of choice (for untagged contexts: at the end of the generated text)
    gen_prefix = [gens[i][: cut[i]] if actions[i] != "none" else gens[i] for i in range(len(recs))]
    margins = score_margins(model, tok, prefix_ids, gen_prefix, args, device)

    # 5) finish answers for EM
    answers = [None] * len(recs)
    if not args.no_answers:
        idx_ans = [i for i in range(len(recs)) if actions[i] == "answer"]
        for chunk in batched(idx_ans, args.batch_size):
            g, _, _ = generate(model, tok, [prefix_ids[i] + enc(tok, gen_prefix[i] + "<answer>") for i in chunk],
                               48, ["</answer>"], device)
            for i, x in zip(chunk, g):
                answers[i] = x.split("</answer>")[0].strip()

    # 6) Yes/No answerability readout
    yn = [None] * len(recs) if args.no_yesno else yesno_margins(model, tok, recs, args, device)

    with open(os.path.join(out, "records.jsonl"), "w") as f:
        for i, r in enumerate(recs):
            f.write(json.dumps({
                "row": i, "qid": r["qid"], "cond": r["cond"], "label": r["label"],
                "action": actions[i], "stop_reason": stop[i], "n_gen_tokens": n_gen[i],
                "margin": margins[i], "yesno_margin": yn[i],
                "answer_pred": answers[i],
                "em": None if answers[i] is None else bool(exact_match(answers[i], r["golds"])),
                "n_obs_tokens": n_obs[i], "first_turn_fallback": r["first_turn_fallback"],
                "gen": gens[i][:800],
            }) + "\n")
    meta = {"model": args.model, "tag": args.tag, "n_records": len(recs), "n_layers": n_layers, "hidden": d,
            "first_turn": args.first_turn, "title_quotes": args.title_quotes, "max_new_tokens": args.max_new_tokens,
            "conds": conds, "torch": torch.__version__, "transformers": transformers.__version__,
            "seconds": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    n_act = {a: actions.count(a) for a in ("answer", "search", "none")}
    n_stop = {s: stop.count(s) for s in ("tag", "eos", "length")}
    print(f"[{args.tag}] done in {time.time()-t0:.0f}s  actions={n_act}  stop={n_stop}  "
          f"obs>500 tokens: {sum(n > 500 for n in n_obs)}", flush=True)


if __name__ == "__main__":
    main()
