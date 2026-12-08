"""Fluency / naturalness check for the editing methods (Lucy's request: removing evidence should not make
the retrieved documents noticeably more awkward than the original).

For every context, a reader LM scores the documents text (Search-R1 format) conditioned on the question,
and we record the mean per-token negative log-likelihood (NLL) of each document and of the whole block.
Then, per editing method, we compare edited contexts with their sufficient original:
  * paired difference in NLL of the edited document slot and of the whole block
  * AUROC of whole-block NLL for telling sufficient from edited (0.5 = the edit is not detectable by fluency)

Usage (GPU, ~10-20 min for all conditions with a 3B reader):
  python src/fluency.py --pairs data/pairs_musique2hop.jsonl --model Qwen/Qwen2.5-3B-Instruct --out results
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import format_docs

PREFIX = "Search results for the question: {question}\n\n"


def doc_char_spans(docs, title_quotes):
    """Character span of each document inside format_docs(...) output."""
    spans, pos = [], 0
    for i, d in enumerate(docs):
        t = f'"{d["title"]}"' if title_quotes else d["title"]
        line = f"Doc {i+1}(Title: {t}) {d['text']}\n"
        spans.append((pos, pos + len(line)))
        pos += len(line)
    return spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default="results")
    ap.add_argument("--max_questions", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--title_quotes", type=int, default=int(os.environ.get("TITLE_QUOTES", "1")))
    ap.add_argument("--allow_cpu", action="store_true", help="only for offline tests")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("CUDA not available")
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    model = model.to(dev).eval()

    items = [json.loads(l) for l in open(args.pairs)]
    if args.max_questions:
        items = items[: args.max_questions]
    jobs = []
    for it in items:
        for cond, c in it["contexts"].items():
            jobs.append((it["qid"], cond, it["question"], c["docs"], c.get("swapped_slot")))

    rows = []
    for b in range(0, len(jobs), args.batch_size):
        chunk = jobs[b:b + args.batch_size]
        texts, metas = [], []
        for qid, cond, q, docs, slot in chunk:
            pre = PREFIX.format(question=q)
            body = format_docs(docs, args.title_quotes)
            texts.append(pre + body)
            metas.append((len(pre), doc_char_spans(docs, args.title_quotes)))
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits[:, :-1]
            tgt = enc["input_ids"][:, 1:]
            tok_lp = (logits.gather(-1, tgt[..., None])[..., 0].float()
                      - torch.logsumexp(logits.float(), -1)).cpu().numpy()   # log p(token t+1)
            del logits
        mask = enc["attention_mask"][:, 1:].cpu().numpy()
        for i, (qid, cond, q, docs, slot) in enumerate(chunk):
            pre_len, spans = metas[i]
            starts = offs[i, 1:, 0].numpy()   # char start of each predicted token
            per_doc = []
            for (s, e) in spans:
                sel = (starts >= pre_len + s) & (starts < pre_len + e) & (mask[i] == 1)
                per_doc.append(float(-tok_lp[i][sel].mean()) if sel.any() else None)
            sel_all = (starts >= pre_len) & (mask[i] == 1)
            rows.append({"qid": qid, "cond": cond, "swapped_slot": slot, "doc_nll": per_doc,
                         "all_nll": float(-tok_lp[i][sel_all].mean())})
        print(f"\r{min(b + args.batch_size, len(jobs))}/{len(jobs)}", end="", flush=True)
    print()
    with open(os.path.join(args.out, "fluency.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summarize(rows, args.out)


def summarize(rows, out):
    by = {}
    for r in rows:
        by.setdefault(r["qid"], {})[r["cond"]] = r
    names = {"insuff_h1": "swap bridge paragraph", "insuff_h2": "swap answer paragraph",
             "insuff_h1_sent": "delete bridge sentence(s)", "insuff_h2_sent": "delete answer sentence(s)"}
    L = ["# Fluency check: are edited contexts more awkward than the originals?", "",
         "NLL = mean negative log-likelihood per token under the reader model (lower = more natural). "
         "Positive Δ means the edited version is less natural than the original. "
         "AUROC: how well whole-block NLL alone separates original from edited (0.5 = indistinguishable).", "",
         "| editing method | n pairs | Δ NLL of edited document (mean [95% CI]) | Δ NLL of whole block | AUROC (fluency detects the edit) |",
         "|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for cond, name in names.items():
        d_slot, d_all, y, s = [], [], [], []
        for qid, cs in by.items():
            if cond not in cs or "sufficient" not in cs:
                continue
            a, b = cs["sufficient"], cs[cond]
            k = b["swapped_slot"]
            if k is not None and a["doc_nll"][k] is not None and b["doc_nll"][k] is not None:
                d_slot.append(b["doc_nll"][k] - a["doc_nll"][k])
            d_all.append(b["all_nll"] - a["all_nll"])
            y += [0, 1]; s += [a["all_nll"], b["all_nll"]]
        if not d_all:
            continue

        def ci(v):
            v = np.array(v)
            bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
            return f"{v.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
        auc = roc_auc_score(y, s)
        L.append(f"| {name} | {len(d_all)} | {ci(d_slot)} | {ci(d_all)} | {max(auc, 1 - auc):.3f} |")
    L += ["", "AUROC is reported as max(AUC, 1-AUC), i.e. detectability in either direction."]
    open(os.path.join(out, "fluency_summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
