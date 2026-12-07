"""Dataset statistics for the report's Data section (CPU, about a minute).

Usage:
  python src/dataset_stats.py data/pairs_musique2hop.jsonl data/pairs_hotpot2hop.jsonl data/pairs_musique2hop_train.jsonl
"""
import json
import re
import sys
from collections import defaultdict
from statistics import mean, median

SENT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“(])')
CONDS = ["sufficient", "insuff_h1", "insuff_h2", "insuff_h1_sent", "insuff_h2_sent"]


def words(t):
    return len(t.split())


def sents(t):
    return len([s for s in SENT.split(t.strip()) if s])


for path in sys.argv[1:]:
    items = [json.loads(l) for l in open(path)]
    q_words = [words(it["question"]) for it in items]
    ans_words = [words(it["answer"]) for it in items]
    per = defaultdict(lambda: {"n": 0, "w": [], "docw": [], "docs": [], "gap": [], "ovgap": [], "leak": 0})
    paras = {}
    for it in items:
        for c, ctx in it["contexts"].items():
            p = per[c]
            p["n"] += 1
            w = sum(words(d["text"]) for d in ctx["docs"])
            p["w"].append(w)
            for d in ctx["docs"]:
                p["docw"].append(words(d["text"]))
                p["docs"].append(sents(d["text"]))
                paras[(d["title"], d["text"])] = (words(d["text"]), sents(d["text"]))
            if "len_gap" in ctx and c != "sufficient":
                p["gap"].append(ctx["len_gap"])
            if "q_overlap_removed" in ctx:
                p["ovgap"].append(abs(ctx["q_overlap_removed"] - ctx["q_overlap_replacement"]))
            if c == "insuff_h2" and ctx.get("answer_in_context"):
                p["leak"] += 1
    print(f"\n===== {path}")
    print(f"questions {len(items)} | question words mean {mean(q_words):.1f} | answer words mean {mean(ans_words):.2f} "
          f"| unique paragraphs {len(paras)} | words in unique paragraphs {sum(w for w, _ in paras.values()):,} "
          f"| sentences in unique paragraphs {sum(s for _, s in paras.values()):,}")
    tot_w = sum(sum(p["w"]) for p in per.values())
    print(f"contexts {sum(p['n'] for p in per.values())} | total words over all contexts {tot_w:,}")
    for c in CONDS:
        if c not in per:
            continue
        p = per[c]
        line = (f"  {c:15s} n={p['n']:5d}  words/context mean {mean(p['w']):6.1f} median {median(p['w']):6.1f}  "
                f"words/doc {mean(p['docw']):5.1f}  sentences/doc {mean(p['docs']):4.2f}")
        if p["gap"]:
            line += f"  length gap {mean(p['gap']):.3f}"
        if p["ovgap"]:
            line += f"  overlap gap {mean(p['ovgap']):.3f}"
        if c == "insuff_h2":
            line += f"  answer still present {p['leak']}"
        print(line)
