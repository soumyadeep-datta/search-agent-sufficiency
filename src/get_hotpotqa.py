"""Download HotpotQA (distractor setting, dev) and convert its bridge questions to the MuSiQue format that
build_pairs.py reads, so the same minimal-pair construction applies unchanged.

HotpotQA marks the two supporting paragraphs of each question but not which one is the first hop. For a bridge
question, the second-hop paragraph is the one that contains the answer, and its title is the bridge entity,
which the first-hop paragraph mentions. We keep a question only when this reading is unambiguous:
  - type is "bridge" and the answer is not yes/no
  - exactly two supporting paragraphs, and exactly one of them contains the answer string (hop 2)
  - the hop-2 title (without a trailing parenthetical such as "(film)") appears in the hop-1 paragraph
The question id becomes "2hop__<t1>_<t2>_u<n>", where t1/t2 number the two supporting titles, so the leakage grouping in
the analysis puts questions that share a supporting paragraph in the same group, as it does for MuSiQue.

Search-R1 was trained on HotpotQA train, so HotpotQA dev is in-distribution for the RL models
(MuSiQue is out-of-distribution).

Usage: python src/get_hotpotqa.py --out data/hotpotqa/hotpot_dev_as_musique.jsonl --max_questions 1500
"""
import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textutil import contains_any  # noqa: E402


def convert(ex, title_id):
    """ex: one HotpotQA record (official field layout). Returns (record or None, reason)."""
    if ex["type"] != "bridge":
        return None, "not_bridge"
    ans = ex["answer"].strip()
    if ans.lower() in ("yes", "no") or not ans:
        return None, "yes_no"
    titles, sents = ex["context"]["title"], ex["context"]["sentences"]
    gold = list(dict.fromkeys(ex["supporting_facts"]["title"]))
    if len(gold) != 2 or any(g not in titles for g in gold):
        return None, "not_two_supporting"
    paras = []
    for i, (t, ss) in enumerate(zip(titles, sents)):
        paras.append({"idx": i, "title": t, "paragraph_text": "".join(ss).strip(), "is_supporting": t in gold})
    gp = [p for p in paras if p["is_supporting"]]
    has_ans = [contains_any(p["paragraph_text"], [ans]) for p in gp]
    if sum(has_ans) != 1:
        return None, "answer_not_in_exactly_one"
    p2 = gp[has_ans.index(True)]
    p1 = gp[has_ans.index(False)]
    bridge = re.sub(r"\s*\([^)]*\)\s*$", "", p2["title"]).strip()
    if not bridge or not contains_any(p1["paragraph_text"], [bridge]):
        return None, "bridge_not_in_hop1"
    for t in (p1["title"], p2["title"]):
        title_id.setdefault(t, len(title_id))
    # "_u<n>" keeps ids unique when two questions use the same two paragraphs (it is a singleton node in grouping)
    qid = f"2hop__{title_id[p1['title']]}_{title_id[p2['title']]}_u{len(title_id)}{ex['id'][-6:]}"
    rec = {
        "id": qid, "hotpot_id": ex["id"], "question": ex["question"], "answer": ans, "answer_aliases": [],
        "answerable": True, "paragraphs": paras,
        "question_decomposition": [
            {"id": title_id[p1["title"]], "question": "", "answer": bridge, "paragraph_support_idx": p1["idx"]},
            {"id": title_id[p2["title"]], "question": "", "answer": ans, "paragraph_support_idx": p2["idx"]},
        ],
    }
    return rec, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/hotpotqa/hotpot_dev_as_musique.jsonl")
    ap.add_argument("--max_questions", type=int, default=1500, help="random subsample (seeded) after filtering")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--local_json", default=None, help="official hotpot_dev_distractor_v1.json instead of HF")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    if args.local_json:
        raw = json.load(open(args.local_json))
        data = [{"id": r["_id"], "question": r["question"], "answer": r["answer"], "type": r["type"],
                 "context": {"title": [c[0] for c in r["context"]], "sentences": [c[1] for c in r["context"]]},
                 "supporting_facts": {"title": [s[0] for s in r["supporting_facts"]]}} for r in raw]
    else:
        from datasets import load_dataset
        data = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

    title_id, out, reasons = {}, [], {}
    for ex in data:
        rec, why = convert(dict(ex), title_id)
        reasons[why] = reasons.get(why, 0) + 1
        if rec:
            out.append(rec)
    rng = random.Random(args.seed)
    if args.max_questions and len(out) > args.max_questions:
        out = rng.sample(out, args.max_questions)
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"HotpotQA dev: {len(data)} questions; kept {sum(1 for _ in out)} (after subsample); reasons {reasons}")


if __name__ == "__main__":
    main()
