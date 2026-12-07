"""Build evidence-sufficiency minimal pairs from MuSiQue-Ans (2-hop questions).

For each answerable 2-hop question we emit three 3-document contexts:
  sufficient : hop-1 paragraph, hop-2 paragraph, one filler distractor
  insuff_h1  : hop-1 (bridge) paragraph replaced by a length-matched distractor, same slot
  insuff_h2  : hop-2 (answer) paragraph replaced by a length-matched distractor, same slot
Replacement/filler distractors never contain the gold answer, its aliases, or the bridge entity.

Usage:
  python src/build_pairs.py --musique data/musique/musique_ans_v1.0_dev.jsonl \
      --out data/pairs_musique2hop.jsonl --seed 0 --max_len_gap 0.30
"""
import argparse
import json
import random
import re
from collections import Counter

from textutil import contains_any, content_words, n_words


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def q_overlap(question, p):
    qw = content_words(question)
    return len(qw & content_words(p["title"] + " " + p["paragraph_text"])) / max(1, len(qw))


def pick_replacement(cands, removed, question, used, max_len_gap):
    """Replacement distractor for `removed`: within the length-gap limit, choose the one whose overlap with
    the question is closest to the removed paragraph's (so word overlap can't reveal the swap), then the
    closest length. Returns (paragraph, len_gap) or (None, None)."""
    L = max(1, n_words(removed["paragraph_text"]))
    ov = q_overlap(question, removed)
    best = None
    for p in cands:
        if p["idx"] in used:
            continue
        gap = abs(n_words(p["paragraph_text"]) - L) / L
        if gap > max_len_gap:
            continue
        key = (round(abs(q_overlap(question, p) - ov), 3), gap)
        if best is None or key < best[0]:
            best = (key, p, gap)
    return (None, None) if best is None else (best[1], best[2])


# Second editing method (sentence deletion): keep the supporting paragraph but delete only the sentence(s)
# that carry the hop's answer. The document stays on-topic and in place; the evidence link disappears.
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\u201c(])')


def delete_sentences(text, needles):
    """Drop every sentence containing a needle. Returns (new_text, n_removed, n_total) or None."""
    sents = [s for s in _SENT_SPLIT.split(text.strip()) if s]
    keep = [s for s in sents if not contains_any(s, needles)]
    if len(keep) == len(sents) or not keep:
        return None
    return " ".join(keep), len(sents) - len(keep), len(sents)


def doc(p, role):
    return {"title": p["title"], "text": p["paragraph_text"], "role": role, "para_idx": p["idx"]}


def build_item(ex, rng, max_len_gap):
    """Returns (item or None, reason)."""
    if not ex.get("answerable", True):
        return None, "unanswerable"
    if not ex["id"].startswith("2hop"):
        return None, "not_2hop"
    dec = ex["question_decomposition"]
    if len(dec) != 2 or any(d.get("paragraph_support_idx") is None for d in dec):
        return None, "bad_decomposition"
    by_idx = {p["idx"]: p for p in ex["paragraphs"]}
    p1, p2 = by_idx.get(dec[0]["paragraph_support_idx"]), by_idx.get(dec[1]["paragraph_support_idx"])
    if p1 is None or p2 is None or p1["idx"] == p2["idx"]:
        return None, "missing_support_para"

    answer = ex["answer"]
    aliases = ex.get("answer_aliases", []) or []
    bridge = dec[0]["answer"]
    banned = [answer, *aliases, bridge]

    support_idxs = {p["idx"] for p in ex["paragraphs"] if p.get("is_supporting")}
    support_idxs |= {p1["idx"], p2["idx"]}
    clean = [p for p in ex["paragraphs"]
             if p["idx"] not in support_idxs
             and not contains_any(p["title"] + " " + p["paragraph_text"], banned)]
    if len(clean) < 3:
        return None, "too_few_clean_distractors"

    q = ex["question"]
    used = set()
    r1, gap1 = pick_replacement(clean, p1, q, used, max_len_gap)
    if r1 is not None:
        used.add(r1["idx"])
    r2, gap2 = pick_replacement(clean, p2, q, used, max_len_gap)
    if r2 is not None:
        used.add(r2["idx"])
    rest = [p for p in clean if p["idx"] not in used]
    if not rest or (r1 is None and r2 is None):
        return None, "no_length_matched_distractor"
    filler = rng.choice(rest)

    # slot order fixed per question: positions of (hop1, hop2, filler)
    slots = [0, 1, 2]
    rng.shuffle(slots)

    def arrange(d_h1, d_h2, d_f):
        out = [None, None, None]
        out[slots[0]], out[slots[1]], out[slots[2]] = d_h1, d_h2, d_f
        return out

    contexts = {
        "sufficient": {"docs": arrange(doc(p1, "hop1"), doc(p2, "hop2"), doc(filler, "filler")),
                       "label": 1, "swapped_slot": None, "len_gap": 0.0},
    }
    if r1 is not None:
        contexts["insuff_h1"] = {"docs": arrange(doc(r1, "replacement"), doc(p2, "hop2"), doc(filler, "filler")),
                                 "label": 0, "swapped_slot": slots[0], "len_gap": round(gap1, 3),
                                 "q_overlap_removed": round(q_overlap(q, p1), 3),
                                 "q_overlap_replacement": round(q_overlap(q, r1), 3)}
    if r2 is not None:
        contexts["insuff_h2"] = {"docs": arrange(doc(p1, "hop1"), doc(r2, "replacement"), doc(filler, "filler")),
                                 "label": 0, "swapped_slot": slots[1], "len_gap": round(gap2, 3),
                                 "q_overlap_removed": round(q_overlap(q, p2), 3),
                                 "q_overlap_replacement": round(q_overlap(q, r2), 3)}

    # sentence-deletion variants (no randomness used, so swap contexts are unchanged)
    for key, hop_p, slot, needles in (("insuff_h1_sent", p1, slots[0], [bridge]),
                                      ("insuff_h2_sent", p2, slots[1], [answer, *aliases])):
        res = delete_sentences(hop_p["paragraph_text"], needles)
        if res is None:
            continue
        new_text, n_rm, n_tot = res
        if contains_any(hop_p["title"] + " " + new_text, needles):
            continue
        docs = [dict(d) for d in contexts["sufficient"]["docs"]]
        docs[slot] = {"title": hop_p["title"], "text": new_text, "role": "edited", "para_idx": hop_p["idx"]}
        L = max(1, n_words(hop_p["paragraph_text"]))
        contexts[key] = {"docs": docs, "label": 0, "swapped_slot": slot,
                         "len_gap": round(abs(n_words(new_text) - L) / L, 3),
                         "sentences_removed": n_rm, "sentences_total": n_tot}

    for c in contexts.values():
        text = " ".join(d["title"] + " " + d["text"] for d in c["docs"])
        c["answer_in_context"] = contains_any(text, [answer, *aliases])
        c["bridge_in_context"] = contains_any(text, [bridge])
        c["n_words"] = sum(n_words(d["text"]) for d in c["docs"])

    item = {
        "qid": ex["id"],
        "question": ex["question"].strip() if ex["question"].strip().endswith("?") else ex["question"].strip() + "?",
        "answer": answer,
        "aliases": aliases,
        "bridge": bridge,
        "sub_questions": [d["question"] for d in dec],
        "contexts": contexts,
    }
    return item, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--musique", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_len_gap", type=float, default=0.30)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    data = load_jsonl(args.musique)
    reasons, items = Counter(), []
    for ex in data:
        item, why = build_item(ex, rng, args.max_len_gap)
        reasons[why] += 1
        if item:
            items.append(item)
    with open(args.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")

    n = {k: sum(k in it["contexts"] for it in items) for k in ("insuff_h1", "insuff_h2", "insuff_h1_sent", "insuff_h2_sent")}
    print(f"input={len(data)}  kept_questions={len(items)}  pairs_h1={n['insuff_h1']}  pairs_h2={n['insuff_h2']}  "
          f"sentence-deletion pairs: h1={n['insuff_h1_sent']} h2={n['insuff_h2_sent']}")
    print("reasons:", dict(reasons))
    ans_leak = sum(it["contexts"]["insuff_h2"]["answer_in_context"] for it in items if "insuff_h2" in it["contexts"])
    print(f"insuff_h2 contexts that still contain the answer string (flagged): {ans_leak}")
    for k in ("insuff_h1", "insuff_h2", "insuff_h1_sent", "insuff_h2_sent"):
        cs = [it["contexts"][k] for it in items if k in it["contexts"]]
        if cs:
            gap = sum(c["len_gap"] for c in cs) / len(cs)
            extra = ""
            if "q_overlap_removed" in cs[0]:
                d_ov = sum(abs(c["q_overlap_removed"] - c["q_overlap_replacement"]) for c in cs) / len(cs)
                extra = f", mean |question-overlap gap| {d_ov:.3f}"
            else:
                extra = f", mean sentences removed {sum(c['sentences_removed'] for c in cs)/len(cs):.2f}"
            print(f"{k}: mean length gap {gap:.3f}{extra}")


if __name__ == "__main__":
    main()
