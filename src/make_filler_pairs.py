"""Filler-swap control: keep the complete context but replace the FILLER document (the one not needed to
answer) with another clean distractor of similar length, in the same slot. The evidence stays complete, so
a probe that reads completeness should still call it complete; a probe that reacts to "a paragraph was
swapped" or "a paragraph is off-topic" would not.

Writes a pairs file whose items carry three contexts: sufficient, suff_filler (label 1) and insuff_h1.
The sufficient and insuff_h1 contexts are copied unchanged from the main pairs file.

Usage:
  python src/make_filler_pairs.py --pairs data/pairs_musique2hop.jsonl \
      --musique data/musique/musique_ans_v1.0_dev.jsonl --out data/pairs_filler.jsonl
"""
import argparse
import json

from build_pairs import doc, load_jsonl, pick_replacement
from textutil import contains_any, n_words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--musique", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_len_gap", type=float, default=0.30)
    args = ap.parse_args()

    raw = {ex["id"]: ex for ex in load_jsonl(args.musique)}
    items = load_jsonl(args.pairs)
    out, n_skip, gaps = [], 0, []
    for it in items:
        ex = raw[it["qid"]]
        suf = it["contexts"]["sufficient"]
        f_slot = next(i for i, d in enumerate(suf["docs"]) if d["role"] == "filler")
        filler = suf["docs"][f_slot]
        used = {d["para_idx"] for c in it["contexts"].values() for d in c["docs"]}
        banned = [it["answer"], *it.get("aliases", []), it["bridge"]]
        support = {p["idx"] for p in ex["paragraphs"] if p.get("is_supporting")}
        cands = [p for p in ex["paragraphs"]
                 if p["idx"] not in used and p["idx"] not in support
                 and not contains_any(p["title"] + " " + p["paragraph_text"], banned)]
        removed = {"title": filler["title"], "paragraph_text": filler["text"], "idx": filler["para_idx"]}
        rep, gap = pick_replacement(cands, removed, it["question"], set(), args.max_len_gap)
        if rep is None:
            n_skip += 1
            continue
        docs = [dict(d) for d in suf["docs"]]
        docs[f_slot] = doc(rep, "filler_replacement")
        text = " ".join(d["title"] + " " + d["text"] for d in docs)
        ctx = {"docs": docs, "label": 1, "swapped_slot": f_slot, "len_gap": round(gap, 3),
               "answer_in_context": contains_any(text, [it["answer"], *it.get("aliases", [])]),
               "bridge_in_context": contains_any(text, [it["bridge"]]),
               "n_words": sum(n_words(d["text"]) for d in docs)}
        gaps.append(gap)
        new = dict(it)
        new["contexts"] = {"sufficient": suf, "suff_filler": ctx}
        if "insuff_h1" in it["contexts"]:
            new["contexts"]["insuff_h1"] = it["contexts"]["insuff_h1"]
        out.append(new)
    with open(args.out, "w") as f:
        for it in out:
            f.write(json.dumps(it) + "\n")
    print(f"filler-swap contexts: {len(out)}  skipped (no length-matched distractor left): {n_skip}  "
          f"mean length gap {sum(gaps)/max(1,len(gaps)):.3f}")


if __name__ == "__main__":
    main()
