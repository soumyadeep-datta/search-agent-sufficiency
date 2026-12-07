"""Fake run outputs with known effects, to check that analyze.py recovers them.
inst: decodable (strong at layer 3) + behavior tracks it; sr1_ppo: same representation, criterion shifted
(answers more); sr1_grpo: representation rotated (pre-RL probe fails, retrained works)."""
import json
import os
import sys

import numpy as np

pairs, runs = sys.argv[1], sys.argv[2]
SUFFIX = sys.argv[3] if len(sys.argv) > 3 else ""
CONDS = ("sufficient", "insuff_h1_sent", "insuff_h2_sent") if SUFFIX else ("sufficient", "insuff_h1", "insuff_h2")
items = [json.loads(l) for l in open(pairs)]
rng = np.random.default_rng(0)
L, d = 6, 32
w = rng.normal(size=d); w /= np.linalg.norm(w)
w2 = rng.normal(size=d); w2 -= w2.dot(w) * w; w2 /= np.linalg.norm(w2)

for tag, shift, direction in [("inst" + SUFFIX, 0.0, w), ("sr1_ppo" + SUFFIX, 1.5, w), ("sr1_grpo" + SUFFIX, 0.0, w2)]:
    out = os.path.join(runs, tag); os.makedirs(out, exist_ok=True)
    recs, H = [], []
    for it in items:
        for c in CONDS:
            if c not in it["contexts"]:
                continue
            y = it["contexts"][c]["label"]
            h = rng.normal(size=(L, d))
            h[3] += (2.0 * y - 1) * 1.2 * direction
            H.append(h)
            m = (2.0 * y - 1) * 1.0 + shift + rng.normal()
            act = "answer" if m > 0 else "search"
            recs.append({"row": len(recs), "qid": it["qid"], "cond": c, "label": y, "action": act, "margin": m,
                         "yesno_margin": float((2 * y - 1) * 0.5 + rng.normal()), "answer_pred": None,
                         "em": (rng.random() < 0.5) if act == "answer" else None, "first_turn_fallback": False,
                         "gen": ""})
    H = np.array(H, dtype=np.float16)
    np.save(os.path.join(out, "hidden_close.npy"), H)
    np.save(os.path.join(out, "hidden_mean.npy"), H)
    with open(os.path.join(out, "records.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump({"n_layers": L, "hidden": d, "model": tag}, open(os.path.join(out, "meta.json"), "w"))
print("fake runs written")
