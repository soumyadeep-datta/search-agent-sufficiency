"""Download MuSiQue-Ans dev and write it as jsonl in the official format.

Primary: Hugging Face mirror dgslibisey/MuSiQue (validation split = MuSiQue-Ans dev, 2,417 questions).
Fallback: the official zip (bash setup.sh does `gdown` from the MuSiQue repo's Google Drive link).

Usage: python src/get_musique.py --out data/musique/musique_ans_v1.0_dev.jsonl
"""
import argparse
import json
import os

from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/musique/musique_ans_v1.0_dev.jsonl")
ap.add_argument("--split", default="validation")
args = ap.parse_args()

os.makedirs(os.path.dirname(args.out), exist_ok=True)
ds = load_dataset("dgslibisey/MuSiQue", split=args.split)
n = 0
with open(args.out, "w") as f:
    for ex in ds:
        ex = dict(ex)
        # datasets may return list-of-dicts as dict-of-lists; normalise both nested fields
        for key in ("paragraphs", "question_decomposition"):
            v = ex[key]
            if isinstance(v, dict):
                ex[key] = [dict(zip(v.keys(), vals)) for vals in zip(*v.values())]
        f.write(json.dumps(ex) + "\n")
        n += 1
print(f"wrote {n} questions to {args.out}")
