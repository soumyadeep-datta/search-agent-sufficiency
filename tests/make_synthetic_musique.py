"""Write a small synthetic file in MuSiQue official format for offline testing."""
import json
import random
import sys

WORDS = ("river city film album founded born married composer novel team league station museum "
         "province island company war king queen painter tower bridge county mountain lake").split()


def para(rng, n, inject=None):
    w = [rng.choice(WORDS) for _ in range(n)]
    if inject:
        w.insert(rng.randrange(len(w)), inject)
    return " ".join(w)


def make(i, rng):
    bridge = f"Bridgeperson{i}"
    ans = f"Answerton{i}"
    q = f"Where was the spouse of the founder of Thing{i} born?"
    paras = []
    for j in range(20):
        paras.append({"idx": j, "title": f"T{i}_{j}", "paragraph_text": para(rng, rng.randint(40, 120)),
                      "is_supporting": False})
    s1, s2 = rng.sample(range(20), 2)
    paras[s1]["paragraph_text"] = para(rng, rng.randint(50, 100), inject=f"Thing{i} founder {bridge}")
    paras[s1]["is_supporting"] = True
    paras[s2]["paragraph_text"] = para(rng, rng.randint(50, 100), inject=f"{bridge} born in {ans}")
    paras[s2]["is_supporting"] = True
    # one tricky distractor that mentions the answer (must never be selected)
    k = next(j for j in range(20) if j not in (s1, s2))
    paras[k]["paragraph_text"] += f" {ans}"
    return {
        "id": f"2hop__{i}_{i+1000}",
        "paragraphs": paras,
        "question": q,
        "question_decomposition": [
            {"id": i, "question": f"founder of Thing{i}", "answer": bridge, "paragraph_support_idx": s1},
            {"id": i + 1000, "question": "#1 >> place of birth", "answer": ans, "paragraph_support_idx": s2},
        ],
        "answer": ans,
        "answer_aliases": [f"Answer-ton {i}"],
        "answerable": True,
    }


if __name__ == "__main__":
    rng = random.Random(1)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    with open(sys.argv[1], "w") as f:
        for i in range(n):
            f.write(json.dumps(make(i, rng)) + "\n")
        # a 3-hop and an unanswerable item that must be skipped
        ex = make(999, rng); ex["id"] = "3hop1__1_2_3"; f.write(json.dumps(ex) + "\n")
        ex = make(998, rng); ex["answerable"] = False; f.write(json.dumps(ex) + "\n")
