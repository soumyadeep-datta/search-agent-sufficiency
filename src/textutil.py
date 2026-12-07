"""Text helpers shared by pair building, measurement, and analysis."""
import re
import string

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(s: str) -> str:
    """SQuAD-style normalization (lowercase, strip punctuation/articles/extra spaces)."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def contains_any(text: str, needles) -> bool:
    """True if any normalized needle appears in normalized text as a whole-token span."""
    t = " " + normalize_answer(text) + " "
    for n in needles:
        if not n:
            continue
        nn = normalize_answer(n)
        if nn and (" " + nn + " ") in t:
            return True
    return False


def exact_match(pred: str, golds) -> bool:
    p = normalize_answer(pred)
    return any(p == normalize_answer(g) for g in golds if g)


def n_words(text: str) -> int:
    return len(text.split())


STOP = set("""a an the of in on at to for from by with and or is are was were be been being
which who whom whose what when where why how that this these those it its as did does do
has have had not no than then there their his her he she they them you your i we our""".split())


def content_words(text: str):
    return {w for w in normalize_answer(text).split() if w not in STOP}
