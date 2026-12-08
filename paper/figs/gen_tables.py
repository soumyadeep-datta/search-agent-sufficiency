"""Appendix tables generated straight from the analysis outputs (no hand transcription).
Usage: python gen_tables.py <dir with results_* folders, possibly nested> <out.tex>
"""
import ast
import csv
import glob
import json
import os
import re
import sys

ROOT, OUT = sys.argv[1], sys.argv[2]
MOD = {"inst": "Pre-RL", "ppo": "PPO", "grpo": "GRPO"}


def find(pattern):
    hits = glob.glob(os.path.join(ROOT, "**", pattern), recursive=True)
    return hits[0] if hits else None


def model_of(tag):
    for k, v in MOD.items():
        if re.search(rf"(^|_){k}(_|$)", tag) or tag.startswith(k):
            return v
    return tag


def ci(s):
    a, b = ast.literal_eval(s)
    return f"[{a:.2f}, {b:.2f}]"


SETTINGS = [("MuSiQue Qwen-3B", "inst_own"), ("HotpotQA Qwen-3B", "hp_inst_own"), ("MuSiQue Qwen-7B", "q7_inst_own"),
            ("HotpotQA Qwen-7B", "hp7_inst_own"), ("MuSiQue Llama-3B", "llama_inst_own"),
            ("MuSiQue Qwen-3B (del.)", "inst_sd_own")]


def load_setting(ref):
    for f in glob.glob(os.path.join(ROOT, "**", "behavior.csv"), recursive=True):
        rows = list(csv.DictReader(open(f)))
        if any(r["tag"] == ref for r in rows):
            d = os.path.dirname(f)
            pr = list(csv.DictReader(open(os.path.join(d, "probes.csv"))))
            tr = list(csv.DictReader(open(os.path.join(d, "transfer.csv"))))
            return rows, pr, tr
    return None


lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{llccccccccc}", r"\toprule",
         r"Setting & Model & Contrast & Probe & Pre-RL probe & Decision AUROC & $H$ & $F$ & $d'$ & $c$ & Yes/No \\",
         r"\midrule"]
missing = []
for name, ref in SETTINGS:
    got = load_setting(ref)
    if got is None:
        missing.append(name)
        continue
    beh, pr, tr = got
    P = {(r["tag"], r["contrast"]): r for r in pr}
    T = {(r["tag"], r["contrast"]): r for r in tr}
    first = True
    for r in beh:
        k = (r["tag"], r["contrast"])
        con = {"h1": "bridge", "h2": "answer", "h1s": "bridge (del.)", "h2s": "answer (del.)"}[r["contrast"]]
        p = P.get(k)
        t = T.get(k)
        lines.append(" & ".join([
            name if first else "", model_of(r["tag"]), con,
            f"{float(p['probe_auc']):.3f} (L{p['best_layer']})" if p else "--",
            f"{float(t['pre_rl_probe_auc']):.3f}" if t else "--",
            f"{float(r['auc']):.3f} {ci(r['auc_ci'])}",
            f"{float(r['H']):.2f}", f"{float(r['F']):.2f}", f"{float(r['dprime']):.2f}", f"{float(r['c']):.2f}",
            f"{float(r['yesno_auc']):.3f}"]) + r" \\")
        first = False
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines += [r"\end{tabular}",
          r"\caption{All settings and both contrasts, held-out half B. Probe: retrained probe AUROC at the layer chosen on half A "
          r"(L). Pre-RL probe: the pre-RL model's probe applied unchanged at the pre-RL layer. Decision AUROC: agent margin, with "
          r"a 95\% bootstrap interval over leakage groups. $H$/$F$: answer rates on complete / incomplete contexts. Yes/No: AUROC "
          r"of the logit difference for the question ``Is the evidence sufficient?''. Llama probes use layers chosen per contrast.}",
          r"\label{tab:full}", r"\end{table*}", ""]
if missing:
    lines.insert(0, "% MISSING settings (behavior.csv not found): " + ", ".join(missing))

# shortcut baselines
sc_rows = {}
for lab, ref in (("MuSiQue", "q7_inst_own"), ("HotpotQA", "hp_inst_own")):
    for f in glob.glob(os.path.join(ROOT, "**", "baselines.csv"), recursive=True):
        d = os.path.dirname(f)
        b = list(csv.DictReader(open(os.path.join(d, "behavior.csv"))))
        if any(r["tag"] == ref for r in b):
            sc_rows[lab] = list(csv.DictReader(open(f)))
            break
if sc_rows:
    keys = list(sc_rows[next(iter(sc_rows))][0].keys())
    lines += ["% baselines.csv columns: " + ",".join(keys)]
    tab = {}
    for lab, rows in sc_rows.items():
        for r in rows:
            tab.setdefault(r[keys[1]], {})[(lab, r[keys[0]])] = float(r[keys[2]])
    lines += [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
              r"\begin{tabular}{lcccc}", r"\toprule",
              r" & \multicolumn{2}{c}{MuSiQue} & \multicolumn{2}{c}{HotpotQA} \\", r"Baseline & bridge & answer & bridge & answer \\",
              r"\midrule"]
    for base, v in tab.items():
        name = {"answer_in_context": "Gold answer string present (oracle)", "bridge_in_context": "Bridge entity present (oracle)",
                "n_words": "Context length", "q_overlap": "Question word overlap", "tfidf_sim": "Question--document TF-IDF",
                "all_shallow_features": "Length + overlap + TF-IDF", "bag_of_words_classifier": "Bag-of-words classifier"}.get(base, base.replace("_", " "))
        cells = [f"{v.get((lab, c), float('nan')):.2f}" for lab in ("MuSiQue", "HotpotQA") for c in ("h1", "h2")]
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Shortcut baselines (logistic regression on half A, AUROC on half B). The oracle rows use the gold "
              r"answer or bridge string and are shown only to confirm the construction: answer-removed contexts never contain "
              r"the answer. All non-oracle baselines are well below the probe (0.89--0.96 on bridge pairs).}",
              r"\label{tab:shortcuts}", r"\end{table}", ""]

open(OUT, "w").write("\n".join(lines))
print("wrote", OUT, "missing:", missing, "shortcut sets:", list(sc_rows))


# ---------------------------------------------------------------- final turn, from final_summary.md files
def md_section(path, header_prefix):
    txt = open(path).read()
    i = txt.find(header_prefix)
    if i < 0:
        return []
    rows = []
    for line in txt[i:].splitlines()[1:]:
        if line.startswith("## "):
            break
        if line.startswith("|") and not line.startswith("|---"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows[1:] if rows else []


FINALS = [("MuSiQue Qwen-3B", "results_dec4/results_final"), ("HotpotQA Qwen-3B", "results_extra/results_final_hotpot"),
          ("MuSiQue Qwen-7B", "results_extra/results_final_q7"), ("MuSiQue Llama-3B", "results_extra/results_final_llama")]
L2 = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
      r"\begin{tabular}{llccccccc}", r"\toprule",
      r" & & \multicolumn{3}{c}{``I don't know'' allowed (bridge pairs)} & & \multicolumn{3}{c}{Forced to answer: exact match} \\",
      r"\cmidrule{3-5}\cmidrule{7-9}",
      r"Setting & Model & Abstain, complete & Abstain, incomplete & IDK-score AUROC & & Complete & Bridge removed & Answer removed \\",
      r"\midrule"]
for name, d in FINALS:
    p = os.path.join(ROOT, d, "final_summary.md")
    if not os.path.exists(p):
        continue
    rows = md_section(p, "## 4. Final turn")
    by = {(r[0], r[1], r[2]): r for r in rows}
    first = True
    for m in ("Pre-RL", "PPO", "GRPO"):
        ib, fb, fa = by.get((m, "idk", "bridge")), by.get((m, "forced", "bridge")), by.get((m, "forced", "answer"))
        if not ib:
            continue
        L2.append(" & ".join([name if first else "", m, ib[4], ib[5], ib[8], "", fb[9], fb[10], fa[10]]) + r" \\")
        first = False
    L2.append(r"\midrule")
L2[-1] = r"\bottomrule"
L2 += [r"\end{tabular}",
       r"\caption{Final turn: the agent is told it has no searches left. Left: with an explicit ``I don't know'' option; the "
       r"IDK-score AUROC uses the log-probability of answering ``I don't know'' (95\% bootstrap interval). Right: forced to "
       r"answer, exact match on complete, bridge-removed and answer-removed contexts. Bridge-removed contexts stay partly "
       r"answerable because the second-hop paragraph often names the answer.}", r"\label{tab:final}", r"\end{table*}", ""]

# ---------------------------------------------------------------- robustness over splits
import statistics as st  # noqa: E402
L3 = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llcc}", r"\toprule",
      r"Setting (grouping) & Model & Probe & Decision \\", r"\midrule"]
for name, d in FINALS:
    p = os.path.join(ROOT, d, "robust_splits.csv")
    if not os.path.exists(p):
        continue
    rows = list(csv.DictReader(open(p)))
    for g in ("hops", "paragraphs"):
        first = True
        for m in ("Pre-RL", "PPO", "GRPO"):
            rr = [r for r in rows if r["grouping"] == g and r["model"] == m]
            if not rr:
                continue
            pa = [float(r["probe_auc"]) for r in rr]; de = [float(r["decision_auc_heldout"]) for r in rr]
            lab = f"{name} ({'question' if g == 'hops' else 'paragraph'})" if first else ""
            L3.append(f"{lab} & {m} & {st.mean(pa):.3f} $\\pm$ {st.stdev(pa):.3f} & {st.mean(de):.3f} $\\pm$ {st.stdev(de):.3f} \\\\")
            first = False
    L3.append(r"\midrule")
L3[-1] = r"\bottomrule"
L3 += [r"\end{tabular}",
       r"\caption{Probe and decision AUROC (bridge pairs) over five random half-A/half-B splits, mean $\pm$ standard deviation. "
       r"Question grouping keeps questions that share a single-hop sub-question in one half; paragraph grouping additionally "
       r"keeps questions that share any document in one half. Probes at layer 25 (Qwen-3B), 20 (Qwen-7B) and 20 (Llama; "
       r"layer 13 gives 0.874 / 0.890 / 0.876).}", r"\label{tab:robust}", r"\end{table}", ""]

# ---------------------------------------------------------------- RQ2 full table
rq = find("results_dec7/results_rq2/rq2_summary.md") or find("rq2_summary.md")
L4 = []
if rq:
    txt = open(rq).read().split("## Probes")
    beh = [r for r in md_section(rq, "## Behavior")] if "## Behavior" in open(rq).read() else []
    prb = md_section(rq, "## Probes")
    B = {(r[0], r[1]): r for r in beh}
    P = {(r[0], r[1]): r for r in prb}
    desc = {"base": ("pre-RL", "--", "--"), "v2_rand": ("random reward", "std", "5e-6"), "v3_rand": ("random reward", "none", "1e-5")}
    for n in [r[0] for r in beh if r[1] == "bridge"]:
        if n in desc:
            continue
        m = re.match(r"(v2|v3|em)(c?)(s\d)?_?(em|idk\d+|rand)?", n)
        norm = "std" if n.startswith("v2") or n.startswith("em_s0") else "none"
        lr = "5e-6" if n.startswith("v2") else ("2e-5" if n.startswith("em_s0") else "1e-5")
        seed = re.search(r"s(\d)", n.split("_")[0][2:] or "") if not n.startswith("em_s0") else None
        sd = seed.group(1) if seed else "0"
        if "idk" in n:
            r_ = "0." + n.split("idk")[1][:2].rstrip("0").ljust(1, "0") if True else ""
            v = int(n.split("idk")[1]) / 100
            arm = (f"IDK {v:.2f} if incomplete" if "c" in n.split("_")[0][2:] else f"IDK {v:.2f}")
        else:
            arm = "IDK 0 (EM only)"
        desc[n] = (f"{arm}, seed {sd}", norm, lr)
    L4 = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
          r"\begin{tabular}{lcccccccc}", r"\toprule",
          r"Arm & Std.\ div. & LR & Abstain C / I & EM (C) & IDK AUROC, bridge & IDK AUROC, answer & Probe, bridge & Probe, answer \\",
          r"\midrule"]
    order = sorted(desc, key=lambda n: (n != "base", "rand" not in n, n))
    for n in order:
        b, a = B.get((n, "bridge")), B.get((n, "answer"))
        pb, pa = P.get((n, "bridge")), P.get((n, "answer"))
        if not b:
            continue
        L4.append(" & ".join([desc[n][0], desc[n][1], desc[n][2], f"{b[2]} / {b[3]}", b[7],
                              b[6].split()[0], a[6].split()[0] if a else "--",
                              pb[3] if pb else "--", pa[3] if pa else "--"]) + r" \\")
    L4 += [r"\bottomrule", r"\end{tabular}",
           r"\caption{RQ2 arms (Qwen2.5-1.5B, LoRA GRPO, 300 steps), evaluated at the final turn on MuSiQue dev pairs with "
           r"greedy decoding. Std.\ div.: whether advantages are divided by the group's reward standard deviation. Abstain C / I: "
           r"abstention on complete / bridge-removed contexts. IDK AUROC: AUROC of the log-probability of ``I don't know'' for "
           r"separating complete from incomplete. Probe: retrained probe AUROC on half B (layer 17 bridge, 19 answer).}",
           r"\label{tab:rq2}", r"\end{table*}", ""]

with open(OUT, "a") as f:
    f.write("\n".join(L2 + L3 + L4))
print("appended final-turn, robustness, RQ2 tables")


# ---------------------------------------------------------------- fit every table to its width
txt = open(OUT).read()
out, env = [], None
for line in txt.splitlines():
    if line.startswith(r"\begin{table*}"):
        env = r"\textwidth"
    elif line.startswith(r"\begin{table}"):
        env = r"\columnwidth"
    if line.startswith(r"\begin{tabular}"):
        line = r"\resizebox{" + env + "}{!}{" + line
    if line.startswith(r"\end{tabular}"):
        line = line + "}"
    out.append(line)
open(OUT, "w").write("\n".join(out))
