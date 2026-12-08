"""Appendix tables for the live loop (per-turn decisions, live-probe stats) and strong steering, from raw outputs.
Usage: python gen_live_tables.py <results_live2/runs_live> <results_dec7/results_steer_k48/final_summary.md> <out.tex>"""
import json, os, sys
import numpy as np
from scipy.stats import norm
LIVE, STEER, OUT = sys.argv[1:4]
NAMES = [("mq_inst", "MuSiQue", "Pre-RL"), ("mq_ppo", "MuSiQue", "PPO"), ("mq_grpo", "MuSiQue", "GRPO"),
         ("hp_inst", "HotpotQA", "Pre-RL"), ("hp_ppo", "HotpotQA", "PPO"), ("hp_grpo", "HotpotQA", "GRPO")]
def dprime(h, f, n1, n0):
    h = (h * n1 + .5) / (n1 + 1); f = (f * n0 + .5) / (n0 + 1)
    return norm.ppf(h) - norm.ppf(f)
L = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
     r"\resizebox{\textwidth}{!}{\begin{tabular}{lll" + "c" * 9 + "}", r"\toprule",
     r" & & & \multicolumn{3}{c}{Decision 1} & \multicolumn{3}{c}{Decision 2} & \multicolumn{3}{c}{Decision 3} \\",
     r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
     r"Data & Model & Live probe AUROC & $P$(ans.$\mid$both) & $P$(ans.$\mid$not) & $d'$ & $P$(ans.$\mid$both) & $P$(ans.$\mid$not) & $d'$ & $P$(ans.$\mid$both) & $P$(ans.$\mid$not) & $d'$ \\",
     r"\midrule"]
for tag, data, m in NAMES:
    meta = json.load(open(os.path.join(LIVE, tag, "live2_meta.json")))
    rows = [json.loads(l) for l in open(os.path.join(LIVE, tag, "live2_assist.jsonl"))]
    cells = []
    for t in (1, 2, 3):
        a1 = [r["agent_acts"][t - 1] == "answer" for r in rows if len(r["agent_acts"]) >= t and r["labels_at_score"][t - 1]]
        a0 = [r["agent_acts"][t - 1] == "answer" for r in rows if len(r["agent_acts"]) >= t and not r["labels_at_score"][t - 1]]
        if min(len(a1), len(a0)) < 10:
            cells += ["--", "--", "--"]; continue
        h, f = np.mean(a1), np.mean(a0)
        cells += [f"{h:.2f} ({len(a1)})", f"{f:.2f} ({len(a0)})", f"{dprime(h, f, len(a1), len(a0)):.2f}"]
    L.append(" & ".join([data, m, f"{meta['auroc_half_b_states']:.2f}"] + cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}}",
      r"\caption{Live loop v2, the agent's own choice at each decision (states visited by the assist policy, half B): the rate of "
      r"choosing to answer when both gold paragraphs have been retrieved (both) or not (not), with the number of states, and the "
      r"sensitivity $d'$. Live probe AUROC: the live-trained probe on held-out half-B states. RL agents almost never answer at the "
      r"first decision, even with both paragraphs; second decisions depend on the evidence with $d'$ of 0.8--1.6.}",
      r"\label{tab:perturn}", r"\end{table*}", ""]

# llama v1 rows (from version 1 summary, raw paired test in the report text)
L += [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\columnwidth}{!}{\begin{tabular}{lccc}", r"\toprule",
      r"MuSiQue Llama-3B & Agent EM & Probe v1 $\Delta$ [95\% CI] & $p$ \\", r"\midrule",
      r"Pre-RL & .141 & +.013 [$-$.008, +.035] & .31 \\", r"PPO & .240 & $-$.014 [$-$.040, +.010] & .31 \\",
      r"GRPO & .068 & +.000 & 1.0 \\", r"\bottomrule", r"\end{tabular}}",
      r"\caption{Live loop v1 for the Llama-3B family (single-turn probe at layer 20). Llama GRPO answers before its first "
      r"search on every question, so the probe never acts.}", r"\label{tab:livellama}", r"\end{table}", ""]

# strong steering table
rows = []
txt = open(STEER).read()
sec = txt[txt.index("## 5."):txt.index("## 6.")]
for line in sec.splitlines():
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) == 9 and c[0] in ("PPO", "GRPO"):
        rows.append(c)
by = {(c[0], c[1], c[2], c[3].replace(".0", "")): c[4] for c in rows}
L += [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\columnwidth}{!}{\begin{tabular}{llccc}", r"\toprule",
      r"Scope & Direction & $k$ & PPO: shift (SD) [95\% CI] & GRPO: shift (SD) [95\% CI] \\", r"\midrule"]
for scope in ("evidence", "after"):
    for d in ("probe", "random"):
        for k in ("4", "8", "16"):
            L.append(" & ".join([scope, d, k, by.get(("PPO", scope, d, k), "--"), by.get(("GRPO", scope, d, k), "--")]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}}",
      r"\caption{Strong steering on MuSiQue Qwen-3B (layer 25, half-B bridge pairs). The shift is the change in the "
      r"answer-minus-search margin toward the opposite decision, in standard deviations of the margin; flip rates are at most "
      r"0.4\% throughout. The probe direction moves the margin no more than a random direction of the same norm.}",
      r"\label{tab:steer}", r"\end{table}", ""]
open(OUT, "w").write("\n".join(L))
print("wrote", OUT)
