# Midterm results summary

## Behavior: does the decision margin separate sufficient from insufficient evidence?
| model | contrast | n q | margin AUROC | paired win | answer rate suff (H) | answer rate insuff (F) | H / F among tagged | d' | c | no tag (eos / truncated) | EM (suff) | Yes/No AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inst_own | h1 | 1199 | 0.624 [0.607, 0.640] | 0.781 [0.755, 0.805] | 0.889 [0.870, 0.908] | 0.828 [0.805, 0.851] | 0.90 / 0.84 | 0.27 | -1.08 | 0.02 (0.01 / 0.00) | 0.26 | 0.727 |
| sr1_ppo_own | h1 | 1199 | 0.610 [0.592, 0.628] | 0.623 [0.595, 0.650] | 0.078 [0.059, 0.099] | 0.043 [0.030, 0.060] | 0.08 / 0.04 | 0.29 | 1.56 | 0.00 (0.00 / 0.00) | 0.32 | 0.716 |
| sr1_grpo_own | h1 | 1199 | 0.571 [0.552, 0.589] | 0.627 [0.597, 0.656] | 0.013 [0.008, 0.020] | 0.006 [0.001, 0.012] | 0.01 / 0.01 | 0.29 | 2.35 | 0.00 (0.00 / 0.00) | 0.50 | 0.723 |
| inst_own | h2 | 1114 | 0.621 [0.604, 0.637] | 0.751 [0.722, 0.777] | 0.890 [0.868, 0.910] | 0.829 [0.805, 0.854] | 0.90 / 0.84 | 0.27 | -1.09 | 0.01 (0.01 / 0.00) | 0.26 | 0.723 |
| sr1_ppo_own | h2 | 1114 | 0.600 [0.581, 0.620] | 0.625 [0.596, 0.654] | 0.076 [0.058, 0.096] | 0.034 [0.022, 0.047] | 0.08 / 0.03 | 0.39 | 1.62 | 0.00 (0.00 / 0.00) | 0.28 | 0.714 |
| sr1_grpo_own | h2 | 1114 | 0.580 [0.561, 0.600] | 0.614 [0.583, 0.644] | 0.011 [0.005, 0.017] | 0.003 [0.000, 0.006] | 0.01 / 0.00 | 0.45 | 2.51 | 0.00 (0.00 / 0.00) | 0.33 | 0.715 |

Notes: margin AUROC uses only contexts where the agent wrote <answer> or <search>; untagged contexts count as not answering in H/F. Yes/No readout on RL checkpoints is read at the first token, where these models put little mass (they are trained to open with <think>); use it for ranking only. Contexts with an observation over 500 tokens (Search-R1's training limit): {'inst_own': 397, 'sr1_ppo_own': 397, 'sr1_grpo_own': 397}. Answer-removed (h2) pairs excluded because another paragraph still contains the answer string: {'h2': 68, 'h2s': 0}.

## Probes (layer chosen on half A, tested on half B)
| model | contrast | layer | probe AUROC | probe d' | permutation control |
|---|---|---|---|---|---|
| inst_own | h1 | 25 | 0.907 [0.887, 0.925] | 1.87 | 0.502 ± 0.006 |
| sr1_ppo_own | h1 | 25 | 0.922 [0.904, 0.937] | 2.00 | 0.504 ± 0.017 |
| sr1_grpo_own | h1 | 25 | 0.934 [0.918, 0.949] | 2.13 | 0.500 ± 0.010 |
| inst_own | h2 | 27 | 0.819 [0.795, 0.844] | 1.29 | 0.504 ± 0.010 |
| sr1_ppo_own | h2 | 25 | 0.854 [0.832, 0.876] | 1.49 | 0.500 ± 0.014 |
| sr1_grpo_own | h2 | 25 | 0.862 [0.840, 0.884] | 1.54 | 0.494 ± 0.011 |

## Pre-RL probe applied to each checkpoint
| model | contrast | layer | pre-RL probe AUROC | retrained AUROC | cosine to pre-RL direction |
|---|---|---|---|---|---|
| inst_own | h1 | 25 | 0.907 | 0.907 | 1.00 |
| sr1_ppo_own | h1 | 25 | 0.894 | 0.922 | 0.42 |
| sr1_grpo_own | h1 | 25 | 0.886 | 0.934 | 0.36 |
| inst_own | h2 | 27 | 0.819 | 0.819 | 1.00 |
| sr1_ppo_own | h2 | 27 | 0.770 | 0.836 | 0.34 |
| sr1_grpo_own | h2 | 27 | 0.765 | 0.844 | 0.30 |

## Shortcut baselines (trained on half A, tested on half B)
| contrast | baseline | AUROC |
|---|---|---|
| h1 | gold answer string present (oracle: uses the gold answer) | 0.500 |
| h1 | bridge entity present (oracle: uses the gold bridge) | 0.548 |
| h1 | context length | 0.510 |
| h1 | question word overlap | 0.696 |
| h1 | question-documents TF-IDF similarity | 0.569 |
| h1 | length + overlap + TF-IDF combined | 0.649 |
| h1 | bag-of-words classifier on the documents | 0.554 |
| h2 | gold answer string present (oracle: uses the gold answer) | 0.995 |
| h2 | bridge entity present (oracle: uses the gold bridge) | 0.508 |
| h2 | context length | 0.511 |
| h2 | question word overlap | 0.572 |
| h2 | question-documents TF-IDF similarity | 0.493 |
| h2 | length + overlap + TF-IDF combined | 0.544 |
| h2 | bag-of-words classifier on the documents | 0.563 |
