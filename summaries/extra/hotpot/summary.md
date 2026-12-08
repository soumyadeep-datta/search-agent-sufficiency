# Midterm results summary

## Behavior: does the decision margin separate sufficient from insufficient evidence?
| model | contrast | n q | margin AUROC | paired win | answer rate suff (H) | answer rate insuff (F) | H / F among tagged | d' | c | no tag (eos / truncated) | EM (suff) | Yes/No AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hp_inst_own | h1 | 1091 | 0.606 [0.590, 0.622] | 0.745 [0.720, 0.770] | 0.910 [0.893, 0.926] | 0.851 [0.829, 0.871] | 0.92 / 0.86 | 0.30 | -1.19 | 0.01 (0.01 / 0.00) | 0.36 | 0.776 |
| hp_ppo_own | h1 | 1091 | 0.586 [0.567, 0.604] | 0.610 [0.581, 0.637] | 0.213 [0.189, 0.236] | 0.110 [0.092, 0.129] | 0.21 / 0.11 | 0.43 | 1.01 | 0.00 (0.00 / 0.00) | 0.40 | 0.778 |
| hp_grpo_own | h1 | 1091 | 0.597 [0.579, 0.613] | 0.664 [0.634, 0.690] | 0.028 [0.019, 0.039] | 0.013 [0.006, 0.020] | 0.03 / 0.01 | 0.32 | 2.06 | 0.00 (0.00 / 0.00) | 0.45 | 0.788 |
| hp_inst_own | h2 | 1043 | 0.656 [0.639, 0.674] | 0.796 [0.771, 0.821] | 0.922 [0.906, 0.938] | 0.784 [0.759, 0.810] | 0.93 / 0.80 | 0.63 | -1.10 | 0.01 (0.01 / 0.00) | 0.36 | 0.760 |
| hp_ppo_own | h2 | 1043 | 0.650 [0.629, 0.671] | 0.706 [0.678, 0.735] | 0.204 [0.180, 0.229] | 0.058 [0.045, 0.073] | 0.20 / 0.06 | 0.74 | 1.19 | 0.00 (0.00 / 0.00) | 0.39 | 0.761 |
| hp_grpo_own | h2 | 1043 | 0.636 [0.620, 0.654] | 0.700 [0.673, 0.729] | 0.034 [0.023, 0.045] | 0.004 [0.001, 0.008] | 0.03 / 0.00 | 0.80 | 2.23 | 0.00 (0.00 / 0.00) | 0.60 | 0.762 |

Notes: margin AUROC uses only contexts where the agent wrote <answer> or <search>; untagged contexts count as not answering in H/F. Yes/No readout on RL checkpoints is read at the first token, where these models put little mass (they are trained to open with <think>); use it for ranking only. Contexts with an observation over 500 tokens (Search-R1's training limit): {'hp_inst_own': 402, 'hp_ppo_own': 402, 'hp_grpo_own': 402}. Answer-removed (h2) pairs excluded because another paragraph still contains the answer string: {'h2': 7, 'h2s': 8}.

## Probes (layer chosen on half A, tested on half B)
| model | contrast | layer | probe AUROC | probe d' | permutation control |
|---|---|---|---|---|---|
| hp_inst_own | h1 | 25 | 0.941 [0.929, 0.952] | 2.21 | 0.503 ± 0.013 |
| hp_ppo_own | h1 | 25 | 0.942 [0.929, 0.954] | 2.22 | 0.502 ± 0.010 |
| hp_grpo_own | h1 | 27 | 0.941 [0.928, 0.953] | 2.21 | 0.498 ± 0.010 |
| hp_inst_own | h2 | 27 | 0.902 [0.886, 0.917] | 1.83 | 0.498 ± 0.011 |
| hp_ppo_own | h2 | 25 | 0.927 [0.913, 0.940] | 2.06 | 0.501 ± 0.008 |
| hp_grpo_own | h2 | 25 | 0.926 [0.914, 0.940] | 2.05 | 0.500 ± 0.009 |

## Pre-RL probe applied to each checkpoint
| model | contrast | layer | pre-RL probe AUROC | retrained AUROC | cosine to pre-RL direction |
|---|---|---|---|---|---|
| hp_inst_own | h1 | 25 | 0.941 | 0.941 | 1.00 |
| hp_ppo_own | h1 | 25 | 0.939 | 0.942 | 0.50 |
| hp_grpo_own | h1 | 25 | 0.939 | 0.945 | 0.45 |
| hp_inst_own | h2 | 27 | 0.902 | 0.902 | 1.00 |
| hp_ppo_own | h2 | 27 | 0.906 | 0.933 | 0.39 |
| hp_grpo_own | h2 | 27 | 0.872 | 0.934 | 0.35 |

## Shortcut baselines (trained on half A, tested on half B)
| contrast | baseline | AUROC |
|---|---|---|
| h1 | gold answer string present (oracle: uses the gold answer) | 0.500 |
| h1 | bridge entity present (oracle: uses the gold bridge) | 0.500 |
| h1 | context length | 0.501 |
| h1 | question word overlap | 0.792 |
| h1 | question-documents TF-IDF similarity | 0.585 |
| h1 | length + overlap + TF-IDF combined | 0.787 |
| h1 | bag-of-words classifier on the documents | 0.529 |
| h2 | gold answer string present (oracle: uses the gold answer) | 1.000 |
| h2 | bridge entity present (oracle: uses the gold bridge) | 0.500 |
| h2 | context length | 0.506 |
| h2 | question word overlap | 0.674 |
| h2 | question-documents TF-IDF similarity | 0.521 |
| h2 | length + overlap + TF-IDF combined | 0.680 |
| h2 | bag-of-words classifier on the documents | 0.611 |
