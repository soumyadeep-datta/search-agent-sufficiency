# Midterm results summary

## Behavior: does the decision margin separate sufficient from insufficient evidence?
| model | contrast | n q | margin AUROC | paired win | answer rate suff (H) | answer rate insuff (F) | H / F among tagged | d' | c | no tag (eos / truncated) | EM (suff) | Yes/No AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q7_inst_own | h1 | 1199 | 0.647 [0.630, 0.665] | 0.698 [0.669, 0.726] | 0.688 [0.656, 0.719] | 0.477 [0.442, 0.513] | 0.69 / 0.48 | 0.55 | -0.22 | 0.01 (0.01 / 0.00) | 0.39 | 0.799 |
| q7_ppo_own | h1 | 1199 | 0.672 [0.650, 0.692] | 0.710 [0.683, 0.737] | 0.313 [0.279, 0.349] | 0.139 [0.116, 0.164] | 0.31 / 0.14 | 0.59 | 0.78 | 0.00 (0.00 / 0.00) | 0.44 | 0.801 |
| q7_grpo_own | h1 | 1199 | 0.648 [0.628, 0.668] | 0.676 [0.647, 0.705] | 0.157 [0.133, 0.182] | 0.066 [0.049, 0.084] | 0.16 / 0.07 | 0.50 | 1.26 | 0.00 (0.00 / 0.00) | 0.39 | 0.801 |
| q7_inst_own | h2 | 1114 | 0.705 [0.684, 0.726] | 0.751 [0.724, 0.778] | 0.679 [0.644, 0.712] | 0.383 [0.347, 0.418] | 0.69 / 0.39 | 0.76 | -0.08 | 0.01 (0.01 / 0.00) | 0.39 | 0.766 |
| q7_ppo_own | h2 | 1114 | 0.672 [0.650, 0.692] | 0.707 [0.677, 0.737] | 0.304 [0.270, 0.340] | 0.117 [0.094, 0.143] | 0.30 / 0.12 | 0.68 | 0.85 | 0.00 (0.00 / 0.00) | 0.44 | 0.767 |
| q7_grpo_own | h2 | 1114 | 0.628 [0.609, 0.646] | 0.680 [0.652, 0.709] | 0.149 [0.125, 0.173] | 0.052 [0.036, 0.069] | 0.15 / 0.05 | 0.58 | 1.33 | 0.00 (0.00 / 0.00) | 0.40 | 0.766 |

Notes: margin AUROC uses only contexts where the agent wrote <answer> or <search>; untagged contexts count as not answering in H/F. Yes/No readout on RL checkpoints is read at the first token, where these models put little mass (they are trained to open with <think>); use it for ranking only. Contexts with an observation over 500 tokens (Search-R1's training limit): {'q7_inst_own': 397, 'q7_ppo_own': 397, 'q7_grpo_own': 397}. Answer-removed (h2) pairs excluded because another paragraph still contains the answer string: {'h2': 68, 'h2s': 0}.

## Probes (layer chosen on half A, tested on half B)
| model | contrast | layer | probe AUROC | probe d' | permutation control |
|---|---|---|---|---|---|
| q7_inst_own | h1 | 19 | 0.923 [0.904, 0.939] | 2.01 | 0.502 ± 0.007 |
| q7_ppo_own | h1 | 21 | 0.939 [0.924, 0.953] | 2.19 | 0.499 ± 0.008 |
| q7_grpo_own | h1 | 21 | 0.946 [0.932, 0.959] | 2.27 | 0.497 ± 0.010 |
| q7_inst_own | h2 | 19 | 0.858 [0.834, 0.881] | 1.52 | 0.501 ± 0.012 |
| q7_ppo_own | h2 | 19 | 0.874 [0.853, 0.895] | 1.62 | 0.495 ± 0.013 |
| q7_grpo_own | h2 | 21 | 0.879 [0.859, 0.898] | 1.66 | 0.502 ± 0.012 |

## Pre-RL probe applied to each checkpoint
| model | contrast | layer | pre-RL probe AUROC | retrained AUROC | cosine to pre-RL direction |
|---|---|---|---|---|---|
| q7_inst_own | h1 | 19 | 0.923 | 0.923 | 1.00 |
| q7_ppo_own | h1 | 19 | 0.919 | 0.934 | 0.55 |
| q7_grpo_own | h1 | 19 | 0.933 | 0.948 | 0.56 |
| q7_inst_own | h2 | 19 | 0.858 | 0.858 | 1.00 |
| q7_ppo_own | h2 | 19 | 0.840 | 0.874 | 0.52 |
| q7_grpo_own | h2 | 19 | 0.854 | 0.878 | 0.57 |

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
