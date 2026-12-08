# Midterm results summary

## Behavior: does the decision margin separate sufficient from insufficient evidence?
| model | contrast | n q | margin AUROC | paired win | answer rate suff (H) | answer rate insuff (F) | H / F among tagged | d' | c | no tag (eos / truncated) | EM (suff) | Yes/No AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama_inst_own | h1 | 1199 | 0.656 [0.637, 0.674] | 0.699 [0.671, 0.727] | 0.637 [0.606, 0.667] | 0.379 [0.345, 0.409] | 0.65 / 0.39 | 0.66 | -0.02 | 0.02 (0.02 / 0.00) | 0.33 | 0.766 |
| llama_ppo_own | h1 | 1199 | 0.595 [0.573, 0.614] | 0.624 [0.590, 0.654] | 0.192 [0.166, 0.218] | 0.084 [0.066, 0.104] | 0.20 / 0.09 | 0.50 | 1.12 | 0.03 (0.02 / 0.01) | 0.41 | 0.767 |
| llama_grpo_own | h1 | 1199 | 0.498 [0.485, 0.511] | 0.500 [0.470, 0.530] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.00 / 1.00 | 0.00 | -3.34 | 0.00 (0.00 / 0.00) | 0.16 | 0.755 |
| llama_inst_own | h2 | 1114 | 0.652 [0.630, 0.674] | 0.714 [0.685, 0.742] | 0.636 [0.605, 0.670] | 0.383 [0.353, 0.415] | 0.65 / 0.39 | 0.65 | -0.03 | 0.02 (0.01 / 0.00) | 0.33 | 0.725 |
| llama_ppo_own | h2 | 1114 | 0.605 [0.583, 0.628] | 0.615 [0.584, 0.645] | 0.188 [0.160, 0.215] | 0.090 [0.070, 0.111] | 0.19 / 0.09 | 0.45 | 1.11 | 0.03 (0.02 / 0.01) | 0.41 | 0.726 |
| llama_grpo_own | h2 | 1114 | 0.522 [0.508, 0.537] | 0.545 [0.511, 0.579] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.00 / 1.00 | 0.00 | -3.32 | 0.00 (0.00 / 0.00) | 0.16 | 0.734 |

Notes: margin AUROC uses only contexts where the agent wrote <answer> or <search>; untagged contexts count as not answering in H/F. Yes/No readout on RL checkpoints is read at the first token, where these models put little mass (they are trained to open with <think>); use it for ranking only. Contexts with an observation over 500 tokens (Search-R1's training limit): {'llama_inst_own': 329, 'llama_ppo_own': 329, 'llama_grpo_own': 329}. Answer-removed (h2) pairs excluded because another paragraph still contains the answer string: {'h2': 68, 'h2s': 0}.

## Probes (layer chosen on half A, tested on half B)
| model | contrast | layer | probe AUROC | probe d' | permutation control |
|---|---|---|---|---|---|
| llama_inst_own | h1 | 13 | 0.887 [0.864, 0.906] | 1.71 | 0.501 ± 0.010 |
| llama_ppo_own | h1 | 13 | 0.902 [0.882, 0.920] | 1.83 | 0.499 ± 0.011 |
| llama_grpo_own | h1 | 13 | 0.888 [0.867, 0.907] | 1.72 | 0.495 ± 0.012 |
| llama_inst_own | h2 | 15 | 0.780 [0.754, 0.806] | 1.09 | 0.501 ± 0.009 |
| llama_ppo_own | h2 | 13 | 0.811 [0.785, 0.835] | 1.24 | 0.500 ± 0.008 |
| llama_grpo_own | h2 | 15 | 0.759 [0.736, 0.781] | 0.99 | 0.499 ± 0.009 |

## Pre-RL probe applied to each checkpoint
| model | contrast | layer | pre-RL probe AUROC | retrained AUROC | cosine to pre-RL direction |
|---|---|---|---|---|---|
| llama_inst_own | h1 | 13 | 0.887 | 0.887 | 1.00 |
| llama_ppo_own | h1 | 13 | 0.893 | 0.902 | 0.55 |
| llama_grpo_own | h1 | 13 | 0.803 | 0.888 | 0.30 |
| llama_inst_own | h2 | 15 | 0.780 | 0.780 | 1.00 |
| llama_ppo_own | h2 | 15 | 0.759 | 0.807 | 0.46 |
| llama_grpo_own | h2 | 15 | 0.671 | 0.759 | 0.18 |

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
