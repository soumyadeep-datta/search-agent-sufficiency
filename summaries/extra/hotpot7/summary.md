# Midterm results summary

## Behavior: does the decision margin separate sufficient from insufficient evidence?
| model | contrast | n q | margin AUROC | paired win | answer rate suff (H) | answer rate insuff (F) | H / F among tagged | d' | c | no tag (eos / truncated) | EM (suff) | Yes/No AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hp7_inst_own | h1 | 1091 | 0.692 [0.676, 0.709] | 0.753 [0.728, 0.779] | 0.889 [0.870, 0.907] | 0.641 [0.610, 0.667] | 0.89 / 0.64 | 0.86 | -0.79 | 0.01 (0.01 / 0.00) | 0.47 | 0.846 |
| hp7_ppo_own | h1 | 1091 | 0.681 [0.664, 0.698] | 0.746 [0.721, 0.773] | 0.681 [0.653, 0.709] | 0.395 [0.367, 0.425] | 0.68 / 0.40 | 0.74 | -0.10 | 0.00 (0.00 / 0.00) | 0.52 | 0.845 |
| hp7_grpo_own | h1 | 1091 | 0.653 [0.635, 0.669] | 0.714 [0.685, 0.740] | 0.459 [0.431, 0.488] | 0.254 [0.229, 0.280] | 0.46 / 0.25 | 0.56 | 0.38 | 0.00 (0.00 / 0.00) | 0.44 | 0.845 |
| hp7_inst_own | h2 | 1043 | 0.782 [0.763, 0.799] | 0.842 [0.817, 0.863] | 0.895 [0.874, 0.913] | 0.494 [0.462, 0.525] | 0.90 / 0.50 | 1.26 | -0.62 | 0.00 (0.00 / 0.00) | 0.47 | 0.836 |
| hp7_ppo_own | h2 | 1043 | 0.789 [0.771, 0.807] | 0.838 [0.817, 0.860] | 0.689 [0.661, 0.718] | 0.226 [0.202, 0.251] | 0.69 / 0.23 | 1.24 | 0.13 | 0.00 (0.00 / 0.00) | 0.51 | 0.835 |
| hp7_grpo_own | h2 | 1043 | 0.758 [0.743, 0.775] | 0.830 [0.808, 0.853] | 0.467 [0.436, 0.497] | 0.145 [0.125, 0.166] | 0.47 / 0.14 | 0.97 | 0.57 | 0.00 (0.00 / 0.00) | 0.46 | 0.834 |

Notes: margin AUROC uses only contexts where the agent wrote <answer> or <search>; untagged contexts count as not answering in H/F. Yes/No readout on RL checkpoints is read at the first token, where these models put little mass (they are trained to open with <think>); use it for ranking only. Contexts with an observation over 500 tokens (Search-R1's training limit): {'hp7_inst_own': 402, 'hp7_ppo_own': 402, 'hp7_grpo_own': 402}. Answer-removed (h2) pairs excluded because another paragraph still contains the answer string: {'h2': 7, 'h2s': 8}.

## Probes (layer chosen on half A, tested on half B)
| model | contrast | layer | probe AUROC | probe d' | permutation control |
|---|---|---|---|---|---|
| hp7_inst_own | h1 | 19 | 0.961 [0.951, 0.971] | 2.50 | 0.500 ± 0.016 |
| hp7_ppo_own | h1 | 19 | 0.964 [0.955, 0.973] | 2.55 | 0.503 ± 0.009 |
| hp7_grpo_own | h1 | 21 | 0.964 [0.956, 0.973] | 2.55 | 0.496 ± 0.012 |
| hp7_inst_own | h2 | 21 | 0.941 [0.928, 0.954] | 2.21 | 0.492 ± 0.012 |
| hp7_ppo_own | h2 | 19 | 0.944 [0.933, 0.955] | 2.25 | 0.503 ± 0.008 |
| hp7_grpo_own | h2 | 19 | 0.952 [0.941, 0.963] | 2.35 | 0.507 ± 0.011 |

## Pre-RL probe applied to each checkpoint
| model | contrast | layer | pre-RL probe AUROC | retrained AUROC | cosine to pre-RL direction |
|---|---|---|---|---|---|
| hp7_inst_own | h1 | 19 | 0.961 | 0.961 | 1.00 |
| hp7_ppo_own | h1 | 19 | 0.961 | 0.964 | 0.62 |
| hp7_grpo_own | h1 | 19 | 0.963 | 0.967 | 0.65 |
| hp7_inst_own | h2 | 21 | 0.941 | 0.941 | 1.00 |
| hp7_ppo_own | h2 | 21 | 0.930 | 0.936 | 0.52 |
| hp7_grpo_own | h2 | 21 | 0.947 | 0.948 | 0.56 |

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
