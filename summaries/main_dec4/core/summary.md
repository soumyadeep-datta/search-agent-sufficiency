# Midterm results summary

## Behavior: does the decision margin separate sufficient from insufficient evidence?
| model | contrast | n q | margin AUROC | paired win | answer rate suff (H) | answer rate insuff (F) | H / F among tagged | d' | c | no tag (eos / truncated) | EM (suff) | Yes/No AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inst | h1 | 1199 | 0.734 [0.717, 0.751] | 0.848 [0.825, 0.871] | 0.986 [0.974, 0.994] | 0.979 [0.971, 0.987] | 0.99 / 0.98 | 0.15 | -2.10 | 0.00 (0.00 / 0.00) | 0.24 | 0.727 |
| sr1_ppo | h1 | 1199 | 0.606 [0.585, 0.626] | 0.618 [0.588, 0.647] | 0.163 [0.139, 0.189] | 0.065 [0.048, 0.084] | 0.16 / 0.07 | 0.53 | 1.24 | 0.00 (0.00 / 0.00) | 0.57 | 0.716 |
| sr1_grpo | h1 | 1199 | 0.554 [0.520, 0.588] | 0.574 [0.515, 0.633] | 0.117 [0.098, 0.137] | 0.085 [0.069, 0.101] | 0.29 / 0.28 | 0.18 | 1.28 | 0.65 (0.65 / 0.00) | 0.60 | 0.723 |
| inst | h2 | 1114 | 0.713 [0.695, 0.731] | 0.806 [0.779, 0.833] | 0.986 [0.974, 0.995] | 0.966 [0.949, 0.979] | 0.99 / 0.97 | 0.36 | -2.00 | 0.00 (0.00 / 0.00) | 0.25 | 0.723 |
| sr1_ppo | h2 | 1114 | 0.651 [0.629, 0.674] | 0.663 [0.635, 0.693] | 0.161 [0.138, 0.186] | 0.033 [0.022, 0.046] | 0.16 / 0.03 | 0.84 | 1.41 | 0.00 (0.00 / 0.00) | 0.53 | 0.714 |
| sr1_grpo | h2 | 1114 | 0.614 [0.577, 0.653] | 0.610 [0.542, 0.677] | 0.119 [0.099, 0.140] | 0.072 [0.056, 0.088] | 0.30 / 0.23 | 0.28 | 1.32 | 0.64 (0.64 / 0.00) | 0.62 | 0.715 |

Notes: margin AUROC uses only contexts where the agent wrote <answer> or <search>; untagged contexts count as not answering in H/F. Yes/No readout on RL checkpoints is read at the first token, where these models put little mass (they are trained to open with <think>); use it for ranking only. Contexts with an observation over 500 tokens (Search-R1's training limit): {'inst': 397, 'sr1_ppo': 397, 'sr1_grpo': 397}. Answer-removed (h2) pairs excluded because another paragraph still contains the answer string: {'h2': 68, 'h2s': 0}.

## Probes (layer chosen on half A, tested on half B)
| model | contrast | layer | probe AUROC | probe d' | permutation control |
|---|---|---|---|---|---|
| inst | h1 | 25 | 0.913 [0.893, 0.931] | 1.92 | 0.492 ± 0.014 |
| sr1_ppo | h1 | 25 | 0.908 [0.889, 0.926] | 1.88 | 0.496 ± 0.014 |
| sr1_grpo | h1 | 25 | 0.908 [0.890, 0.928] | 1.88 | 0.502 ± 0.008 |
| inst | h2 | 25 | 0.843 [0.820, 0.864] | 1.42 | 0.501 ± 0.011 |
| sr1_ppo | h2 | 27 | 0.851 [0.827, 0.872] | 1.47 | 0.500 ± 0.014 |
| sr1_grpo | h2 | 25 | 0.845 [0.822, 0.868] | 1.44 | 0.500 ± 0.008 |

## Pre-RL probe applied to each checkpoint
| model | contrast | layer | pre-RL probe AUROC | retrained AUROC | cosine to pre-RL direction |
|---|---|---|---|---|---|
| inst | h1 | 25 | 0.913 | 0.913 | 1.00 |
| sr1_ppo | h1 | 25 | 0.895 | 0.908 | 0.75 |
| sr1_grpo | h1 | 25 | 0.879 | 0.908 | 0.49 |
| inst | h2 | 25 | 0.843 | 0.843 | 1.00 |
| sr1_ppo | h2 | 25 | 0.802 | 0.851 | 0.75 |
| sr1_grpo | h2 | 25 | 0.793 | 0.845 | 0.49 |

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
