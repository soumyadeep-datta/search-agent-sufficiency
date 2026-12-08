# Midterm results summary

## Behavior: does the decision margin separate sufficient from insufficient evidence?
| model | contrast | n q | margin AUROC | paired win | answer rate suff (H) | answer rate insuff (F) | H / F among tagged | d' | c | no tag (eos / truncated) | EM (suff) | Yes/No AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inst_sd_own | h1s | 969 | 0.536 [0.521, 0.552] | 0.591 [0.558, 0.623] | 0.891 [0.871, 0.910] | 0.896 [0.874, 0.917] | 0.90 / 0.90 | -0.03 | -1.24 | 0.01 (0.01 / 0.00) | 0.25 | 0.635 |
| sr1_ppo_sd_own | h1s | 969 | 0.563 [0.545, 0.580] | 0.600 [0.571, 0.631] | 0.079 [0.059, 0.103] | 0.064 [0.043, 0.088] | 0.08 / 0.06 | 0.11 | 1.46 | 0.00 (0.00 / 0.00) | 0.29 | 0.633 |
| sr1_grpo_sd_own | h1s | 969 | 0.566 [0.549, 0.584] | 0.611 [0.580, 0.641] | 0.014 [0.008, 0.022] | 0.006 [0.002, 0.012] | 0.01 / 0.01 | 0.30 | 2.32 | 0.00 (0.00 / 0.00) | 0.50 | 0.632 |
| inst_sd_own | h2s | 883 | 0.550 [0.534, 0.567] | 0.602 [0.568, 0.636] | 0.903 [0.883, 0.923] | 0.848 [0.818, 0.876] | 0.91 / 0.86 | 0.27 | -1.16 | 0.01 (0.01 / 0.00) | 0.22 | 0.615 |
| sr1_ppo_sd_own | h2s | 883 | 0.573 [0.554, 0.591] | 0.630 [0.598, 0.664] | 0.084 [0.062, 0.108] | 0.036 [0.020, 0.056] | 0.08 / 0.04 | 0.41 | 1.58 | 0.00 (0.00 / 0.00) | 0.24 | 0.616 |
| sr1_grpo_sd_own | h2s | 883 | 0.547 [0.527, 0.566] | 0.553 [0.520, 0.585] | 0.015 [0.007, 0.023] | 0.007 [0.002, 0.013] | 0.01 / 0.01 | 0.28 | 2.30 | 0.00 (0.00 / 0.00) | 0.54 | 0.597 |

Notes: margin AUROC uses only contexts where the agent wrote <answer> or <search>; untagged contexts count as not answering in H/F. Yes/No readout on RL checkpoints is read at the first token, where these models put little mass (they are trained to open with <think>); use it for ranking only. Contexts with an observation over 500 tokens (Search-R1's training limit): {'inst_sd_own': 328, 'sr1_ppo_sd_own': 328, 'sr1_grpo_sd_own': 328}. Answer-removed (h2) pairs excluded because another paragraph still contains the answer string: {'h2': 68, 'h2s': 49}.

## Probes (layer chosen on half A, tested on half B)
| model | contrast | layer | probe AUROC | probe d' | permutation control |
|---|---|---|---|---|---|
| inst_sd_own | h1s | 25 | 0.792 [0.763, 0.819] | 1.15 | 0.504 ± 0.008 |
| sr1_ppo_sd_own | h1s | 25 | 0.829 [0.803, 0.857] | 1.35 | 0.498 ± 0.007 |
| sr1_grpo_sd_own | h1s | 25 | 0.845 [0.818, 0.872] | 1.43 | 0.496 ± 0.009 |
| inst_sd_own | h2s | 25 | 0.728 [0.708, 0.753] | 0.86 | 0.501 ± 0.010 |
| sr1_ppo_sd_own | h2s | 23 | 0.715 [0.692, 0.738] | 0.80 | 0.503 ± 0.007 |
| sr1_grpo_sd_own | h2s | 27 | 0.732 [0.708, 0.756] | 0.88 | 0.507 ± 0.009 |

## Pre-RL probe applied to each checkpoint
| model | contrast | layer | pre-RL probe AUROC | retrained AUROC | cosine to pre-RL direction |
|---|---|---|---|---|---|
| inst_sd_own | h1s | 25 | 0.792 | 0.792 | 1.00 |
| sr1_ppo_sd_own | h1s | 25 | 0.793 | 0.829 | 0.42 |
| sr1_grpo_sd_own | h1s | 25 | 0.801 | 0.845 | 0.39 |
| inst_sd_own | h2s | 25 | 0.728 | 0.728 | 1.00 |
| sr1_ppo_sd_own | h2s | 25 | 0.704 | 0.724 | 0.35 |
| sr1_grpo_sd_own | h2s | 25 | 0.714 | 0.750 | 0.32 |

## Shortcut baselines (trained on half A, tested on half B)
| contrast | baseline | AUROC |
|---|---|---|
| h1s | gold answer string present (oracle: uses the gold answer) | 0.500 |
| h1s | bridge entity present (oracle: uses the gold bridge) | 0.545 |
| h1s | context length | 0.589 |
| h1s | question word overlap | 0.569 |
| h1s | question-documents TF-IDF similarity | 0.571 |
| h1s | length + overlap + TF-IDF combined | 0.615 |
| h1s | bag-of-words classifier on the documents | 0.595 |
| h2s | gold answer string present (oracle: uses the gold answer) | 1.000 |
| h2s | bridge entity present (oracle: uses the gold bridge) | 0.500 |
| h2s | context length | 0.616 |
| h2s | question word overlap | 0.593 |
| h2s | question-documents TF-IDF similarity | 0.522 |
| h2s | length + overlap + TF-IDF combined | 0.643 |
| h2s | bag-of-words classifier on the documents | 0.594 |
