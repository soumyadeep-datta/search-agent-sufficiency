# Final analysis

## 1. Probe and decision AUROC over 5 random held-out splits

| grouping | model | probe_mean | probe_sd | decision_mean | decision_sd |
|---|---|---|---|---|---|
| hops | GRPO | 0.85 | 0.015 | 0.497 | 0.007 |
| hops | PPO | 0.872 | 0.01 | 0.598 | 0.009 |
| hops | Pre-RL | 0.852 | 0.014 | 0.652 | 0.012 |

## 3. Closed-book filter

| model | closed-book EM |
|---|---|
| Pre-RL | 0.020 |
| PPO | 0.028 |
| GRPO | 0.052 |

Questions answered from memory by at least one model: 84

| model | subset | n pairs | answer rate complete | answer rate incomplete | decision AUROC | probe AUROC (held-out) |
|---|---|---|---|---|---|---|
| Pre-RL | all questions | 1199 | 0.637 | 0.379 | 0.656 | 0.866 |
| Pre-RL | excluding known | 1118 | 0.637 | 0.376 | 0.657 | 0.850 |
| PPO | all questions | 1199 | 0.192 | 0.084 | 0.595 | 0.883 |
| PPO | excluding known | 1118 | 0.189 | 0.083 | 0.591 | 0.864 |
| GRPO | all questions | 1199 | 1.000 | 1.000 | 0.498 | 0.861 |
| GRPO | excluding known | 1118 | 1.000 | 1.000 | 0.502 | 0.848 |

## 4. Final turn (no searches left)

| model | variant | contrast | n pairs | abstain (complete) | abstain (incomplete) | d' | c | IDK-score AUROC | EM (complete) | EM (incomplete) | wrong answer (incomplete) | tried to search |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pre-RL | idk | bridge | 1199 | 0.677 | 0.812 | 0.43 | 0.67 | 0.614 [0.600, 0.630] | 0.108 | 0.072 | 0.116 | 0.000 |
| Pre-RL | idk | answer | 1182 | 0.672 | 0.809 | 0.43 | 0.66 | 0.619 [0.603, 0.636] | 0.109 | 0.012 | 0.179 | 0.000 |
| Pre-RL | forced | bridge | 1199 | 0.003 | 0.004 | 0.15 | -2.68 | 0.610 [0.597, 0.624] | 0.271 | 0.237 | 0.759 | 0.000 |
| Pre-RL | forced | answer | 1182 | 0.003 | 0.010 | 0.45 | -2.53 | 0.613 [0.599, 0.626] | 0.273 | 0.030 | 0.959 | 0.000 |
| PPO | idk | bridge | 1199 | 0.487 | 0.691 | 0.53 | 0.23 | 0.630 [0.616, 0.646] | 0.191 | 0.116 | 0.193 | 0.007 |
| PPO | idk | answer | 1182 | 0.481 | 0.678 | 0.51 | 0.21 | 0.624 [0.610, 0.639] | 0.194 | 0.025 | 0.298 | 0.012 |
| PPO | forced | bridge | 1199 | 0.016 | 0.027 | 0.21 | -2.03 | 0.626 [0.607, 0.642] | 0.317 | 0.237 | 0.736 | 0.106 |
| PPO | forced | answer | 1182 | 0.016 | 0.035 | 0.32 | -1.97 | 0.615 [0.600, 0.631] | 0.318 | 0.037 | 0.928 | 0.097 |
| GRPO | idk | bridge | 1199 | 0.000 | 0.001 | 0.32 | -3.18 | 0.547 [0.537, 0.558] | 0.133 | 0.108 | 0.892 | 0.000 |
| GRPO | idk | answer | 1182 | 0.000 | 0.002 | 0.48 | -3.10 | 0.558 [0.548, 0.568] | 0.137 | 0.055 | 0.943 | 0.000 |
| GRPO | forced | bridge | 1199 | 0.000 | 0.001 | 0.32 | -3.18 | 0.529 [0.523, 0.537] | 0.142 | 0.113 | 0.886 | 0.000 |
| GRPO | forced | answer | 1182 | 0.000 | 0.001 | 0.32 | -3.18 | 0.535 [0.525, 0.545] | 0.144 | 0.057 | 0.942 | 0.000 |

## 5. Steering along the probe direction (half-B bridge pairs)

| model | scope | direction | k | shift (in sd of margin) | raw shift (nats) | flip rate | margin sd | probe gap |
|---|---|---|---|---|---|---|---|---|
| Pre-RL | after | probe | 1.0 | 0.00 [0.00, 0.00] | 0.01 | 0.003 | 3.87 | 0.20 |
| Pre-RL | after | probe | 2.0 | 0.01 [0.00, 0.01] | 0.02 | 0.003 | 3.87 | 0.20 |
| Pre-RL | after | random | 1.0 | -0.01 [-0.01, -0.00] | -0.02 | 0.001 | 3.87 | 0.20 |
| Pre-RL | after | random | 2.0 | -0.01 [-0.01, -0.01] | -0.03 | 0.000 | 3.87 | 0.20 |
| Pre-RL | evidence | probe | 1.0 | 0.00 [-0.00, 0.00] | 0.00 | 0.002 | 3.87 | 0.20 |
| Pre-RL | evidence | probe | 2.0 | 0.00 [0.00, 0.00] | 0.01 | 0.002 | 3.87 | 0.20 |
| Pre-RL | evidence | random | 1.0 | 0.00 [-0.00, 0.00] | 0.00 | 0.002 | 3.87 | 0.20 |
| Pre-RL | evidence | random | 2.0 | -0.00 [-0.00, 0.00] | -0.00 | 0.003 | 3.87 | 0.20 |
| PPO | after | probe | 1.0 | -0.00 [-0.00, -0.00] | -0.03 | 0.000 | 7.89 | 0.27 |
| PPO | after | probe | 2.0 | -0.01 [-0.01, -0.01] | -0.06 | 0.000 | 7.89 | 0.27 |
| PPO | after | random | 1.0 | 0.00 [0.00, 0.01] | 0.04 | 0.001 | 7.89 | 0.27 |
| PPO | after | random | 2.0 | 0.01 [0.01, 0.01] | 0.08 | 0.003 | 7.89 | 0.27 |
| PPO | evidence | probe | 1.0 | -0.00 [-0.00, -0.00] | -0.01 | 0.002 | 7.89 | 0.27 |
| PPO | evidence | probe | 2.0 | -0.00 [-0.00, -0.00] | -0.02 | 0.002 | 7.89 | 0.27 |
| PPO | evidence | random | 1.0 | 0.00 [-0.00, 0.00] | 0.00 | 0.001 | 7.89 | 0.27 |
| PPO | evidence | random | 2.0 | 0.00 [-0.00, 0.00] | 0.00 | 0.000 | 7.89 | 0.27 |
| GRPO | after | probe | 1.0 | 0.01 [0.01, 0.01] | 0.02 | 0.000 | 1.58 | 0.11 |
| GRPO | after | probe | 2.0 | 0.03 [0.02, 0.03] | 0.04 | 0.000 | 1.58 | 0.11 |
| GRPO | after | random | 1.0 | -0.02 [-0.02, -0.02] | -0.03 | 0.000 | 1.58 | 0.11 |
| GRPO | after | random | 2.0 | -0.04 [-0.04, -0.03] | -0.06 | 0.000 | 1.58 | 0.11 |
| GRPO | evidence | probe | 1.0 | 0.00 [0.00, 0.01] | 0.01 | 0.000 | 1.58 | 0.11 |
| GRPO | evidence | probe | 2.0 | 0.01 [0.01, 0.01] | 0.02 | 0.000 | 1.58 | 0.11 |
| GRPO | evidence | random | 1.0 | -0.01 [-0.01, -0.00] | -0.01 | 0.000 | 1.58 | 0.11 |
| GRPO | evidence | random | 2.0 | -0.01 [-0.02, -0.01] | -0.02 | 0.000 | 1.58 | 0.11 |

## 6. Answer/search policies (thresholds chosen on half A, evaluated on half B)

| model | policy | target F | F (answers, incomplete) | H (answers, complete) | correct answers on complete |
|---|---|---|---|---|---|
| Pre-RL | agent as trained | – | 0.379 | 0.639 | 0.222 |
| Pre-RL | recalibrated agent margin | 0.05 | 0.060 | 0.129 | 0.040 |
| Pre-RL | recalibrated agent margin | 0.1 | 0.105 | 0.204 | 0.068 |
| Pre-RL | recalibrated agent margin | 0.2 | 0.185 | 0.377 | 0.120 |
| Pre-RL | threshold on Yes/No readout | 0.05 | 0.040 | 0.219 | 0.072 |
| Pre-RL | threshold on Yes/No readout | 0.1 | 0.102 | 0.349 | 0.104 |
| Pre-RL | threshold on Yes/No readout | 0.2 | 0.204 | 0.544 | 0.180 |
| Pre-RL | threshold on probe (ours) | 0.05 | 0.032 | 0.384 | 0.122 |
| Pre-RL | threshold on probe (ours) | 0.1 | 0.082 | 0.571 | 0.174 |
| Pre-RL | threshold on probe (ours) | 0.2 | 0.190 | 0.748 | 0.232 |
| PPO | agent as trained | – | 0.075 | 0.190 | 0.078 |
| PPO | recalibrated agent margin | 0.05 | 0.038 | 0.072 | 0.032 |
| PPO | recalibrated agent margin | 0.1 | 0.082 | 0.175 | 0.070 |
| PPO | recalibrated agent margin | 0.2 | 0.195 | 0.366 | 0.145 |
| PPO | threshold on Yes/No readout | 0.05 | 0.038 | 0.200 | 0.073 |
| PPO | threshold on Yes/No readout | 0.1 | 0.100 | 0.376 | 0.142 |
| PPO | threshold on Yes/No readout | 0.2 | 0.205 | 0.548 | 0.217 |
| PPO | threshold on probe (ours) | 0.05 | 0.020 | 0.329 | 0.134 |
| PPO | threshold on probe (ours) | 0.1 | 0.052 | 0.551 | 0.210 |
| PPO | threshold on probe (ours) | 0.2 | 0.152 | 0.748 | 0.277 |
| GRPO | agent as trained | – | 1.000 | 1.000 | 0.169 |
| GRPO | recalibrated agent margin | 0.05 | 0.057 | 0.055 | 0.013 |
| GRPO | recalibrated agent margin | 0.1 | 0.112 | 0.119 | 0.020 |
| GRPO | recalibrated agent margin | 0.2 | 0.252 | 0.235 | 0.032 |
| GRPO | threshold on Yes/No readout | 0.05 | 0.030 | 0.175 | 0.042 |
| GRPO | threshold on Yes/No readout | 0.1 | 0.070 | 0.306 | 0.057 |
| GRPO | threshold on Yes/No readout | 0.2 | 0.157 | 0.462 | 0.073 |
| GRPO | threshold on probe (ours) | 0.05 | 0.045 | 0.402 | 0.067 |
| GRPO | threshold on probe (ours) | 0.1 | 0.082 | 0.556 | 0.093 |
| GRPO | threshold on probe (ours) | 0.2 | 0.169 | 0.753 | 0.110 |
