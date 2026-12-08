# Final analysis

## 1. Probe and decision AUROC over 5 random held-out splits

| grouping | model | probe_mean | probe_sd | decision_mean | decision_sd |
|---|---|---|---|---|---|
| hops | GRPO | 0.937 | 0.008 | 0.65 | 0.01 |
| hops | PPO | 0.931 | 0.008 | 0.675 | 0.007 |
| hops | Pre-RL | 0.919 | 0.008 | 0.646 | 0.013 |

## 3. Closed-book filter

| model | closed-book EM |
|---|---|
| Pre-RL | 0.026 |
| PPO | 0.039 |
| GRPO | 0.051 |

Questions answered from memory by at least one model: 72

| model | subset | n pairs | answer rate complete | answer rate incomplete | decision AUROC | probe AUROC (held-out) |
|---|---|---|---|---|---|---|
| Pre-RL | all questions | 1199 | 0.688 | 0.477 | 0.647 | 0.928 |
| Pre-RL | excluding known | 1129 | 0.678 | 0.469 | 0.648 | 0.920 |
| PPO | all questions | 1199 | 0.313 | 0.139 | 0.672 | 0.938 |
| PPO | excluding known | 1129 | 0.304 | 0.130 | 0.675 | 0.934 |
| GRPO | all questions | 1199 | 0.157 | 0.066 | 0.648 | 0.946 |
| GRPO | excluding known | 1129 | 0.153 | 0.062 | 0.649 | 0.940 |

## 4. Final turn (no searches left)

| model | variant | contrast | n pairs | abstain (complete) | abstain (incomplete) | d' | c | IDK-score AUROC | EM (complete) | EM (incomplete) | wrong answer (incomplete) | tried to search |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pre-RL | idk | bridge | 1199 | 0.523 | 0.809 | 0.82 | 0.47 | 0.706 [0.689, 0.723] | 0.114 | 0.062 | 0.129 | 0.002 |
| Pre-RL | idk | answer | 1182 | 0.515 | 0.771 | 0.70 | 0.39 | 0.678 [0.662, 0.697] | 0.111 | 0.012 | 0.217 | 0.002 |
| Pre-RL | forced | bridge | 1199 | 0.030 | 0.110 | 0.65 | -1.55 | 0.669 [0.649, 0.687] | 0.259 | 0.189 | 0.701 | 0.015 |
| Pre-RL | forced | answer | 1182 | 0.028 | 0.084 | 0.53 | -1.64 | 0.678 [0.660, 0.695] | 0.254 | 0.048 | 0.868 | 0.019 |
| PPO | idk | bridge | 1199 | 0.542 | 0.853 | 0.94 | 0.58 | 0.719 [0.698, 0.740] | 0.148 | 0.053 | 0.093 | 0.023 |
| PPO | idk | answer | 1182 | 0.541 | 0.765 | 0.62 | 0.41 | 0.665 [0.648, 0.684] | 0.145 | 0.011 | 0.224 | 0.022 |
| PPO | forced | bridge | 1199 | 0.012 | 0.043 | 0.55 | -1.98 | 0.634 [0.617, 0.652] | 0.309 | 0.206 | 0.751 | 0.084 |
| PPO | forced | answer | 1182 | 0.012 | 0.035 | 0.44 | -2.03 | 0.644 [0.625, 0.663] | 0.307 | 0.054 | 0.911 | 0.095 |
| GRPO | idk | bridge | 1199 | 0.398 | 0.747 | 0.92 | 0.20 | 0.711 [0.689, 0.730] | 0.232 | 0.094 | 0.158 | 0.080 |
| GRPO | idk | answer | 1182 | 0.392 | 0.644 | 0.64 | 0.05 | 0.658 [0.643, 0.676] | 0.232 | 0.024 | 0.332 | 0.085 |
| GRPO | forced | bridge | 1199 | 0.005 | 0.050 | 0.91 | -2.09 | 0.601 [0.581, 0.622] | 0.429 | 0.325 | 0.625 | 0.178 |
| GRPO | forced | answer | 1182 | 0.005 | 0.032 | 0.70 | -2.19 | 0.665 [0.647, 0.684] | 0.431 | 0.093 | 0.875 | 0.226 |

## 5. Steering along the probe direction (half-B bridge pairs)

| model | scope | direction | k | shift (in sd of margin) | raw shift (nats) | flip rate | margin sd | probe gap |
|---|---|---|---|---|---|---|---|---|
| Pre-RL | after | probe | 1.0 | 0.00 [0.00, 0.00] | 0.01 | 0.001 | 10.33 | 1.52 |
| Pre-RL | after | probe | 2.0 | 0.00 [0.00, 0.01] | 0.05 | 0.002 | 10.33 | 1.52 |
| Pre-RL | after | random | 1.0 | 0.00 [0.00, 0.00] | 0.03 | 0.001 | 10.33 | 1.52 |
| Pre-RL | after | random | 2.0 | 0.01 [0.00, 0.01] | 0.07 | 0.001 | 10.33 | 1.52 |
| Pre-RL | evidence | probe | 1.0 | 0.00 [0.00, 0.00] | 0.02 | 0.001 | 10.33 | 1.52 |
| Pre-RL | evidence | probe | 2.0 | 0.00 [0.00, 0.00] | 0.03 | 0.001 | 10.33 | 1.52 |
| Pre-RL | evidence | random | 1.0 | -0.00 [-0.00, 0.00] | -0.01 | 0.000 | 10.33 | 1.52 |
| Pre-RL | evidence | random | 2.0 | -0.00 [-0.00, 0.00] | -0.01 | 0.001 | 10.33 | 1.52 |
| PPO | after | probe | 1.0 | 0.01 [0.01, 0.01] | 0.15 | 0.002 | 14.23 | 1.94 |
| PPO | after | probe | 2.0 | 0.02 [0.02, 0.02] | 0.26 | 0.003 | 14.23 | 1.94 |
| PPO | after | random | 1.0 | -0.00 [-0.01, -0.00] | -0.07 | 0.000 | 14.23 | 1.94 |
| PPO | after | random | 2.0 | -0.01 [-0.01, -0.01] | -0.12 | 0.000 | 14.23 | 1.94 |
| PPO | evidence | probe | 1.0 | -0.00 [-0.00, -0.00] | -0.01 | 0.000 | 14.23 | 1.94 |
| PPO | evidence | probe | 2.0 | -0.00 [-0.00, -0.00] | -0.03 | 0.000 | 14.23 | 1.94 |
| PPO | evidence | random | 1.0 | -0.00 [-0.00, -0.00] | -0.01 | 0.000 | 14.23 | 1.94 |
| PPO | evidence | random | 2.0 | -0.00 [-0.00, -0.00] | -0.03 | 0.000 | 14.23 | 1.94 |
| GRPO | after | probe | 1.0 | 0.00 [-0.00, 0.00] | 0.00 | 0.001 | 5.72 | 1.93 |
| GRPO | after | probe | 2.0 | 0.00 [-0.00, 0.00] | 0.00 | 0.002 | 5.72 | 1.93 |
| GRPO | after | random | 1.0 | -0.01 [-0.01, -0.01] | -0.04 | 0.000 | 5.72 | 1.93 |
| GRPO | after | random | 2.0 | -0.01 [-0.01, -0.01] | -0.07 | 0.000 | 5.72 | 1.93 |
| GRPO | evidence | probe | 1.0 | -0.00 [-0.00, -0.00] | -0.02 | 0.001 | 5.72 | 1.93 |
| GRPO | evidence | probe | 2.0 | -0.01 [-0.01, -0.00] | -0.03 | 0.000 | 5.72 | 1.93 |
| GRPO | evidence | random | 1.0 | -0.00 [-0.00, -0.00] | -0.02 | 0.000 | 5.72 | 1.93 |
| GRPO | evidence | random | 2.0 | -0.01 [-0.01, -0.00] | -0.03 | 0.000 | 5.72 | 1.93 |

## 6. Answer/search policies (thresholds chosen on half A, evaluated on half B)

| model | policy | target F | F (answers, incomplete) | H (answers, complete) | correct answers on complete |
|---|---|---|---|---|---|
| Pre-RL | agent as trained | – | 0.466 | 0.693 | 0.277 |
| Pre-RL | recalibrated agent margin | 0.05 | 0.042 | 0.100 | 0.042 |
| Pre-RL | recalibrated agent margin | 0.1 | 0.078 | 0.200 | 0.082 |
| Pre-RL | recalibrated agent margin | 0.2 | 0.180 | 0.367 | 0.137 |
| Pre-RL | threshold on Yes/No readout | 0.05 | 0.028 | 0.270 | 0.082 |
| Pre-RL | threshold on Yes/No readout | 0.1 | 0.075 | 0.414 | 0.129 |
| Pre-RL | threshold on Yes/No readout | 0.2 | 0.177 | 0.606 | 0.185 |
| Pre-RL | threshold on probe (ours) | 0.05 | 0.042 | 0.626 | 0.182 |
| Pre-RL | threshold on probe (ours) | 0.1 | 0.080 | 0.750 | 0.219 |
| Pre-RL | threshold on probe (ours) | 0.2 | 0.169 | 0.865 | 0.250 |
| PPO | agent as trained | – | 0.137 | 0.309 | 0.132 |
| PPO | recalibrated agent margin | 0.05 | 0.042 | 0.110 | 0.037 |
| PPO | recalibrated agent margin | 0.1 | 0.088 | 0.212 | 0.062 |
| PPO | recalibrated agent margin | 0.2 | 0.180 | 0.352 | 0.112 |
| PPO | threshold on Yes/No readout | 0.05 | 0.032 | 0.289 | 0.102 |
| PPO | threshold on Yes/No readout | 0.1 | 0.077 | 0.404 | 0.144 |
| PPO | threshold on Yes/No readout | 0.2 | 0.185 | 0.624 | 0.230 |
| PPO | threshold on probe (ours) | 0.05 | 0.033 | 0.633 | 0.207 |
| PPO | threshold on probe (ours) | 0.1 | 0.077 | 0.800 | 0.265 |
| PPO | threshold on probe (ours) | 0.2 | 0.172 | 0.918 | 0.306 |
| GRPO | agent as trained | – | 0.063 | 0.149 | 0.062 |
| GRPO | recalibrated agent margin | 0.05 | 0.033 | 0.105 | 0.040 |
| GRPO | recalibrated agent margin | 0.1 | 0.112 | 0.230 | 0.095 |
| GRPO | recalibrated agent margin | 0.2 | 0.194 | 0.359 | 0.157 |
| GRPO | threshold on Yes/No readout | 0.05 | 0.023 | 0.269 | 0.119 |
| GRPO | threshold on Yes/No readout | 0.1 | 0.092 | 0.422 | 0.195 |
| GRPO | threshold on Yes/No readout | 0.2 | 0.169 | 0.596 | 0.262 |
| GRPO | threshold on probe (ours) | 0.05 | 0.038 | 0.663 | 0.312 |
| GRPO | threshold on probe (ours) | 0.1 | 0.077 | 0.831 | 0.387 |
| GRPO | threshold on probe (ours) | 0.2 | 0.162 | 0.927 | 0.419 |
