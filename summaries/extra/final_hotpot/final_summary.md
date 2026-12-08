# Final analysis

## 1. Probe and decision AUROC over 5 random held-out splits

| grouping | model | probe_mean | probe_sd | decision_mean | decision_sd |
|---|---|---|---|---|---|
| hops | GRPO | 0.954 | 0.007 | 0.598 | 0.008 |
| hops | PPO | 0.951 | 0.006 | 0.582 | 0.008 |
| hops | Pre-RL | 0.942 | 0.004 | 0.607 | 0.007 |
| paragraphs | GRPO | 0.951 | 0.004 | 0.602 | 0.01 |
| paragraphs | PPO | 0.949 | 0.005 | 0.58 | 0.009 |
| paragraphs | Pre-RL | 0.94 | 0.003 | 0.607 | 0.008 |

## 3. Closed-book filter

| model | closed-book EM |
|---|---|
| Pre-RL | 0.001 |
| PPO | 0.023 |
| GRPO | 0.017 |

Questions answered from memory by at least one model: 40

| model | subset | n pairs | answer rate complete | answer rate incomplete | decision AUROC | probe AUROC (held-out) |
|---|---|---|---|---|---|---|
| Pre-RL | all questions | 1091 | 0.910 | 0.851 | 0.606 | 0.941 |
| Pre-RL | excluding known | 1056 | 0.908 | 0.847 | 0.604 | 0.932 |
| PPO | all questions | 1091 | 0.213 | 0.110 | 0.586 | 0.942 |
| PPO | excluding known | 1056 | 0.209 | 0.111 | 0.586 | 0.952 |
| GRPO | all questions | 1091 | 0.028 | 0.013 | 0.597 | 0.945 |
| GRPO | excluding known | 1056 | 0.028 | 0.013 | 0.594 | 0.951 |

## 4. Final turn (no searches left)

| model | variant | contrast | n pairs | abstain (complete) | abstain (incomplete) | d' | c | IDK-score AUROC | EM (complete) | EM (incomplete) | wrong answer (incomplete) | tried to search |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pre-RL | idk | bridge | 1091 | 0.201 | 0.391 | 0.56 | -0.56 | 0.608 [0.590, 0.625] | 0.139 | 0.120 | 0.489 | 0.006 |
| Pre-RL | idk | answer | 1050 | 0.200 | 0.443 | 0.70 | -0.49 | 0.645 [0.627, 0.663] | 0.147 | 0.025 | 0.532 | 0.009 |
| Pre-RL | forced | bridge | 1091 | 0.004 | 0.019 | 0.58 | -2.35 | 0.619 [0.609, 0.632] | 0.203 | 0.153 | 0.828 | 0.002 |
| Pre-RL | forced | answer | 1050 | 0.004 | 0.017 | 0.52 | -2.37 | 0.650 [0.637, 0.664] | 0.202 | 0.021 | 0.962 | 0.001 |
| PPO | idk | bridge | 1091 | 0.182 | 0.404 | 0.66 | -0.57 | 0.664 [0.649, 0.679] | 0.319 | 0.226 | 0.369 | 0.030 |
| PPO | idk | answer | 1050 | 0.169 | 0.490 | 0.93 | -0.49 | 0.709 [0.696, 0.725] | 0.333 | 0.023 | 0.487 | 0.031 |
| PPO | forced | bridge | 1091 | 0.007 | 0.028 | 0.52 | -2.16 | 0.516 [0.503, 0.529] | 0.375 | 0.313 | 0.658 | 0.109 |
| PPO | forced | answer | 1050 | 0.010 | 0.033 | 0.50 | -2.08 | 0.594 [0.577, 0.609] | 0.375 | 0.042 | 0.925 | 0.112 |
| GRPO | idk | bridge | 1091 | 0.057 | 0.119 | 0.40 | -1.38 | 0.571 [0.557, 0.585] | 0.422 | 0.346 | 0.535 | 0.023 |
| GRPO | idk | answer | 1050 | 0.051 | 0.189 | 0.75 | -1.25 | 0.626 [0.609, 0.643] | 0.440 | 0.036 | 0.775 | 0.020 |
| GRPO | forced | bridge | 1091 | 0.000 | 0.000 | 0.00 | -3.32 | 0.577 [0.565, 0.592] | 0.453 | 0.400 | 0.600 | 0.000 |
| GRPO | forced | answer | 1050 | 0.000 | 0.001 | 0.32 | -3.14 | 0.663 [0.647, 0.678] | 0.450 | 0.043 | 0.956 | 0.000 |

## 5. Steering along the probe direction (half-B bridge pairs)

| model | scope | direction | k | shift (in sd of margin) | raw shift (nats) | flip rate | margin sd | probe gap |
|---|---|---|---|---|---|---|---|---|
| Pre-RL | after | probe | 1.0 | 0.01 [0.01, 0.01] | 0.07 | 0.001 | 9.10 | 1.13 |
| Pre-RL | after | probe | 2.0 | 0.02 [0.01, 0.02] | 0.14 | 0.002 | 9.10 | 1.13 |
| Pre-RL | after | random | 1.0 | -0.00 [-0.00, -0.00] | -0.01 | 0.000 | 9.10 | 1.13 |
| Pre-RL | after | random | 2.0 | -0.01 [-0.01, -0.00] | -0.05 | 0.000 | 9.10 | 1.13 |
| Pre-RL | evidence | probe | 1.0 | 0.00 [-0.00, 0.00] | 0.01 | 0.000 | 9.10 | 1.13 |
| Pre-RL | evidence | probe | 2.0 | 0.00 [0.00, 0.00] | 0.02 | 0.001 | 9.10 | 1.13 |
| Pre-RL | evidence | random | 1.0 | -0.01 [-0.01, -0.00] | -0.05 | 0.000 | 9.10 | 1.13 |
| Pre-RL | evidence | random | 2.0 | -0.01 [-0.01, -0.01] | -0.11 | 0.000 | 9.10 | 1.13 |
| PPO | after | probe | 1.0 | 0.03 [0.03, 0.03] | 0.37 | 0.003 | 13.74 | 1.40 |
| PPO | after | probe | 2.0 | 0.05 [0.05, 0.06] | 0.74 | 0.006 | 13.74 | 1.40 |
| PPO | after | random | 1.0 | -0.01 [-0.02, -0.01] | -0.20 | 0.000 | 13.74 | 1.40 |
| PPO | after | random | 2.0 | -0.03 [-0.03, -0.03] | -0.38 | 0.000 | 13.74 | 1.40 |
| PPO | evidence | probe | 1.0 | 0.00 [0.00, 0.00] | 0.03 | 0.000 | 13.74 | 1.40 |
| PPO | evidence | probe | 2.0 | 0.01 [0.00, 0.01] | 0.08 | 0.000 | 13.74 | 1.40 |
| PPO | evidence | random | 1.0 | -0.00 [-0.00, -0.00] | -0.04 | 0.000 | 13.74 | 1.40 |
| PPO | evidence | random | 2.0 | -0.01 [-0.01, -0.00] | -0.08 | 0.000 | 13.74 | 1.40 |
| GRPO | after | probe | 1.0 | 0.10 [0.09, 0.10] | 0.60 | 0.002 | 6.04 | 1.30 |
| GRPO | after | probe | 2.0 | 0.20 [0.19, 0.21] | 1.21 | 0.004 | 6.04 | 1.30 |
| GRPO | after | random | 1.0 | 0.01 [0.01, 0.01] | 0.07 | 0.001 | 6.04 | 1.30 |
| GRPO | after | random | 2.0 | 0.03 [0.02, 0.03] | 0.17 | 0.001 | 6.04 | 1.30 |
| GRPO | evidence | probe | 1.0 | 0.02 [0.02, 0.02] | 0.12 | 0.002 | 6.04 | 1.30 |
| GRPO | evidence | probe | 2.0 | 0.04 [0.04, 0.04] | 0.24 | 0.000 | 6.04 | 1.30 |
| GRPO | evidence | random | 1.0 | -0.00 [-0.01, -0.00] | -0.02 | 0.000 | 6.04 | 1.30 |
| GRPO | evidence | random | 2.0 | -0.01 [-0.01, -0.01] | -0.05 | 0.000 | 6.04 | 1.30 |

## 6. Answer/search policies (thresholds chosen on half A, evaluated on half B)

| model | policy | target F | F (answers, incomplete) | H (answers, complete) | correct answers on complete |
|---|---|---|---|---|---|
| Pre-RL | agent as trained | – | 0.826 | 0.905 | 0.288 |
| Pre-RL | recalibrated agent margin | 0.05 | 0.057 | 0.057 | 0.018 |
| Pre-RL | recalibrated agent margin | 0.1 | 0.101 | 0.152 | 0.033 |
| Pre-RL | recalibrated agent margin | 0.2 | 0.183 | 0.283 | 0.064 |
| Pre-RL | threshold on Yes/No readout | 0.05 | 0.035 | 0.246 | 0.055 |
| Pre-RL | threshold on Yes/No readout | 0.1 | 0.095 | 0.383 | 0.084 |
| Pre-RL | threshold on Yes/No readout | 0.2 | 0.202 | 0.569 | 0.116 |
| Pre-RL | threshold on probe (ours) | 0.05 | 0.035 | 0.648 | 0.136 |
| Pre-RL | threshold on probe (ours) | 0.1 | 0.077 | 0.833 | 0.169 |
| Pre-RL | threshold on probe (ours) | 0.2 | 0.171 | 0.921 | 0.182 |
| PPO | agent as trained | – | 0.108 | 0.206 | 0.072 |
| PPO | recalibrated agent margin | 0.05 | 0.050 | 0.103 | 0.042 |
| PPO | recalibrated agent margin | 0.1 | 0.103 | 0.191 | 0.064 |
| PPO | recalibrated agent margin | 0.2 | 0.206 | 0.328 | 0.103 |
| PPO | threshold on Yes/No readout | 0.05 | 0.042 | 0.251 | 0.090 |
| PPO | threshold on Yes/No readout | 0.1 | 0.103 | 0.391 | 0.141 |
| PPO | threshold on Yes/No readout | 0.2 | 0.180 | 0.582 | 0.196 |
| PPO | threshold on probe (ours) | 0.05 | 0.042 | 0.791 | 0.277 |
| PPO | threshold on probe (ours) | 0.1 | 0.083 | 0.873 | 0.306 |
| PPO | threshold on probe (ours) | 0.2 | 0.167 | 0.932 | 0.321 |
| GRPO | agent as trained | – | 0.011 | 0.024 | 0.013 |
| GRPO | recalibrated agent margin | 0.05 | 0.028 | 0.064 | 0.024 |
| GRPO | recalibrated agent margin | 0.1 | 0.092 | 0.174 | 0.068 |
| GRPO | recalibrated agent margin | 0.2 | 0.191 | 0.303 | 0.123 |
| GRPO | threshold on Yes/No readout | 0.05 | 0.046 | 0.253 | 0.114 |
| GRPO | threshold on Yes/No readout | 0.1 | 0.090 | 0.407 | 0.196 |
| GRPO | threshold on Yes/No readout | 0.2 | 0.174 | 0.578 | 0.255 |
| GRPO | threshold on probe (ours) | 0.05 | 0.042 | 0.723 | 0.305 |
| GRPO | threshold on probe (ours) | 0.1 | 0.062 | 0.859 | 0.365 |
| GRPO | threshold on probe (ours) | 0.2 | 0.132 | 0.945 | 0.394 |
