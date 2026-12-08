# Final analysis

## 1. Probe and decision AUROC over 5 random held-out splits

| grouping | model | probe_mean | probe_sd | decision_mean | decision_sd |
|---|---|---|---|---|---|
| hops | GRPO | 0.929 | 0.006 | 0.573 | 0.01 |
| hops | PPO | 0.917 | 0.006 | 0.616 | 0.01 |
| hops | Pre-RL | 0.905 | 0.011 | 0.626 | 0.011 |

## 2. Filler-swap control (held-out half)

| model | P(complete) sufficient | P(complete) filler swapped | P(complete) bridge swapped | AUROC sufficient vs filler-swap | AUROC filler-swap vs bridge-swap | AUROC sufficient vs bridge-swap |
|---|---|---|---|---|---|---|
| Pre-RL | 0.825 | 0.831 | 0.211 | 0.498 | 0.911 | 0.907 |
| PPO | 0.835 | 0.831 | 0.195 | 0.502 | 0.918 | 0.922 |
| GRPO | 0.846 | 0.844 | 0.177 | 0.500 | 0.933 | 0.934 |

## 3. Closed-book filter

| model | closed-book EM |
|---|---|
| Pre-RL | 0.001 |
| PPO | 0.014 |
| GRPO | 0.009 |

Questions answered from memory by at least one model: 20

| model | subset | n pairs | answer rate complete | answer rate incomplete | decision AUROC | probe AUROC (held-out) |
|---|---|---|---|---|---|---|
| Pre-RL | all questions | 1199 | 0.889 | 0.828 | 0.624 | 0.907 |
| Pre-RL | excluding known | 1180 | 0.889 | 0.829 | 0.625 | 0.906 |
| PPO | all questions | 1199 | 0.078 | 0.043 | 0.610 | 0.922 |
| PPO | excluding known | 1180 | 0.076 | 0.044 | 0.612 | 0.919 |
| GRPO | all questions | 1199 | 0.013 | 0.006 | 0.571 | 0.934 |
| GRPO | excluding known | 1180 | 0.014 | 0.006 | 0.572 | 0.935 |

## 4. Final turn (no searches left)

| model | variant | contrast | n pairs | abstain (complete) | abstain (incomplete) | d' | c | IDK-score AUROC | EM (complete) | EM (incomplete) | wrong answer (incomplete) | tried to search |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pre-RL | idk | bridge | 1199 | 0.406 | 0.577 | 0.43 | -0.02 | 0.609 [0.591, 0.627] | 0.148 | 0.106 | 0.317 | 0.025 |
| Pre-RL | idk | answer | 1182 | 0.397 | 0.636 | 0.61 | 0.04 | 0.626 [0.608, 0.643] | 0.150 | 0.021 | 0.343 | 0.025 |
| Pre-RL | forced | bridge | 1199 | 0.023 | 0.069 | 0.52 | -1.74 | 0.618 [0.605, 0.631] | 0.152 | 0.118 | 0.812 | 0.013 |
| Pre-RL | forced | answer | 1182 | 0.021 | 0.062 | 0.49 | -1.78 | 0.633 [0.618, 0.647] | 0.153 | 0.019 | 0.919 | 0.006 |
| PPO | idk | bridge | 1199 | 0.433 | 0.696 | 0.68 | 0.17 | 0.624 [0.607, 0.642] | 0.209 | 0.123 | 0.182 | 0.043 |
| PPO | idk | answer | 1182 | 0.426 | 0.690 | 0.68 | 0.15 | 0.627 [0.610, 0.647] | 0.210 | 0.019 | 0.291 | 0.041 |
| PPO | forced | bridge | 1199 | 0.050 | 0.173 | 0.70 | -1.29 | 0.542 [0.527, 0.557] | 0.289 | 0.218 | 0.610 | 0.244 |
| PPO | forced | answer | 1182 | 0.050 | 0.146 | 0.59 | -1.35 | 0.569 [0.551, 0.589] | 0.293 | 0.037 | 0.816 | 0.209 |
| GRPO | idk | bridge | 1199 | 0.146 | 0.295 | 0.52 | -0.80 | 0.614 [0.596, 0.632] | 0.313 | 0.246 | 0.459 | 0.022 |
| GRPO | idk | answer | 1182 | 0.143 | 0.309 | 0.57 | -0.78 | 0.636 [0.616, 0.655] | 0.315 | 0.030 | 0.662 | 0.020 |
| GRPO | forced | bridge | 1199 | 0.000 | 0.003 | 0.58 | -3.05 | 0.610 [0.594, 0.628] | 0.364 | 0.310 | 0.687 | 0.000 |
| GRPO | forced | answer | 1182 | 0.000 | 0.001 | 0.32 | -3.18 | 0.620 [0.602, 0.639] | 0.364 | 0.036 | 0.963 | 0.000 |

## 5. Steering along the probe direction (half-B bridge pairs)

| model | scope | direction | k | shift (in sd of margin) | raw shift (nats) | flip rate | margin sd | probe gap |
|---|---|---|---|---|---|---|---|---|
| Pre-RL | after | probe | 1.0 | 0.00 [0.00, 0.01] | 0.03 | 0.001 | 8.71 | 0.88 |
| Pre-RL | after | probe | 2.0 | 0.01 [0.01, 0.01] | 0.07 | 0.001 | 8.71 | 0.88 |
| Pre-RL | after | random | 1.0 | -0.00 [-0.01, -0.00] | -0.04 | 0.001 | 8.71 | 0.88 |
| Pre-RL | after | random | 2.0 | -0.01 [-0.01, -0.01] | -0.08 | 0.001 | 8.71 | 0.88 |
| Pre-RL | evidence | probe | 1.0 | -0.00 [-0.00, -0.00] | -0.02 | 0.003 | 8.71 | 0.88 |
| Pre-RL | evidence | probe | 2.0 | -0.00 [-0.00, -0.00] | -0.03 | 0.001 | 8.71 | 0.88 |
| Pre-RL | evidence | random | 1.0 | -0.01 [-0.01, -0.00] | -0.05 | 0.002 | 8.71 | 0.88 |
| Pre-RL | evidence | random | 2.0 | -0.01 [-0.01, -0.01] | -0.10 | 0.002 | 8.71 | 0.88 |
| PPO | after | probe | 1.0 | 0.00 [0.00, 0.00] | 0.02 | 0.000 | 9.36 | 0.99 |
| PPO | after | probe | 2.0 | 0.00 [0.00, 0.01] | 0.05 | 0.000 | 9.36 | 0.99 |
| PPO | after | random | 1.0 | -0.01 [-0.01, -0.01] | -0.06 | 0.000 | 9.36 | 0.99 |
| PPO | after | random | 2.0 | -0.02 [-0.02, -0.01] | -0.16 | 0.000 | 9.36 | 0.99 |
| PPO | evidence | probe | 1.0 | -0.00 [-0.00, 0.00] | -0.00 | 0.001 | 9.36 | 0.99 |
| PPO | evidence | probe | 2.0 | 0.00 [-0.00, 0.00] | 0.00 | 0.000 | 9.36 | 0.99 |
| PPO | evidence | random | 1.0 | -0.00 [-0.00, -0.00] | -0.02 | 0.000 | 9.36 | 0.99 |
| PPO | evidence | random | 2.0 | -0.01 [-0.01, -0.00] | -0.05 | 0.000 | 9.36 | 0.99 |
| GRPO | after | probe | 1.0 | -0.00 [-0.00, 0.00] | -0.01 | 0.002 | 6.14 | 0.97 |
| GRPO | after | probe | 2.0 | 0.00 [-0.00, 0.00] | 0.00 | 0.003 | 6.14 | 0.97 |
| GRPO | after | random | 1.0 | 0.00 [0.00, 0.01] | 0.02 | 0.002 | 6.14 | 0.97 |
| GRPO | after | random | 2.0 | 0.01 [0.01, 0.01] | 0.07 | 0.002 | 6.14 | 0.97 |
| GRPO | evidence | probe | 1.0 | 0.00 [0.00, 0.00] | 0.01 | 0.002 | 6.14 | 0.97 |
| GRPO | evidence | probe | 2.0 | 0.00 [0.00, 0.01] | 0.02 | 0.001 | 6.14 | 0.97 |
| GRPO | evidence | random | 1.0 | -0.00 [-0.00, 0.00] | -0.01 | 0.001 | 6.14 | 0.97 |
| GRPO | evidence | random | 2.0 | -0.00 [-0.01, -0.00] | -0.02 | 0.001 | 6.14 | 0.97 |

## 6. Answer/search policies (thresholds chosen on half A, evaluated on half B)

| model | policy | target F | F (answers, incomplete) | H (answers, complete) | correct answers on complete |
|---|---|---|---|---|---|
| Pre-RL | agent as trained | – | 0.845 | 0.890 | 0.244 |
| Pre-RL | recalibrated agent margin | 0.05 | 0.067 | 0.134 | 0.037 |
| Pre-RL | recalibrated agent margin | 0.1 | 0.112 | 0.215 | 0.057 |
| Pre-RL | recalibrated agent margin | 0.2 | 0.212 | 0.359 | 0.082 |
| Pre-RL | threshold on Yes/No readout | 0.05 | 0.040 | 0.144 | 0.032 |
| Pre-RL | threshold on Yes/No readout | 0.1 | 0.078 | 0.264 | 0.070 |
| Pre-RL | threshold on Yes/No readout | 0.2 | 0.220 | 0.518 | 0.110 |
| Pre-RL | threshold on probe (ours) | 0.05 | 0.068 | 0.613 | 0.117 |
| Pre-RL | threshold on probe (ours) | 0.1 | 0.114 | 0.736 | 0.135 |
| Pre-RL | threshold on probe (ours) | 0.2 | 0.189 | 0.845 | 0.145 |
| PPO | agent as trained | – | 0.037 | 0.083 | 0.030 |
| PPO | recalibrated agent margin | 0.05 | 0.030 | 0.083 | 0.030 |
| PPO | recalibrated agent margin | 0.1 | 0.090 | 0.154 | 0.052 |
| PPO | recalibrated agent margin | 0.2 | 0.189 | 0.312 | 0.104 |
| PPO | threshold on Yes/No readout | 0.05 | 0.037 | 0.145 | 0.052 |
| PPO | threshold on Yes/No readout | 0.1 | 0.080 | 0.272 | 0.105 |
| PPO | threshold on Yes/No readout | 0.2 | 0.224 | 0.534 | 0.195 |
| PPO | threshold on probe (ours) | 0.05 | 0.062 | 0.659 | 0.222 |
| PPO | threshold on probe (ours) | 0.1 | 0.102 | 0.761 | 0.240 |
| PPO | threshold on probe (ours) | 0.2 | 0.192 | 0.885 | 0.280 |
| GRPO | agent as trained | – | 0.003 | 0.017 | 0.008 |
| GRPO | recalibrated agent margin | 0.05 | 0.037 | 0.067 | 0.023 |
| GRPO | recalibrated agent margin | 0.1 | 0.095 | 0.190 | 0.075 |
| GRPO | recalibrated agent margin | 0.2 | 0.215 | 0.337 | 0.134 |
| GRPO | threshold on Yes/No readout | 0.05 | 0.030 | 0.132 | 0.058 |
| GRPO | threshold on Yes/No readout | 0.1 | 0.090 | 0.307 | 0.137 |
| GRPO | threshold on Yes/No readout | 0.2 | 0.199 | 0.529 | 0.215 |
| GRPO | threshold on probe (ours) | 0.05 | 0.035 | 0.629 | 0.254 |
| GRPO | threshold on probe (ours) | 0.1 | 0.078 | 0.796 | 0.321 |
| GRPO | threshold on probe (ours) | 0.2 | 0.204 | 0.922 | 0.372 |
