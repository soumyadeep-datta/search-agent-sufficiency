# Final analysis

## 1. Probe and decision AUROC over 5 random held-out splits

| grouping | model | probe_mean | probe_sd | decision_mean | decision_sd |
|---|---|---|---|---|---|
| hops | GRPO | 0.929 | 0.006 | 0.573 | 0.01 |
| hops | PPO | 0.917 | 0.006 | 0.616 | 0.01 |

## 2. Filler-swap control (held-out half)

| model | P(complete) sufficient | P(complete) filler swapped | P(complete) bridge swapped | AUROC sufficient vs filler-swap | AUROC filler-swap vs bridge-swap | AUROC sufficient vs bridge-swap |
|---|---|---|---|---|---|---|
| PPO | 0.835 | 0.831 | 0.195 | 0.502 | 0.918 | 0.922 |
| GRPO | 0.846 | 0.844 | 0.177 | 0.500 | 0.933 | 0.934 |

## 5. Steering along the probe direction (half-B bridge pairs)

| model | scope | direction | k | shift (in sd of margin) | raw shift (nats) | flip rate | margin sd | probe gap |
|---|---|---|---|---|---|---|---|---|
| PPO | after | probe | 4.0 | 0.01 [0.00, 0.01] | 0.07 | 0.000 | 9.36 | 0.99 |
| PPO | after | probe | 8.0 | 0.02 [0.01, 0.02] | 0.15 | 0.000 | 9.36 | 0.99 |
| PPO | after | probe | 16.0 | 0.02 [-0.00, 0.03] | 0.16 | 0.000 | 9.36 | 0.99 |
| PPO | after | random | 4.0 | -0.03 [-0.04, -0.03] | -0.31 | 0.000 | 9.36 | 0.99 |
| PPO | after | random | 8.0 | -0.06 [-0.07, -0.05] | -0.60 | 0.001 | 9.36 | 0.99 |
| PPO | after | random | 16.0 | -0.12 [-0.14, -0.10] | -1.12 | 0.001 | 9.36 | 0.99 |
| PPO | evidence | probe | 4.0 | -0.00 [-0.00, 0.00] | -0.00 | 0.001 | 9.36 | 0.99 |
| PPO | evidence | probe | 8.0 | -0.00 [-0.00, 0.00] | -0.00 | 0.000 | 9.36 | 0.99 |
| PPO | evidence | probe | 16.0 | -0.00 [-0.00, 0.00] | -0.01 | 0.001 | 9.36 | 0.99 |
| PPO | evidence | random | 4.0 | -0.01 [-0.01, -0.01] | -0.10 | 0.000 | 9.36 | 0.99 |
| PPO | evidence | random | 8.0 | -0.02 [-0.02, -0.02] | -0.19 | 0.000 | 9.36 | 0.99 |
| PPO | evidence | random | 16.0 | -0.04 [-0.04, -0.04] | -0.37 | 0.000 | 9.36 | 0.99 |
| GRPO | after | probe | 4.0 | -0.00 [-0.01, 0.01] | -0.00 | 0.002 | 6.14 | 0.97 |
| GRPO | after | probe | 8.0 | 0.01 [-0.01, 0.02] | 0.04 | 0.002 | 6.14 | 0.97 |
| GRPO | after | probe | 16.0 | 0.03 [0.00, 0.06] | 0.19 | 0.003 | 6.14 | 0.97 |
| GRPO | after | random | 4.0 | 0.02 [0.01, 0.03] | 0.14 | 0.001 | 6.14 | 0.97 |
| GRPO | after | random | 8.0 | 0.05 [0.03, 0.06] | 0.28 | 0.002 | 6.14 | 0.97 |
| GRPO | after | random | 16.0 | 0.10 [0.07, 0.13] | 0.62 | 0.004 | 6.14 | 0.97 |
| GRPO | evidence | probe | 4.0 | 0.01 [0.00, 0.01] | 0.03 | 0.000 | 6.14 | 0.97 |
| GRPO | evidence | probe | 8.0 | 0.01 [0.01, 0.02] | 0.07 | 0.001 | 6.14 | 0.97 |
| GRPO | evidence | probe | 16.0 | 0.02 [0.01, 0.03] | 0.11 | 0.000 | 6.14 | 0.97 |
| GRPO | evidence | random | 4.0 | -0.01 [-0.01, -0.00] | -0.04 | 0.001 | 6.14 | 0.97 |
| GRPO | evidence | random | 8.0 | -0.01 [-0.02, -0.01] | -0.08 | 0.000 | 6.14 | 0.97 |
| GRPO | evidence | random | 16.0 | -0.02 [-0.03, -0.02] | -0.14 | 0.000 | 6.14 | 0.97 |

## 6. Answer/search policies (thresholds chosen on half A, evaluated on half B)

| model | policy | target F | F (answers, incomplete) | H (answers, complete) | correct answers on complete |
|---|---|---|---|---|---|
| PPO | agent as trained | – | 0.037 | 0.083 | 0.030 |
| PPO | recalibrated agent margin | 0.05 | 0.030 | 0.083 | – |
| PPO | recalibrated agent margin | 0.1 | 0.090 | 0.154 | – |
| PPO | recalibrated agent margin | 0.2 | 0.189 | 0.312 | – |
| PPO | threshold on Yes/No readout | 0.05 | 0.037 | 0.145 | – |
| PPO | threshold on Yes/No readout | 0.1 | 0.080 | 0.272 | – |
| PPO | threshold on Yes/No readout | 0.2 | 0.224 | 0.534 | – |
| PPO | threshold on probe (ours) | 0.05 | 0.058 | 0.653 | – |
| PPO | threshold on probe (ours) | 0.1 | 0.097 | 0.755 | – |
| PPO | threshold on probe (ours) | 0.2 | 0.199 | 0.895 | – |
| GRPO | agent as trained | – | 0.003 | 0.017 | 0.008 |
| GRPO | recalibrated agent margin | 0.05 | 0.037 | 0.067 | – |
| GRPO | recalibrated agent margin | 0.1 | 0.095 | 0.190 | – |
| GRPO | recalibrated agent margin | 0.2 | 0.215 | 0.337 | – |
| GRPO | threshold on Yes/No readout | 0.05 | 0.030 | 0.132 | – |
| GRPO | threshold on Yes/No readout | 0.1 | 0.090 | 0.307 | – |
| GRPO | threshold on Yes/No readout | 0.2 | 0.199 | 0.529 | – |
| GRPO | threshold on probe (ours) | 0.05 | 0.058 | 0.716 | – |
| GRPO | threshold on probe (ours) | 0.1 | 0.085 | 0.801 | – |
| GRPO | threshold on probe (ours) | 0.2 | 0.180 | 0.910 | – |
