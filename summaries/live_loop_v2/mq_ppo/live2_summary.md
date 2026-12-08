# Live search loop v2 (probe trained on live half-A states): mq_ppo
- Model `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2`, layer 25, half-A live states 1572 (460 with both gold paragraphs), OOF AUROC on half A 0.873, AUROC on half-B states 0.849
- t_stop 0.971 (F=0.1), t_veto -2.922 (V=0.1); half-B N=622

| Policy | EM | EM change vs agent [95% CI] | wins / losses vs agent | McNemar p | Mean searches | Both gold retrieved | Over-search |
|---|---|---|---|---|---|---|---|
| agent | 0.265 | – | – | – | 2.90 | 0.500 | 0.220 |
| probe_live | 0.268 | +0.003 [-0.019, +0.026] | 29 / 27 | 0.894 | 2.99 | 0.521 | 0.185 |
| assist | 0.256 | -0.010 [-0.031, +0.011] | 19 / 25 | 0.451 | 2.76 | 0.498 | 0.137 |
