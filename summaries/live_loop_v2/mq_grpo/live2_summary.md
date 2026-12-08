# Live search loop v2 (probe trained on live half-A states): mq_grpo
- Model `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2`, layer 25, half-A live states 1511 (477 with both gold paragraphs), OOF AUROC on half A 0.879, AUROC on half-B states 0.860
- t_stop 0.554 (F=0.1), t_veto -2.398 (V=0.1); half-B N=622

| Policy | EM | EM change vs agent [95% CI] | wins / losses vs agent | McNemar p | Mean searches | Both gold retrieved | Over-search |
|---|---|---|---|---|---|---|---|
| agent | 0.310 | – | – | – | 2.56 | 0.514 | 0.212 |
| probe_live | 0.302 | -0.008 [-0.029, +0.013] | 19 / 24 | 0.542 | 2.71 | 0.529 | 0.138 |
| assist | 0.293 | -0.018 [-0.037, +0.002] | 12 / 23 | 0.0895 | 2.46 | 0.510 | 0.100 |
