# Live search loop v2 (probe trained on live half-A states): hp_grpo
- Model `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2`, layer 25, half-A live states 1545 (515 with both gold paragraphs), OOF AUROC on half A 0.943, AUROC on half-B states 0.929
- t_stop -0.108 (F=0.1), t_veto -1.287 (V=0.1); half-B N=661

| Policy | EM | EM change vs agent [95% CI] | wins / losses vs agent | McNemar p | Mean searches | Both gold retrieved | Over-search |
|---|---|---|---|---|---|---|---|
| agent | 0.301 | – | – | – | 2.34 | 0.564 | 0.180 |
| probe_live | 0.300 | -0.002 [-0.021, +0.017] | 19 / 20 | 1 | 2.60 | 0.575 | 0.086 |
| assist | 0.297 | -0.005 [-0.023, +0.012] | 16 / 19 | 0.736 | 2.52 | 0.572 | 0.071 |
