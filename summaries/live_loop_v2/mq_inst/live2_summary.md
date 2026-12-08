# Live search loop v2 (probe trained on live half-A states): mq_inst
- Model `Qwen/Qwen2.5-3B-Instruct`, layer 25, half-A live states 632 (82 with both gold paragraphs), OOF AUROC on half A 0.815, AUROC on half-B states 0.762
- t_stop -0.420 (F=0.1), t_veto -4.662 (V=0.1); half-B N=622

| Policy | EM | EM change vs agent [95% CI] | wins / losses vs agent | McNemar p | Mean searches | Both gold retrieved | Over-search |
|---|---|---|---|---|---|---|---|
| agent | 0.084 | – | – | – | 1.07 | 0.151 | 0.010 |
| probe_live | 0.111 | +0.027 [+0.010, +0.045] | 25 / 8 | 0.00455 | 2.49 | 0.260 | 0.092 |
| assist | 0.092 | +0.008 [-0.002, +0.019] | 8 / 3 | 0.227 | 1.63 | 0.204 | 0.026 |
