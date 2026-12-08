# Live search loop v2 (probe trained on live half-A states): hp_inst
- Model `Qwen/Qwen2.5-3B-Instruct`, layer 25, half-A live states 726 (111 with both gold paragraphs), OOF AUROC on half A 0.945, AUROC on half-B states 0.889
- t_stop -1.055 (F=0.1), t_veto -2.403 (V=0.1); half-B N=661

| Policy | EM | EM change vs agent [95% CI] | wins / losses vs agent | McNemar p | Mean searches | Both gold retrieved | Over-search |
|---|---|---|---|---|---|---|---|
| agent | 0.116 | – | – | – | 1.09 | 0.144 | 0.006 |
| probe_live | 0.160 | +0.044 [+0.026, +0.064] | 36 / 7 | 8.96e-06 | 2.54 | 0.340 | 0.071 |
| assist | 0.159 | +0.042 [+0.024, +0.061] | 34 / 6 | 8.36e-06 | 2.33 | 0.319 | 0.036 |
