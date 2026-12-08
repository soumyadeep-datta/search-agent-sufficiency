# Live search loop v2 (probe trained on live half-A states): hp_ppo
- Model `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2`, layer 25, half-A live states 1508 (445 with both gold paragraphs), OOF AUROC on half A 0.940, AUROC on half-B states 0.926
- t_stop -0.130 (F=0.1), t_veto -1.995 (V=0.1); half-B N=661

| Policy | EM | EM change vs agent [95% CI] | wins / losses vs agent | McNemar p | Mean searches | Both gold retrieved | Over-search |
|---|---|---|---|---|---|---|---|
| agent | 0.286 | – | – | – | 2.57 | 0.563 | 0.148 |
| probe_live | 0.278 | -0.008 [-0.024, +0.009] | 15 / 20 | 0.5 | 2.77 | 0.595 | 0.109 |
| assist | 0.277 | -0.009 [-0.027, +0.009] | 16 / 22 | 0.418 | 2.61 | 0.573 | 0.070 |
