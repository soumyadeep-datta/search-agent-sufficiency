# search-agent-sufficiency: does RL teach search agents to ignore what they know?

Code for the CS 769 (Advanced NLP, UW–Madison, Fall 2026) final project by Soumyadeep Datta.

**Question.** RL-trained search agents (Search-R1) decide after every retrieval whether to answer or search again.
We test whether the agent's hidden state still tells complete evidence from incomplete evidence, and whether the
answer-or-search decision uses that information. Three possible effects of RL are distinguished:
(a) degradation (the signal is lost), (b) decoupling (the signal is kept but not used), (c) criterion shift
(the signal is used but the answer threshold moves). RQ2 asks whether the reward for "I don't know" decides which happens.

**Main findings.**
- A linear probe on one hidden state separates complete from incomplete evidence with AUROC 0.89–0.96 in all
  15 model–dataset pairs (9 models: Qwen2.5-3B/7B and Llama-3.2-3B, each pre-RL, Search-R1 PPO and Search-R1 GRPO;
  MuSiQue and HotpotQA).
- The agents' answer-or-search decisions reach 0.50–0.69. The gap already exists before RL; RL mainly moves the
  answer threshold.
- Thresholding the probe answers on 65–87% of complete-evidence cases at a 10% false-answer rate, 3–6 times as often
  as the recalibrated agent.
- In a live multi-turn search loop, a probe trained on live states raises pre-RL exact match by 2.7 (MuSiQue) and
  4.4 (HotpotQA) points; for RL agents it does not change accuracy but cuts unnecessary searches by 38–61%.
- In controlled RL (Qwen2.5-1.5B, LoRA GRPO), every arm keeps the probe (0.88–0.90) while the "I don't know" score
  separates evidence less well (0.46–0.61 vs 0.69 before). A random reward keeps 0.68 at the lower learning rate but
  falls to 0.60–0.62 at the higher one, so part of that drop is training drift. A fixed reward for abstaining ends
  at all or nothing; paying for it only on incomplete evidence stays selective in 2 of 5 seeds.

## Layout
| Path | What it does | GPU |
|---|---|---|
| `src/get_musique.py`, `src/get_hotpotqa.py` | Download MuSiQue-Ans / HotpotQA dev; HotpotQA bridge questions are converted to MuSiQue format | no |
| `src/build_pairs.py` | Minimal pairs: complete, bridge-removed, answer-removed (paragraph swap) and sentence-deletion contexts | no |
| `src/make_filler_pairs.py` | Filler-swap control (evidence stays complete) | no |
| `src/run_models.py` | One model: hidden states at the end of the evidence, next action, answer-vs-search margin, EM, Yes/No readout | yes |
| `src/analyze.py` | Behavior (AUROC, H/F, d', c), probes with layer selection on half A, shortcut baselines, pre-RL probe transfer | no |
| `src/final_exps.py` | Final turn with "I don't know", steering along the probe direction, closed-book filter | yes |
| `src/analyze_final.py` | Repeated splits, filler control, closed-book filter, final turn, steering, decision policies | no |
| `src/live_search.py` | Live multi-turn search loop, version 1 (single-turn probe) | yes |
| `src/live_search2.py` | Live loop, version 2 (probe trained on live states; probe and assist policies; paired tests) | yes |
| `src/rq2_train.py`, `src/analyze_rq2.py` | RQ2: LoRA GRPO on one answer-or-abstain decision; arms differ only in the "I don't know" reward | yes / no |
| `src/fluency.py`, `src/make_viewer.py` | Fluency check of the edits; HTML evidence viewer | yes / no |
| `run_*.sh` | Job queues used on the shared GPU server (`run_queue.sh`, `run_live2.sh` run lists of jobs per GPU in the background) | – |
| `paper/figs/` | Scripts that make the report's figures (`make_figs.py`) and appendix tables (`gen_tables.py`, `gen_live_tables.py`, `wrap_tables.py`) from the analysis outputs | no |
| `summaries/` | The analysis outputs behind every number in the report (summaries, CSVs, RQ2 training logs); no GPU needed to check them | – |
| `tests/` | Synthetic data and a tiny model for offline tests | no |

## Where each result in the report comes from
| Report | File in `summaries/` |
|---|---|
| Probe vs decision AUROC, H/F, d′, c (Fig. 1, Table 6) | `main_dec4/core`, `main_dec4/q7`, `main_dec4/llama`, `musique_qwen3b`, `extra/hotpot*` (`behavior.csv`, `probes.csv`, `summary.md`) |
| Shortcut baselines, repeated splits (Tables 4–5) | `*/baselines.csv`, `main_dec4/sentdel_own` |
| Filler swap, closed-book, final turn, decision rules (Fig. 2, Tables 7–8) | `main_dec4/final`, `extra/final_*` (`final_summary.md`, `robust_splits.csv`) |
| Steering (Table 11) | `steering_k48/final_summary.md` |
| Live loop (Tables 3, 9, 10) | `live_loop_v2/*/live2_summary.md`, `live2_meta.json` |
| RQ2 arms and training curves (Fig. 3, Table 12) | `controlled_rl/rq2_summary.md`, `controlled_rl/train_logs/*.jsonl` |

Regenerate the figures with `python paper/figs/make_figs.py <results root>`.

## Running
```bash
export WORK=/path/to/large/disk          # model weights, hidden states and run outputs go here
pip install -r requirements.txt           # plus torch for your CUDA version
python src/get_musique.py --out data/musique/musique_ans_v1.0_dev.jsonl
python src/build_pairs.py --musique data/musique/musique_ans_v1.0_dev.jsonl --out data/pairs_musique2hop.jsonl --seed 0 --max_len_gap 0.30
python src/get_hotpotqa.py --out data/hotpotqa/hotpot_dev_as_musique.jsonl --max_questions 1500
python src/build_pairs.py --musique data/hotpotqa/hotpot_dev_as_musique.jsonl --out data/pairs_hotpot2hop.jsonl --seed 0 --max_len_gap 0.30

# main protocol, one model (repeat for each checkpoint; the agent writes its own first search)
python src/run_models.py --pairs data/pairs_musique2hop.jsonl --model PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2 \
    --tag sr1_grpo_own --out_dir $WORK/runs --first_turn sampled --batch_size 16
python src/analyze.py --pairs data/pairs_musique2hop.jsonl --runs $WORK/runs --tags inst_own,sr1_ppo_own,sr1_grpo_own --ref inst_own --out results

# post-midterm experiments (final turn, steering, closed-book, HotpotQA, 7B, Llama, RQ2) as background queues per GPU
bash run_queue.sh launch <GPU> qwen_grpo qwen_ppo qwen_inst hp_q3 hp_chain
bash run_rq2.sh setup && bash run_queue.sh launch <GPU> rq2v3_em rq2v3_idk10 rq2v3c_idk30
bash run_live2.sh queue <GPU> hp_grpo mq_grpo
bash run_analysis.sh && bash run_analysis.sh extra && bash run_analysis.sh dec7
```
Models: `Qwen/Qwen2.5-{3B,7B}-Instruct`, `meta-llama/Llama-3.2-3B-Instruct`, and the Search-R1 checkpoints
`PeterJinGo/SearchR1-nq_hotpotqa_train-{qwen2.5-3b,qwen2.5-7b}-it-em-{ppo,grpo}-v0.2` and
`PeterJinGo/SearchR1-nq_hotpotqa_train-llama3.2-3b-it-em-{ppo,grpo}`.

`run_all.sh` is the midterm script; the final runs use `--first_turn sampled` as above.

## Use of AI
The code was written with the help of Claude (Anthropic); `src/live_search.py` and `run_live.sh` were written with the help of
Gemini (Google). The author designed the study, ran all experiments and checked the results.
