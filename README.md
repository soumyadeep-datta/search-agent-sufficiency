# search-agent-sufficiency: does RL teach search agents to ignore what they know?

Code for the CS 769 (Advanced NLP, UW–Madison, Fall 2026) final project by Soumyadeep Datta.

**Question.** RL-trained search agents (Search-R1) decide after every retrieval whether to answer or search again.
We test whether the agent's hidden state still tells complete evidence from incomplete evidence, and whether the
answer-or-search decision uses that information. Three possible effects of RL are distinguished:
(a) degradation (the signal is lost), (b) decoupling (the signal is kept but not used), (c) criterion shift
(the signal is used but the answer threshold moves). RQ2 asks whether the reward for "I don't know" decides which happens.

**Main findings.**
- A linear probe on one hidden state separates complete from incomplete evidence with AUROC 0.89–0.96 in all
  15 models (Qwen2.5-3B/7B, Llama-3.2-3B; pre-RL, Search-R1 PPO, Search-R1 GRPO; MuSiQue and HotpotQA).
- The agents' answer-or-search decisions reach 0.50–0.69. The gap already exists before RL; RL mainly moves the
  answer threshold.
- Thresholding the probe answers on 65–87% of complete-evidence cases at a 10% false-answer rate, 3–6 times as often
  as the recalibrated agent.
- In controlled RL (Qwen2.5-1.5B, LoRA GRPO), rewards that differ only in the payoff for "I don't know" keep the
  probe intact but weaken the decision's use of it, and abstention ends at all or nothing.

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
| `paper/figs/` | Scripts that make the report's figures and appendix tables from the analysis outputs | no |
| `tests/` | Synthetic data and a tiny model for offline tests | no |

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
Most of the code was written with Claude (Anthropic); `src/live_search.py` and `run_live.sh` were written with
Gemini (Google). The author designed the study, ran all experiments and checked the results.
