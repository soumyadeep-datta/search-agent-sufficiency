#!/bin/bash
# All analyses for the final report (CPU only). Run from the suffrl/ folder:
#   export WORK=/path/to/large/disk
#   bash run_analysis.sh            # ~30-60 min; writes results_* folders and results_dec4.tgz
set -uo pipefail
: "${WORK:?Set WORK first, e.g. export WORK=/path/to/large/disk}"
source "$WORK/venv/bin/activate"
export HF_HOME="$WORK/hf_cache"
export CUDA_VISIBLE_DEVICES=""
mkdir -p logs
RUNS="$WORK/runs"

if [ "${1:-}" = dec7 ]; then        # bash run_analysis.sh dec7   -> results_dec7.tgz
  python src/analyze_final.py --pairs data/pairs_musique2hop.jsonl --runs "$RUNS" --fin "$WORK/runs_final_k48" --layer 25 \
    --models sr1_ppo:PPO,sr1_grpo:GRPO --out results_steer_k48 2>&1 | tee logs/analyze_steer_k48.log | tail -n 2
  bash run_rq2.sh analyze > /dev/null 2>&1; tail -n 3 logs/analyze_rq2.log
  mkdir -p results_rq2/train_logs
  for d in "$WORK"/rq2/*/; do n=$(basename "$d"); [ -f "$d/train_log.jsonl" ] && cp "$d/train_log.jsonl" "results_rq2/train_logs/$n.jsonl"; done
  tar czf results_dec7.tgz results_steer_k48 results_rq2 logs/analyze_steer_k48.log logs/analyze_rq2.log 2>/dev/null
  echo "=== packed results_dec7.tgz"; exit 0
fi

if [ "${1:-}" = extra ]; then       # bash run_analysis.sh extra   -> results_extra.tgz (run after the chains finish)
  F="$WORK/runs_final"
  python src/analyze_final.py --pairs data/pairs_hotpot2hop.jsonl --runs "$RUNS" --fin "$F" --layer 25 \
    --models hp_inst:Pre-RL,hp_ppo:PPO,hp_grpo:GRPO --out results_final_hotpot 2>&1 | tee logs/analyze_final_hotpot.log | tail -n 2
  python src/analyze_final.py --pairs data/pairs_musique2hop.jsonl --runs "$RUNS" --fin "$F" --layer 20 \
    --models q7_inst:Pre-RL,q7_ppo:PPO,q7_grpo:GRPO --out results_final_q7 2>&1 | tee logs/analyze_final_q7.log | tail -n 2
  python src/analyze_final.py --pairs data/pairs_musique2hop.jsonl --runs "$RUNS" --fin "$F" --layer 20 \
    --models llama_inst:Pre-RL,llama_ppo:PPO,llama_grpo:GRPO --out results_final_llama 2>&1 | tee logs/analyze_final_llama.log | tail -n 2
  bash run_analysis.sh hotpot
  tar czf results_extra.tgz results_final_hotpot results_final_q7 results_final_llama results_hotpot results_hotpot7 results_rq2 \
    logs/analyze_*.log 2>/dev/null
  echo "=== packed results_extra.tgz"; exit 0
fi

if [ "${1:-}" = hotpot ]; then      # bash run_analysis.sh hotpot   -> results_hotpot*.tgz
  python src/analyze.py --pairs data/pairs_hotpot2hop.jsonl --runs "$RUNS" \
    --tags hp_inst_own,hp_ppo_own,hp_grpo_own --ref hp_inst_own --out results_hotpot --n_jobs 16 \
    2>&1 | tee logs/analyze_hotpot.log | tail -n 3
  [ -f "$RUNS/hp7_grpo_own/records.jsonl" ] && python src/analyze.py --pairs data/pairs_hotpot2hop.jsonl --runs "$RUNS" \
    --tags hp7_inst_own,hp7_ppo_own,hp7_grpo_own --ref hp7_inst_own --out results_hotpot7 --n_jobs 16 \
    2>&1 | tee logs/analyze_hotpot7.log | tail -n 3
  bash run_rq2.sh analyze > /dev/null 2>&1; tail -n 3 logs/analyze_rq2.log
  mkdir -p results_rq2/train_logs
  for d in "$WORK"/rq2/*/; do n=$(basename "$d"); [ -f "$d/train_log.jsonl" ] && cp "$d/train_log.jsonl" "results_rq2/train_logs/$n.jsonl"; done
  tar czf results_hotpot.tgz results_hotpot results_hotpot7 results_rq2 logs/analyze_hotpot*.log logs/analyze_rq2.log 2>/dev/null
  echo "=== packed results_hotpot.tgz"; exit 0
fi

echo "=== 1/5 new 3B Qwen experiments (final turn, steering, closed-book, filler, robustness, policy)"
python src/analyze_final.py --pairs data/pairs_musique2hop.jsonl --runs "$RUNS" --fin "$WORK/runs_final" \
  --out results_final 2>&1 | tee logs/analyze_final.log | tail -n 3

echo "=== 2/5 Llama-3.2-3B family"
python src/analyze.py --pairs data/pairs_musique2hop.jsonl --runs "$RUNS" \
  --tags llama_inst_own,llama_ppo_own,llama_grpo_own --ref llama_inst_own \
  --out results_llama --n_jobs 16 2>&1 | tee logs/analyze_llama.log | tail -n 3

echo "=== 3/5 Qwen2.5-7B family"
python src/analyze.py --pairs data/pairs_musique2hop.jsonl --runs "$RUNS" \
  --tags q7_inst_own,q7_ppo_own,q7_grpo_own --ref q7_inst_own \
  --out results_q7 --n_jobs 16 2>&1 | tee logs/analyze_q7.log | tail -n 3

echo "=== 4/5 sentence deletion (sampled first turn)"
python src/analyze.py --pairs data/pairs_musique2hop_v2.jsonl --runs "$RUNS" \
  --tags inst_sd_own,sr1_ppo_sd_own,sr1_grpo_sd_own --ref inst_sd_own --contrasts h1s,h2s \
  --out results_sentdel_own --n_jobs 16 2>&1 | tee logs/analyze_sentdel_own.log | tail -n 3

echo "=== 5/5 RQ2"
bash run_rq2.sh analyze > /dev/null 2>&1; tail -n 3 logs/analyze_rq2.log

# training logs for the RQ2 figure / appendix
mkdir -p results_rq2/train_logs
for d in "$WORK"/rq2/*/; do
  n=$(basename "$d"); [ -f "$d/train_log.jsonl" ] && cp "$d/train_log.jsonl" "results_rq2/train_logs/$n.jsonl"
done

tar czf results_dec4.tgz results results_final results_llama results_q7 results_sentdel_own results_rq2 logs/analyze_*.log \
  2>/dev/null
echo "=== packed results_dec4.tgz ($(du -h results_dec4.tgz | cut -f1))"
