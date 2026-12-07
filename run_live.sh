#!/bin/bash
# Live multi-turn search loop (baseline agent policy vs probe-gated policy).
# Uses the same logs/gpu$g.lock flock as run_queue.sh, so queued jobs wait for
# whatever is currently running on that GPU to finish before starting.
#
#   export WORK=/path/to/large/disk
#   bash run_live.sh queue 5 mq_3b        # MuSiQue 3B (Pre-RL, PPO, GRPO) after GPU 5 finishes
#   bash run_live.sh queue 6 hp_3b        # HotpotQA 3B (Pre-RL, PPO, GRPO) after GPU 6 finishes
#   bash run_live.sh queue 7 mq_llama     # MuSiQue Llama-3.2-3B (Pre-RL, PPO, GRPO) after GPU 7 finishes
#   bash run_live.sh status               # check live queue + job logs
#   bash run_live.sh pack                 # pack results_live.tgz
set -uo pipefail
: "${WORK:?Set WORK first, e.g. export WORK=/path/to/large/disk}"
source "$WORK/venv/bin/activate"
export HF_HOME="$WORK/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs "$WORK/runs_live"

Q3I=Qwen/Qwen2.5-3B-Instruct
Q3P=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2
Q3G=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2
Q7I=Qwen/Qwen2.5-7B-Instruct
Q7P=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-ppo-v0.2
Q7G=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.2
LLI=meta-llama/Llama-3.2-3B-Instruct
LLP=PeterJinGo/SearchR1-nq_hotpotqa_train-llama3.2-3b-it-em-ppo
LLG=PeterJinGo/SearchR1-nq_hotpotqa_train-llama3.2-3b-it-em-grpo

MQ_P=data/pairs_musique2hop.jsonl
MQ_C=data/musique/musique_ans_v1.0_dev.jsonl
HP_P=data/pairs_hotpot2hop.jsonl
HP_C=data/hotpotqa/hotpot_dev_as_musique.jsonl

run_one() {  # $1 tag  $2 model  $3 main_run_tag  $4 layer  $5 pairs  $6 corpus  $7 bs  $8.. extra
  python src/live_search.py --tag "$1" --model "$2" --main_run "$WORK/runs/$3" \
    --layer "$4" --pairs "$5" --corpus "$6" --out_dir "$WORK/runs_live" --batch_size "$7" "${@:8}"
}

suite() {
  case "$1" in
    mq_3b)
      run_one mq_grpo "$Q3G" sr1_grpo_own 25 "$MQ_P" "$MQ_C" 16
      run_one mq_ppo  "$Q3P" sr1_ppo_own  25 "$MQ_P" "$MQ_C" 16
      run_one mq_inst "$Q3I" inst_own     25 "$MQ_P" "$MQ_C" 16 ;;
    hp_3b)
      run_one hp_grpo "$Q3G" hp_grpo_own  25 "$HP_P" "$HP_C" 16
      run_one hp_ppo  "$Q3P" hp_ppo_own   25 "$HP_P" "$HP_C" 16
      run_one hp_inst "$Q3I" hp_inst_own  25 "$HP_P" "$HP_C" 16 ;;
    mq_llama)
      run_one llama_grpo "$LLG" llama_grpo_own 20 "$MQ_P" "$MQ_C" 16
      run_one llama_ppo  "$LLP" llama_ppo_own  20 "$MQ_P" "$MQ_C" 16
      run_one llama_inst "$LLI" llama_inst_own 20 "$MQ_P" "$MQ_C" 16 ;;
    mq_q7)
      run_one q7_grpo "$Q7G" q7_grpo_own 20 "$MQ_P" "$MQ_C" 8
      run_one q7_ppo  "$Q7P" q7_ppo_own  20 "$MQ_P" "$MQ_C" 8
      run_one q7_inst "$Q7I" q7_inst_own 20 "$MQ_P" "$MQ_C" 8 ;;
    check)
      run_one check_grpo "$Q3G" sr1_grpo_own 25 "$MQ_P" "$MQ_C" 8 --max_questions 12 ;;
    *) echo "unknown suite: $1 (use mq_3b|hp_3b|mq_llama|mq_q7|check)"; return 1 ;;
  esac
}

case "${1:-}" in
  queue)
    g="$2"; shift 2
    [ $# -ge 1 ] || { echo "usage: bash run_live.sh queue GPU suite1 [suite2 ...]"; exit 1; }
    nohup bash -c "exec 9>logs/gpu$g.lock; flock 9; export CUDA_VISIBLE_DEVICES=$g; bash run_live.sh __run $*" \
      >> "logs/live_gpu$g.log" 2>&1 &
    echo "queued live search on GPU $g: $*  (log: logs/live_gpu$g.log)"
    ;;
  __run)
    shift
    for s in "$@"; do
      echo "$(date '+%a %H:%M') START live:$s on GPU $CUDA_VISIBLE_DEVICES"
      suite "$s" > "logs/live_$s.log" 2>&1
      rc=$?
      echo "$(date '+%a %H:%M') END   live:$s exit code $rc"
    done
    echo "$(date '+%a %H:%M') LIVE QUEUE FINISHED"
    ;;
  status)
    for f in logs/live_gpu*.log; do [ -f "$f" ] && { echo "=== $f"; cat "$f"; }; done
    for f in logs/live_*.log; do
      [[ "$f" == *live_gpu* ]] && continue
      [ -f "$f" ] && { echo "--- $f"; grep -v "Warning\|warn" "$f" | tail -n 3; }
    done
    ;;
  pack)
    mkdir -p results_live
    for d in "$WORK"/runs_live/*/; do
      n=$(basename "$d")
      [ -f "$d/live_summary.md" ] && cp "$d/live_summary.md" "results_live/${n}_summary.md"
      [ -f "$d/live_meta.json" ]  && cp "$d/live_meta.json"  "results_live/${n}_meta.json"
    done
    cat results_live/*_summary.md > results_live/ALL_SUMMARIES.md 2>/dev/null || true
    tar czf results_live.tgz results_live logs/live_*.log 2>/dev/null
    echo "=== packed results_live.tgz ($(du -h results_live.tgz | cut -f1))"
    ;;
  *) echo "usage: bash run_live.sh {queue GPU suite...|status|pack}"; exit 1 ;;
esac
