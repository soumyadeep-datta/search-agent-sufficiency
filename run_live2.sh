#!/bin/bash
# Live search loop, version 2 (probe trained and calibrated on live half-A states). Run from suffrl/.
#   export WORK=/path/to/large/disk
#   bash run_live2.sh queue 7 hp_grpo mq_grpo hp_ppo     # one background queue per GPU (waits for that GPU's lock)
#   bash run_live2.sh status
#   bash run_live2.sh pack                                # -> results_live2.tgz
set -uo pipefail
: "${WORK:?Set WORK first, e.g. export WORK=/path/to/large/disk}"
source "$WORK/venv/bin/activate"
export HF_HOME="$WORK/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs "$WORK/runs_live"

Q3I=Qwen/Qwen2.5-3B-Instruct
Q3P=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2
Q3G=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2
MQ="--pairs data/pairs_musique2hop.jsonl --corpus data/musique/musique_ans_v1.0_dev.jsonl"
HP="--pairs data/pairs_hotpot2hop.jsonl --corpus data/hotpotqa/hotpot_dev_as_musique.jsonl"

one() {  # $1 tag  $2 model  $3 main-run tag  $4.. dataset args
  python src/live_search2.py --tag "$1" --model "$2" --main_run "$WORK/runs/$3" --layer 25 \
    --out_dir "$WORK/runs_live" --batch_size 16 "${@:4}"
}

job() {
  case "$1" in
    hp_grpo) one hp_grpo $Q3G hp_grpo_own $HP ;;
    hp_ppo)  one hp_ppo  $Q3P hp_ppo_own  $HP ;;
    hp_inst) one hp_inst $Q3I hp_inst_own $HP ;;
    mq_grpo) one mq_grpo $Q3G sr1_grpo_own $MQ ;;
    mq_ppo)  one mq_ppo  $Q3P sr1_ppo_own  $MQ ;;
    mq_inst) one mq_inst $Q3I inst_own     $MQ ;;
    check)   one check2_grpo $Q3G sr1_grpo_own $MQ --max_questions 16 ;;
    *) echo "unknown job $1"; return 1 ;;
  esac
}

case "${1:-}" in
  queue)
    g="$2"; shift 2
    for j in "$@"; do case "$j" in hp_grpo|hp_ppo|hp_inst|mq_grpo|mq_ppo|mq_inst|check) ;; *) echo "unknown job $j"; exit 1 ;; esac; done
    nohup bash -c "exec 9>logs/gpu$g.lock; flock 9; export CUDA_VISIBLE_DEVICES=$g; bash run_live2.sh __run $*" \
      >> "logs/live2_gpu$g.log" 2>&1 &
    echo "live2 queue on GPU $g: $*   (log: logs/live2_gpu$g.log, job logs: logs/live2_<job>.log)" ;;
  __run)
    shift
    for j in "$@"; do
      echo "$(date '+%a %H:%M') START live2:$j on GPU $CUDA_VISIBLE_DEVICES"
      job "$j" > "logs/live2_$j.log" 2>&1
      rc=$?
      echo "$(date '+%a %H:%M') END   live2:$j exit code $rc"
    done
    echo "$(date '+%a %H:%M') LIVE2 QUEUE FINISHED" ;;
  status)
    for f in logs/live2_gpu*.log; do [ -f "$f" ] && { echo "=== $f"; cat "$f"; }; done
    for f in logs/live2_*.log; do
      [[ "$f" == *live2_gpu* ]] && continue
      echo "--- $f"; grep -v -i "warn" "$f" | grep "\[" | tail -n 2
    done ;;
  pack)
    here=$(pwd); lg=$(ls logs/live2_*.log)
    (cd "$WORK" && tar czf "$here/results_live2.tgz" runs_live/*/live2_* -C "$here" $lg)
    echo "=== packed results_live2.tgz ($(du -h results_live2.tgz | cut -f1))" ;;
  *) echo "usage: bash run_live2.sh {queue GPU job...|status|pack}"; exit 1 ;;
esac
