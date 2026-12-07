#!/bin/bash
# Post-midterm experiments. Run from the suffrl/ folder.
#
#   export WORK=/path/to/large/disk
#   bash run_final.sh check                 # 2-minute smoke test of the new code on one GPU (set CUDA_VISIBLE_DEVICES)
#   bash run_final.sh launch 1 2 3 4 5 6    # start all six job chains in the background, one per listed GPU
#   bash run_final.sh status                # last line of every log
#
# Each chain is a list of jobs that run one after another on its own GPU:
#   qwen_inst  qwen_ppo  qwen_grpo : final-turn (idk + forced), steering, closed-book    (~2.5 h each)
#   filler                          : filler-swap control on the three Qwen models          (~2 h)
#   sentdel                         : sentence-deletion runs on the three Qwen models       (~3 h)
#   llama                           : main protocol on Llama-3.2-3B (pre-RL, PPO, GRPO)     (~3 h)
set -uo pipefail
: "${WORK:?Set WORK first, e.g. export WORK=/path/to/large/disk}"
source "$WORK/venv/bin/activate"
export HF_HOME="$WORK/hf_cache"
RUNS="$WORK/runs"
FIN="$WORK/runs_final"
PAIRS=data/pairs_musique2hop.jsonl
mkdir -p "$FIN" logs
BS=${BS:-16}

QI=Qwen/Qwen2.5-3B-Instruct
QP=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2
QG=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2
LI=meta-llama/Llama-3.2-3B-Instruct
LP=PeterJinGo/SearchR1-nq_hotpotqa_train-llama3.2-3b-it-em-ppo
LG=PeterJinGo/SearchR1-nq_hotpotqa_train-llama3.2-3b-it-em-grpo

qwen_chain() {   # $1 short tag, $2 model, $3 main-run tag
  python src/final_exps.py final --pairs $PAIRS --model "$2" --tag "$1" --out_dir "$FIN" --batch_size $BS
  python src/final_exps.py steer --pairs $PAIRS --model "$2" --tag "$1" --out_dir "$FIN" --batch_size $BS \
    --main_run "$RUNS/$3"
  python src/final_exps.py closedbook --pairs $PAIRS --model "$2" --tag "$1" --out_dir "$FIN" --batch_size 32
}

chain() {
  case "$1" in
    qwen_inst) qwen_chain inst "$QI" inst_own ;;
    qwen_ppo)  qwen_chain sr1_ppo "$QP" sr1_ppo_own ;;
    qwen_grpo) qwen_chain sr1_grpo "$QG" sr1_grpo_own ;;
    filler)
      [ -f data/pairs_filler.jsonl ] || python src/make_filler_pairs.py --pairs $PAIRS \
          --musique data/musique/musique_ans_v1.0_dev.jsonl --out data/pairs_filler.jsonl
      for spec in "inst_fill $QI" "sr1_ppo_fill $QP" "sr1_grpo_fill $QG"; do
        set -- $spec
        python src/run_models.py --pairs data/pairs_filler.jsonl --model "$2" --tag "$1" --out_dir "$RUNS" \
          --conds sufficient,suff_filler --first_turn sampled --no_yesno --no_answers --batch_size $BS
      done ;;
    sentdel)
      for spec in "inst_sd_own $QI" "sr1_ppo_sd_own $QP" "sr1_grpo_sd_own $QG"; do
        set -- $spec
        python src/run_models.py --pairs data/pairs_musique2hop_v2.jsonl --model "$2" --tag "$1" --out_dir "$RUNS" \
          --conds sufficient,insuff_h1_sent,insuff_h2_sent --first_turn sampled --batch_size $BS
      done ;;
    llama)
      for spec in "llama_inst_own $LI" "llama_ppo_own $LP" "llama_grpo_own $LG"; do
        set -- $spec
        python src/run_models.py --pairs $PAIRS --model "$2" --tag "$1" --out_dir "$RUNS" \
          --first_turn sampled --batch_size $BS
      done ;;
    *) echo "unknown chain $1"; return 1 ;;
  esac
}

case "${1:-}" in
  check)
    : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one free GPU first}"
    python src/final_exps.py final --pairs $PAIRS --model $QG --tag check --out_dir "$FIN" --max_questions 6 --batch_size 8 \
      && python src/final_exps.py steer --pairs $PAIRS --model $QG --tag check --out_dir "$FIN" --max_questions 4 \
           --batch_size 8 --main_run "$RUNS/sr1_grpo_own" --ks 1 \
      && python src/final_exps.py closedbook --pairs $PAIRS --model $QG --tag check --out_dir "$FIN" --max_questions 20 \
      && python - "$FIN/check" <<'EOF'
import json, sys
d = sys.argv[1]
f = [json.loads(l) for l in open(d + "/final_records.jsonl")]
print("final rows:", len(f), " example:", {k: f[0][k] for k in ("cond", "variant", "action", "answer_pred", "abstain", "em")})
s = [json.loads(l) for l in open(d + "/steer_records.jsonl")]
print("steer rows:", len(s))
print("CHECK PASSED")
EOF
    ;;
  launch)
    shift
    CHAINS=(qwen_inst qwen_ppo qwen_grpo filler sentdel llama)
    GPUS=("$@")
    if [ ${#GPUS[@]} -lt 1 ]; then echo "give the free GPU numbers, e.g. bash run_final.sh launch 1 2 3 4 5 6"; exit 1; fi
    for i in "${!CHAINS[@]}"; do
      g=${GPUS[$((i % ${#GPUS[@]}))]}
      c=${CHAINS[$i]}
      # chains that share a GPU (fewer GPUs than chains) run one after the other via a per-GPU lock
      nohup bash -c "exec 9>logs/gpu$g.lock; flock 9; export CUDA_VISIBLE_DEVICES=$g; bash run_final.sh __chain $c" \
        > "logs/final_$c.log" 2>&1 &
      echo "started $c on GPU $g  (log: logs/final_$c.log)"
    done ;;
  __chain) chain "$2"; echo "=== CHAIN $2 FINISHED ===" ;;
  status)
    for f in logs/final_*.log; do echo "--- $f"; tail -n 2 "$f"; done ;;
  *) echo "usage: bash run_final.sh {check|launch GPU...|status}"; exit 1 ;;
esac
