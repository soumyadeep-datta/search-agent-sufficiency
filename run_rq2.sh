#!/bin/bash
# RQ2: controlled RL where only the reward for "I don't know" differs (Qwen2.5-1.5B-Instruct, LoRA GRPO).
# Run from the suffrl/ folder.
#
#   export WORK=/path/to/large/disk
#   bash run_rq2.sh setup                    # once: installs peft, downloads MuSiQue train, builds training pairs (~10 min, CPU)
#   bash run_rq2.sh check                    # 5-minute test on one GPU (set CUDA_VISIBLE_DEVICES first)
#   bash run_rq2.sh launch 6 7               # arms em_s0, idk_s0, rand_s0 (then em_s1, idk_s1, rand_s1 if more GPUs)
#   bash run_rq2.sh status
#   bash run_rq2.sh analyze                  # after every arm has finished and been measured
set -uo pipefail
: "${WORK:?Set WORK first, e.g. export WORK=/path/to/large/disk}"
source "$WORK/venv/bin/activate"
export HF_HOME="$WORK/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R="$WORK/rq2"; E="$WORK/rq2_eval"
mkdir -p "$R" "$E" logs
BASE=Qwen/Qwen2.5-1.5B-Instruct
STEPS=${STEPS:-300}
LR=${LR:-5e-6}     # version 2 learning rate (the first runs used 2e-5, which moved the model too far per step)

measure() {   # $1 tag  $2 model path
  python src/final_exps.py final --pairs data/pairs_musique2hop.jsonl --model "$2" --tag "$1" --out_dir "$E" \
    --variants idk --first_turn canonical --save_hidden --batch_size 32
}

arm_chain() {  # $1 arm  $2 seed
  local name="$1_s$2"; [ "$1" = random ] && name="rand_s$2"
  python src/rq2_train.py --train data/pairs_musique2hop_train.jsonl --arm "$1" --seed "$2" --out "$R/$name" \
    --steps $STEPS --model $BASE
  measure "$name" "$R/$name/step$STEPS"
}

arm2() {   # $1 run name  $2 arm (em|idk|random)  $3 reward for "I don't know"  $4.. extra training options
  python src/rq2_train.py --train data/pairs_musique2hop_train.jsonl --arm "$2" --idk_reward "$3" --seed 0 \
    --out "$R/$1" --steps $STEPS --model $BASE --lr $LR "${@:4}"
  measure "$1" "$R/$1/step$STEPS"
}

case "${1:-}" in
  setup)
    pip install -q "peft>=0.15,<0.23"
    [ -f data/musique/musique_ans_v1.0_train.jsonl ] || python src/get_musique.py --split train \
        --out data/musique/musique_ans_v1.0_train.jsonl
    python src/build_pairs.py --musique data/musique/musique_ans_v1.0_train.jsonl \
        --out data/pairs_musique2hop_train.jsonl --seed 0 --max_len_gap 0.30
    ;;
  check)
    : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one free GPU first}"
    python src/rq2_train.py --train data/pairs_musique2hop_train.jsonl --arm idk --out "$R/check" --steps 3 \
        --save_every 3 --model $BASE \
      && python src/final_exps.py final --pairs data/pairs_musique2hop.jsonl --model "$R/check/step3" --tag check \
        --out_dir "$E" --variants idk --first_turn canonical --save_hidden --max_questions 8 --batch_size 16 \
      && echo "CHECK PASSED (note the seconds per step printed above)"
    ;;
  launch)
    shift
    ARMS=("em 0" "idk 0" "random 0" "em 1" "idk 1" "random 1")
    GPUS=("$@")
    n=${#GPUS[@]}
    if [ $n -lt 1 ]; then echo "give free GPU numbers"; exit 1; fi
    for i in "${!ARMS[@]}"; do
      [ $i -ge $(( n < 3 ? 3 : n )) ] && break      # at least the three seed-0 arms; seed 1 only with spare GPUs
      g=${GPUS[$((i % n))]}
      set -- ${ARMS[$i]}
      nohup bash -c "exec 9>logs/gpu$g.lock; flock 9; export CUDA_VISIBLE_DEVICES=$g; bash run_rq2.sh __arm $1 $2" \
        > "logs/rq2_$1_s$2.log" 2>&1 &
      echo "started arm $1 seed $2 on GPU $g (log: logs/rq2_$1_s$2.log)"
    done
    g=${GPUS[0]}
    nohup bash -c "exec 9>logs/gpu$g.lock; flock 9; export CUDA_VISIBLE_DEVICES=$g; bash run_rq2.sh __base" \
      > logs/rq2_base.log 2>&1 &
    echo "queued the pre-RL 1.5B measurement on GPU $g"
    ;;
  __arm) arm_chain "$2" "$3"; echo "=== ARM $2 $3 FINISHED ===" ;;
  __base) measure base $BASE; echo "=== BASE FINISHED ===" ;;
  __arm2) arm2 "${@:2}"; echo "=== ARM $2 FINISHED ===" ;;
  status) for f in logs/rq2_*.log; do echo "--- $f"; tail -n 2 "$f"; done ;;
  analyze)
    M=base; for d in v3c_idk30 v3cs1_idk30 v3cs2_idk30 v3cs3_idk30 v3cs4_idk30 v3_rand v3s1_rand v3_em v3_idk10 v3_idk20 v3_idk30 v3s1_em v3s1_idk10 v3s1_idk20 v3s1_idk30 v2_em v2_idk05 v2_idk10 v2_idk20 v2_rand em_s0; do [ -f "$E/$d/final_records.jsonl" ] && M="$M,$d"; done
    python src/analyze_rq2.py --pairs data/pairs_musique2hop.jsonl --fin "$E" --models "$M" --train_dirs "$R" \
      --out results_rq2 2>&1 | tee logs/analyze_rq2.log
    ;;
  *) echo "usage: bash run_rq2.sh {setup|check|launch GPU...|status|analyze}"; exit 1 ;;
esac
