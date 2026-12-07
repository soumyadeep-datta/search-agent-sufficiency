#!/bin/bash
# Run a list of jobs one after another on one GPU, in the order given. Run from the suffrl/ folder.
#
#   export WORK=/path/to/large/disk
#   bash run_queue.sh launch 5 rq2_idk qwen_inst filler q7_inst     # background queue on GPU 5
#   bash run_queue.sh status                                         # last lines of every job log
#
# Jobs:
#   rq2_em rq2_idk rq2_rand rq2_base         RQ2 first runs (learning rate 2e-5) and the pre-RL measurement
#   rq2v2_em rq2v2_idk05 rq2v2_idk10 rq2v2_idk20 rq2v2_rand   RQ2 version 2 (learning rate 5e-6; IDK reward 0 / 0.05 / 0.10 / 0.20; random)
#   rq2v3_em rq2v3_idk10 rq2v3_idk20 rq2v3_idk30   RQ2 version 3 (no division by the group std, learning rate 1e-5)
#   rq2v3s1_em rq2v3s1_idk10 rq2v3s1_idk20 rq2v3s1_idk30   the same with training seed 1
#   hp_q3 hp_q7                              main protocol on HotpotQA (3B and 7B Qwen families); needs hotpot pairs
#   hp_chain q7_chain llama_chain            final turn + steering + closed-book on HotpotQA-3B / 7B / Llama
#   rq2v3c_idk30 rq2v3cs1_idk30              RQ2 with "I don't know" rewarded only on incomplete evidence (seeds 0, 1)
#   rq2v3cs2_idk30 rq2v3cs3_idk30 rq2v3cs4_idk30   conditional reward, seeds 2-4
#   rq2v3_rand                               random reward with the version 3 settings (matched control)
#   steer_k48_ppo steer_k48_grpo             stronger steering (k = 4, 8, 16) on 3B Qwen MuSiQue -> $WORK/runs_final_k48
#   qwen_inst qwen_ppo qwen_grpo filler sentdel llama    the chains defined in run_final.sh
#   q7_inst q7_ppo q7_grpo                   main protocol on the Qwen2.5-7B models
# A job that fails is logged and the queue moves on to the next job.
set -uo pipefail
: "${WORK:?Set WORK first, e.g. export WORK=/path/to/large/disk}"
source "$WORK/venv/bin/activate"
export HF_HOME="$WORK/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

fam_chain() {   # $1 run tag  $2 model  $3 main-run tag (in $WORK/runs)  $4 probe layer  $5 pairs  $6 batch size
  python src/final_exps.py final --pairs "$5" --model "$2" --tag "$1" --out_dir "$WORK/runs_final" --batch_size "$6"
  python src/final_exps.py steer --pairs "$5" --model "$2" --tag "$1" --out_dir "$WORK/runs_final" --batch_size "$6" \
    --main_run "$WORK/runs/$3" --layer "$4"
  python src/final_exps.py closedbook --pairs "$5" --model "$2" --tag "$1" --out_dir "$WORK/runs_final" --batch_size 16
}
Q3I=Qwen/Qwen2.5-3B-Instruct
Q3P=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2
Q3G=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2
Q7I=Qwen/Qwen2.5-7B-Instruct
Q7P=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-ppo-v0.2
Q7G=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.2
LLI=meta-llama/Llama-3.2-3B-Instruct
LLP=PeterJinGo/SearchR1-nq_hotpotqa_train-llama3.2-3b-it-em-ppo
LLG=PeterJinGo/SearchR1-nq_hotpotqa_train-llama3.2-3b-it-em-grpo
MQ=data/pairs_musique2hop.jsonl
HP=data/pairs_hotpot2hop.jsonl

job() {
  case "$1" in
    steer_k48_grpo) python src/final_exps.py steer --pairs $MQ --model $Q3G --tag sr1_grpo --out_dir "$WORK/runs_final_k48" \
                      --batch_size 16 --main_run "$WORK/runs/sr1_grpo_own" --layer 25 --ks 4,8,16 ;;
    steer_k48_ppo)  python src/final_exps.py steer --pairs $MQ --model $Q3P --tag sr1_ppo --out_dir "$WORK/runs_final_k48" \
                      --batch_size 16 --main_run "$WORK/runs/sr1_ppo_own" --layer 25 --ks 4,8,16 ;;
    hp_chain)    fam_chain hp_inst $Q3I hp_inst_own 25 $HP 16; fam_chain hp_ppo $Q3P hp_ppo_own 25 $HP 16
                 fam_chain hp_grpo $Q3G hp_grpo_own 25 $HP 16 ;;
    q7_chain)    fam_chain q7_grpo $Q7G q7_grpo_own 20 $MQ 8; fam_chain q7_ppo $Q7P q7_ppo_own 20 $MQ 8
                 fam_chain q7_inst $Q7I q7_inst_own 20 $MQ 8 ;;
    llama_chain) fam_chain llama_grpo $LLG llama_grpo_own 20 $MQ 16; fam_chain llama_ppo $LLP llama_ppo_own 20 $MQ 16
                 fam_chain llama_inst $LLI llama_inst_own 20 $MQ 16 ;;
    rq2v3c_idk30)   bash run_rq2.sh __arm2 v3c_idk30 idk 0.30 --adv_norm none --lr 1e-5 --idk_mode incomplete_only ;;
    rq2v3cs2_idk30) bash run_rq2.sh __arm2 v3cs2_idk30 idk 0.30 --adv_norm none --lr 1e-5 --idk_mode incomplete_only --seed 2 ;;
    rq2v3cs3_idk30) bash run_rq2.sh __arm2 v3cs3_idk30 idk 0.30 --adv_norm none --lr 1e-5 --idk_mode incomplete_only --seed 3 ;;
    rq2v3cs4_idk30) bash run_rq2.sh __arm2 v3cs4_idk30 idk 0.30 --adv_norm none --lr 1e-5 --idk_mode incomplete_only --seed 4 ;;
    rq2v3_rand)     bash run_rq2.sh __arm2 v3_rand random 0 --adv_norm none --lr 1e-5 ;;
    rq2v3cs1_idk30) bash run_rq2.sh __arm2 v3cs1_idk30 idk 0.30 --adv_norm none --lr 1e-5 --idk_mode incomplete_only --seed 1 ;;
    rq2_em)   bash run_rq2.sh __arm em 0 ;;
    rq2_idk)  bash run_rq2.sh __arm idk 0 ;;
    rq2_rand) bash run_rq2.sh __arm random 0 ;;
    rq2_base) bash run_rq2.sh __base ;;
    rq2v2_em)    bash run_rq2.sh __arm2 v2_em em 0 ;;
    rq2v2_idk05) bash run_rq2.sh __arm2 v2_idk05 idk 0.05 ;;
    rq2v2_idk10) bash run_rq2.sh __arm2 v2_idk10 idk 0.10 ;;
    rq2v2_idk20) bash run_rq2.sh __arm2 v2_idk20 idk 0.20 ;;
    rq2v2_rand)  bash run_rq2.sh __arm2 v2_rand random 0 ;;
    rq2v3_em)    bash run_rq2.sh __arm2 v3_em em 0 --adv_norm none --lr 1e-5 ;;
    rq2v3_idk10) bash run_rq2.sh __arm2 v3_idk10 idk 0.10 --adv_norm none --lr 1e-5 ;;
    rq2v3_idk20) bash run_rq2.sh __arm2 v3_idk20 idk 0.20 --adv_norm none --lr 1e-5 ;;
    rq2v3_idk30) bash run_rq2.sh __arm2 v3_idk30 idk 0.30 --adv_norm none --lr 1e-5 ;;
    qwen_inst|qwen_ppo|qwen_grpo|filler|sentdel|llama) bash run_final.sh __chain "$1" ;;
    rq2v3s1_em)    bash run_rq2.sh __arm2 v3s1_em em 0 --adv_norm none --lr 1e-5 --seed 1 ;;
    rq2v3s1_idk10) bash run_rq2.sh __arm2 v3s1_idk10 idk 0.10 --adv_norm none --lr 1e-5 --seed 1 ;;
    rq2v3s1_idk20) bash run_rq2.sh __arm2 v3s1_idk20 idk 0.20 --adv_norm none --lr 1e-5 --seed 1 ;;
    rq2v3s1_idk30) bash run_rq2.sh __arm2 v3s1_idk30 idk 0.30 --adv_norm none --lr 1e-5 --seed 1 ;;
    hp_q3)
      for spec in "hp_inst_own Qwen/Qwen2.5-3B-Instruct" \
                  "hp_ppo_own PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2" \
                  "hp_grpo_own PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2"; do
        set -- $spec
        python src/run_models.py --pairs data/pairs_hotpot2hop.jsonl --model "$2" --tag "$1" --out_dir "$WORK/runs" \
          --first_turn sampled --batch_size 16
      done ;;
    hp_q7)
      for spec in "hp7_inst_own Qwen/Qwen2.5-7B-Instruct" \
                  "hp7_ppo_own PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-ppo-v0.2" \
                  "hp7_grpo_own PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.2"; do
        set -- $spec
        python src/run_models.py --pairs data/pairs_hotpot2hop.jsonl --model "$2" --tag "$1" --out_dir "$WORK/runs" \
          --first_turn sampled --batch_size 8
      done ;;
    q7_inst)  python src/run_models.py --pairs data/pairs_musique2hop.jsonl --model Qwen/Qwen2.5-7B-Instruct \
                --tag q7_inst_own --out_dir "$WORK/runs" --first_turn sampled --batch_size 8 ;;
    q7_ppo)   python src/run_models.py --pairs data/pairs_musique2hop.jsonl \
                --model PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-ppo-v0.2 \
                --tag q7_ppo_own --out_dir "$WORK/runs" --first_turn sampled --batch_size 8 ;;
    q7_grpo)  python src/run_models.py --pairs data/pairs_musique2hop.jsonl \
                --model PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.2 \
                --tag q7_grpo_own --out_dir "$WORK/runs" --first_turn sampled --batch_size 8 ;;
    *) echo "unknown job $1"; return 1 ;;
  esac
}

case "${1:-}" in
  launch)
    g="$2"; shift 2
    [ $# -ge 1 ] || { echo "usage: bash run_queue.sh launch GPU job1 job2 ..."; exit 1; }
    for j in "$@"; do case "$j" in rq2_em|rq2_idk|rq2_rand|rq2_base|rq2v2_em|rq2v2_idk05|rq2v2_idk10|rq2v2_idk20|rq2v2_rand|rq2v3_em|rq2v3_idk10|rq2v3_idk20|rq2v3_idk30|rq2v3s1_em|rq2v3s1_idk10|rq2v3s1_idk20|rq2v3s1_idk30|hp_q3|hp_q7|hp_chain|steer_k48_grpo|steer_k48_ppo|q7_chain|llama_chain|rq2v3c_idk30|rq2v3cs1_idk30|rq2v3cs2_idk30|rq2v3cs3_idk30|rq2v3cs4_idk30|rq2v3_rand|qwen_inst|qwen_ppo|qwen_grpo|filler|sentdel|llama|q7_inst|q7_ppo|q7_grpo) ;; *) echo "unknown job $j"; exit 1 ;; esac; done
    nohup bash -c "exec 9>logs/gpu$g.lock; flock 9; export CUDA_VISIBLE_DEVICES=$g; bash run_queue.sh __run $*" \
      >> "logs/queue_gpu$g.log" 2>&1 &
    echo "queue on GPU $g: $*   (queue log: logs/queue_gpu$g.log, job logs: logs/job_<name>.log)"
    ;;
  __run)
    shift
    for j in "$@"; do
      echo "$(date '+%a %H:%M') START $j on GPU $CUDA_VISIBLE_DEVICES"
      job "$j" > "logs/job_$j.log" 2>&1
      rc=$?
      echo "$(date '+%a %H:%M') END   $j  exit code $rc"
    done
    echo "$(date '+%a %H:%M') QUEUE FINISHED"
    ;;
  status)
    for f in logs/queue_gpu*.log; do echo "=== $f"; cat "$f"; done
    for f in logs/job_*.log; do echo "--- $f"; grep -v "Warning\|warn" "$f" | tail -n 2; done
    ;;
  *) echo "usage: bash run_queue.sh {launch GPU job...|status}"; exit 1 ;;
esac
