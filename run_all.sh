#!/bin/bash
# Usage (inside tmux, from the suffrl/ folder):
#   export WORK=/path/on/local/disk
#   bash run_all.sh smoke      # ~5 min, tiny model, 20 questions: checks everything works
#   bash run_all.sh full       # the three 3B models (about 3-5 GPU-hours total)
#   bash run_all.sh analyze    # CPU: tables + figures into results/
set -euo pipefail
: "${WORK:?Set WORK first}"
source "$WORK/venv/bin/activate"
export HF_HOME="$WORK/hf_cache"
RUNS="$WORK/runs"
PAIRS=data/pairs_musique2hop.jsonl
mkdir -p "$RUNS" logs
case "${1:-}" in analyze|analyze_sentdel|pairs2|viewer) NEED_GPU=0;; *) NEED_GPU=1;; esac
if [ "$NEED_GPU" = 1 ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  echo "Set CUDA_VISIBLE_DEVICES to one free GPU first (check nvidia-smi), e.g. export CUDA_VISIBLE_DEVICES=3"; exit 1
fi
BS=${BS:-16}          # lower to 8 if you hit CUDA out-of-memory
MAXQ=${MAXQ:-0}       # 0 = all questions; e.g. MAXQ=600 to halve the run time

case "${1:-}" in
  smoke)
    python src/run_models.py --pairs $PAIRS --model Qwen/Qwen2.5-0.5B-Instruct --tag smoke \
      --out_dir "$RUNS" --max_questions 20 --batch_size 8 2>&1 | tee logs/smoke.log
    python - <<EOF
import json
rs=[json.loads(l) for l in open("$RUNS/smoke/records.jsonl")]
from collections import Counter
print("actions:", Counter(r["action"] for r in rs), " stop:", Counter(r["stop_reason"] for r in rs))
print("margins (first 6):", [round(r["margin"],2) if r["margin"] is not None else None for r in rs[:6]])
print("example generation:\n", rs[0]["gen"][:500])
EOF
    ;;
  full)
    for spec in "inst Qwen/Qwen2.5-3B-Instruct" \
                "sr1_ppo PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2" \
                "sr1_grpo PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2"; do
      set -- $spec
      echo "=== $1 ($2) ==="
      python src/run_models.py --pairs $PAIRS --model "$2" --tag "$1" --out_dir "$RUNS" \
        --batch_size $BS --max_questions $MAXQ 2>&1 | tee "logs/$1.log"
    done
    ;;
  analyze)
    python src/analyze.py --pairs $PAIRS --runs "$RUNS" --tags inst,sr1_ppo,sr1_grpo --ref inst \
      --out results --n_jobs 16 2>&1 | tee logs/analyze.log
    ;;
  pairs2)
    # adds the sentence-deletion editing method; swap contexts must come out identical to the v1 file
    python src/build_pairs.py --musique data/musique/musique_ans_v1.0_dev.jsonl \
      --out data/pairs_musique2hop_v2.jsonl --seed 0 --max_len_gap 0.30
    python - <<'EOF2'
import json
a = {j["qid"]: j for j in map(json.loads, open("data/pairs_musique2hop.jsonl"))}
b = {j["qid"]: j for j in map(json.loads, open("data/pairs_musique2hop_v2.jsonl"))}
same = all(a[q]["contexts"][c] == b[q]["contexts"][c] for q in a for c in a[q]["contexts"])
print("swap contexts identical to v1:", same and set(a) == set(b))
EOF2
    ;;
  fluency)
    python src/fluency.py --pairs data/pairs_musique2hop_v2.jsonl --model Qwen/Qwen2.5-3B-Instruct \
      --out results 2>&1 | tee logs/fluency.log
    ;;
  sentdel)
    for spec in "inst_sd Qwen/Qwen2.5-3B-Instruct" \
                "sr1_ppo_sd PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2" \
                "sr1_grpo_sd PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2"; do
      set -- $spec
      echo "=== $1 ($2) ==="
      python src/run_models.py --pairs data/pairs_musique2hop_v2.jsonl --model "$2" --tag "$1" --out_dir "$RUNS" \
        --conds sufficient,insuff_h1_sent,insuff_h2_sent --batch_size $BS --max_questions $MAXQ 2>&1 | tee "logs/$1.log"
    done
    ;;
  analyze_sentdel)
    python src/analyze.py --pairs data/pairs_musique2hop_v2.jsonl --runs "$RUNS" \
      --tags inst_sd,sr1_ppo_sd,sr1_grpo_sd --ref inst_sd --contrasts h1s,h2s \
      --out results_sentdel --n_jobs 16 2>&1 | tee logs/analyze_sentdel.log
    ;;
  viewer)
    python src/make_viewer.py --pairs data/pairs_musique2hop_v2.jsonl --runs "$RUNS" \
      --tags inst,sr1_ppo,sr1_grpo,inst_sd:inst,sr1_ppo_sd:sr1_ppo,sr1_grpo_sd:sr1_grpo \
      --fluency results/fluency.jsonl --n 150 --out results/evidence_viewer.html
    ;;
  *) echo "usage: bash run_all.sh {smoke|full|analyze|pairs2|fluency|sentdel|analyze_sentdel|viewer}"; exit 1;;
esac
