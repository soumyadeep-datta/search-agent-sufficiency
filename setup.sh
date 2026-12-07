#!/bin/bash
# One-time setup on instgpu-05 (or any Linux GPU box).
# Run from the suffrl/ folder:   export WORK=/path/on/local/disk ; bash setup.sh
set -euo pipefail
: "${WORK:?Set WORK to a folder on the LOCAL disk of the server (not your AFS home), e.g. export WORK=/scratch/\$USER}"
TORCH_CUDA=${TORCH_CUDA:-cu126}   # PyTorch CUDA build; if CUDA is not detected below, try cu124 or cu121

echo "== GPU / driver =="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version --format=csv || true

mkdir -p "$WORK"
python3 -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
pip install -U pip
pip install torch --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
pip install -r requirements.txt
python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "| transformers", transformers.__version__)
if not torch.cuda.is_available():
    raise SystemExit("torch cannot see the GPU. Re-run with a different build, e.g.: TORCH_CUDA=cu124 bash setup.sh")
EOF

export HF_HOME="$WORK/hf_cache"
mkdir -p data/musique

# MuSiQue-Ans dev (Hugging Face mirror; falls back to the official Google Drive zip)
if ! python src/get_musique.py --out data/musique/musique_ans_v1.0_dev.jsonl; then
  echo "HF mirror failed; trying the official zip"
  (cd data/musique && gdown 1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h -O musique_v1.0.zip \
     && unzip -o musique_v1.0.zip && cp data/musique_ans_v1.0_dev.jsonl . )
fi

python src/build_pairs.py --musique data/musique/musique_ans_v1.0_dev.jsonl \
  --out data/pairs_musique2hop.jsonl --seed 0 --max_len_gap 0.30

# Pre-download model weights into $HF_HOME (about 30 GB total)
python - <<'EOF'
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen2.5-0.5B-Instruct",
          "Qwen/Qwen2.5-3B-Instruct",
          "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2",
          "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2"]:
    print("downloading", m, flush=True)
    snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt", "vocab.json"])
EOF

# Check how Search-R1's retrieval corpus writes titles (decides TITLE_QUOTES). Non-fatal.
python - <<'EOF' || echo "(corpus check skipped)"
from datasets import load_dataset
ds = load_dataset("PeterJinGo/wiki-18-corpus", split="train", streaming=True)
row = next(iter(ds))
c = row.get("contents", str(row))
print("First wiki-18 corpus line (title is the first line):", repr(c[:120]))
print("-> titles are quoted: keep TITLE_QUOTES=1" if c.startswith('"') else "-> titles NOT quoted: export TITLE_QUOTES=0")
EOF
echo "Setup done. Next: bash run_all.sh smoke"
