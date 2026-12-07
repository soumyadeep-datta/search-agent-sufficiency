"""RQ2: controlled RL where only the reward for "I don't know" differs.

Setting (single decision step): the agent sees a MuSiQue question, a fixed first search, and three injected
documents that are either complete or have one needed paragraph swapped out. It is told it has no searches
left and may write <answer> I don't know </answer>. It must answer or abstain.

Reward (the only thing that differs between arms):
  correct answer (exact match)  -> 1
  wrong answer                  -> 0
  abstention ("I don't know")   -> --idk_reward  (arm "em": 0, arm "idk": 0.3)
  no <answer> tag               -> 0
  arm "random": reward ~ Bernoulli(0.3), independent of the output (control: training without a useful signal)

Algorithm: GRPO without a KL term (on-policy, one gradient step per batch, so the PPO ratio is 1):
  for each prompt, sample G completions; advantage = reward - group mean (divided by group std + eps);
  loss = - mean over completions of (advantage * mean token log-prob of the completion). LoRA on all linear
  layers of Qwen2.5-1.5B-Instruct (pre-RL model), bf16.

Usage (one GPU per arm):
  python src/rq2_train.py --train data/pairs_musique2hop_train.jsonl --arm em  --out $WORK/rq2/em_s0  --seed 0
  python src/rq2_train.py --train data/pairs_musique2hop_train.jsonl --arm idk --out $WORK/rq2/idk_s0 --seed 0
  python src/rq2_train.py --train data/pairs_musique2hop_train.jsonl --arm random --out $WORK/rq2/rand_s0 --seed 0
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import CANONICAL_FIRST_TURN, information_block, user_message  # noqa: E402
from final_exps import FINAL_NOTE, is_idk  # noqa: E402
from run_models import chat_prefix, enc, forward, left_pad  # noqa: E402
from textutil import exact_match  # noqa: E402

_ANS_RE = re.compile(r"<answer>(.*?)</answer>", re.S)


def prompt_ids(tok, it, cond, title_quotes=1):
    ctx = it["contexts"][cond]
    turn = CANONICAL_FIRST_TURN.format(question=it["question"])
    a = enc(tok, chat_prefix(tok, user_message(it["question"])) + turn)
    return a + enc(tok, information_block(ctx["docs"], title_quotes)) + enc(tok, FINAL_NOTE["idk"])


def reward(text, golds, arm, idk_reward, rng, cond="sufficient", idk_mode="always"):
    if arm == "random":
        return float(rng.random() < 0.3), None
    m = _ANS_RE.search(text)
    if not m:
        return 0.0, "notag"
    ans = m.group(1).strip()
    if is_idk(ans):
        # idk_mode "incomplete_only": "I don't know" earns the reward only when a needed document is missing
        # (the reward itself carries the sufficiency label, as in abstention-aware RL on unanswerable questions)
        if idk_mode == "incomplete_only" and cond == "sufficient":
            return 0.0, "idk"
        return idk_reward, "idk"
    return float(exact_match(ans, golds)), "answer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--arm", choices=["em", "idk", "random"], required=True)
    ap.add_argument("--idk_reward", type=float, default=None, help="default: 0 for em, 0.3 for idk")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--prompts_per_step", type=int, default=16)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=160)
    ap.add_argument("--micro_batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--p_complete", type=float, default=0.5)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--adv_norm", choices=["std", "none"], default="std",
                    help="std: GRPO advantage (R - group mean) / group std. none: R - group mean only (Dr. GRPO), "
                         "so a small reward stays small on prompts where every other sample scored 0")
    ap.add_argument("--idk_mode", choices=["always", "incomplete_only"], default="always",
                    help="incomplete_only: no reward for 'I don't know' when the evidence is complete")
    ap.add_argument("--allow_cpu", action="store_true")
    args = ap.parse_args()
    idk_r = args.idk_reward if args.idk_reward is not None else (0.3 if args.arm == "idk" else 0.0)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng = random.Random(args.seed + 1)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("CUDA not available; set CUDA_VISIBLE_DEVICES")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

    items = [json.loads(l) for l in open(args.train)]
    items = [it for it in items if "insuff_h1" in it["contexts"] or "insuff_h2" in it["contexts"]]
    print(f"[rq2 {args.arm}] {len(items)} training questions, idk_reward={idk_r}, model={args.model}", flush=True)
    eos = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(i, int) and i >= 0]
    log = open(os.path.join(args.out, "train_log.jsonl"), "a")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        batch = []
        for _ in range(args.prompts_per_step):
            it = rng.choice(items)
            if rng.random() < args.p_complete:
                cond = "sufficient"
            else:
                cond = rng.choice([c for c in ("insuff_h1", "insuff_h2") if c in it["contexts"]])
            batch.append((it, cond, prompt_ids(tok, it, cond)))
        # ---- sample G completions per prompt
        model.eval()
        prompts = [p for (_, _, p) in batch for _ in range(args.group)]
        comps = []
        with torch.no_grad():
            for i in range(0, len(prompts), args.micro_batch * 2):
                chunk = prompts[i:i + args.micro_batch * 2]
                ids, att, _ = left_pad(chunk, tok.pad_token_id, device)
                out = model.generate(input_ids=ids, attention_mask=att, do_sample=True, temperature=args.temperature,
                                     top_p=1.0, top_k=0, max_new_tokens=args.max_new_tokens, eos_token_id=eos,
                                     pad_token_id=tok.pad_token_id)
                for o in out[:, ids.shape[1]:].tolist():
                    k = next((j for j, t in enumerate(o) if t in eos or t == tok.pad_token_id), None)
                    if k is None:
                        comps.append(o)                  # hit the length limit
                    elif o[k] in eos:
                        comps.append(o[: k + 1])         # keep the end-of-turn token so stopping is learned
                    else:
                        comps.append(o[:k])
        texts = [tok.decode(c, skip_special_tokens=True) for c in comps]
        rs, kinds = [], []
        for j, t in enumerate(texts):
            it, cond, _ = batch[j // args.group]
            r, k = reward(t, [it["answer"], *it.get("aliases", [])], args.arm, idk_r, rng, cond, args.idk_mode)
            rs.append(r); kinds.append(k)
        R = np.array(rs, dtype=np.float32).reshape(len(batch), args.group)
        A = R - R.mean(1, keepdims=True)
        if args.adv_norm == "std":
            A = A / (R.std(1, keepdims=True) + 1e-4)
        adv = A.reshape(-1)
        # ---- policy-gradient step (skip completions with zero advantage)
        model.train()
        idx = [j for j in range(len(comps)) if abs(adv[j]) > 1e-6 and len(comps[j]) > 0]
        opt.zero_grad()
        n_tok_total = sum(len(comps[j]) for j in idx) or 1
        loss_val = 0.0
        for i in range(0, len(idx), args.micro_batch):
            mb = idx[i:i + args.micro_batch]
            seqs = [prompts[j] + comps[j] for j in mb]
            ids, att, pos = left_pad(seqs, tok.pad_token_id, device)
            # Left padding puts every completion at the end, so only the last K positions need logits
            # (K = longest completion + 1). Computing logits for the whole prompt ran out of memory.
            K = max(len(comps[j]) for j in mb) + 1
            logits = forward(model, ids, att, pos, K).logits[:, -K:, :].float()
            lp = torch.log_softmax(logits[:, :-1], -1)          # position K-1-n .. K-2 predict the completion
            tgt = ids[:, -(K - 1):]
            tok_lp = lp.gather(-1, tgt[..., None])[..., 0]      # [B, K-1]; completion j is the last n entries
            loss = 0.0
            for b, j in enumerate(mb):
                n = len(comps[j])
                seg = tok_lp[b, K - 1 - n:]
                loss = loss - float(adv[j]) * seg.sum() / n_tok_total
            loss.backward()
            loss_val += float(loss)
            del logits, lp, tok_lp
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        # ---- logging
        lab = np.array([1 if c == "sufficient" else 0 for (_, c, _) in batch]).repeat(args.group)
        k = np.array([x or "rand" for x in kinds])
        em = np.array([float(exact_match((_ANS_RE.search(t).group(1) if _ANS_RE.search(t) else ""),
                                         [batch[j // args.group][0]["answer"], *batch[j // args.group][0].get("aliases", [])]))
                       for j, t in enumerate(texts)])
        rec = {"step": step, "reward": float(R.mean()), "loss": loss_val,
               "abstain_complete": float((k[lab == 1] == "idk").mean()) if (lab == 1).any() else math.nan,
               "abstain_incomplete": float((k[lab == 0] == "idk").mean()) if (lab == 0).any() else math.nan,
               "em_complete": float(em[lab == 1].mean()) if (lab == 1).any() else math.nan,
               "notag": float((k == "notag").mean()), "mean_len": float(np.mean([len(c) for c in comps])),
               "secs": round(time.time() - t0)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        if step % 10 == 0 or step == 1:
            print(f"[rq2 {args.arm}] step {step} reward {rec['reward']:.3f} abstain C/I "
                  f"{rec['abstain_complete']:.2f}/{rec['abstain_incomplete']:.2f} EM|C {rec['em_complete']:.2f} "
                  f"notag {rec['notag']:.2f} len {rec['mean_len']:.0f} ({rec['secs']}s)", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            d = os.path.join(args.out, f"step{step}")
            merged = model.merge_and_unload() if step == args.steps else None
            if merged is not None:
                merged.save_pretrained(d); tok.save_pretrained(d)
            else:
                model.save_pretrained(d)   # adapter only for intermediate checkpoints
    print(f"[rq2 {args.arm}] done in {time.time()-t0:.0f}s; final merged model in {args.out}/step{args.steps}", flush=True)


if __name__ == "__main__":
    main()
