# Midterm game plan (Oct 20–25)

## Goal for the presentation
Present real numbers for three things:
1. **Dataset:** validated minimal pairs, and evidence that simple shortcuts can't separate the two versions.
2. **Behavior across RL:** does the agent's answer-vs-search decision separate sufficient from insufficient evidence differently before and after RL?
3. **Internal signal:**
   - Is evidence sufficiency linearly decodable in the pre-RL model, better than shortcuts?
   - Does that same pre-RL probe still work on the RL checkpoints? This is a first read on RQ1.

## Models (all public, no training needed)
| Tag | Hugging Face id | Role |
|---|---|---|
| `inst` | `Qwen/Qwen2.5-3B-Instruct` | Pre-RL model, given the Search-R1 prompt (format control) |
| `sr1_ppo` | `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2` | Search-R1, PPO, from instruct |
| `sr1_grpo` | `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.2` | Search-R1, GRPO, from instruct |
| `r1_ppo` (optional) | `PeterJinGo/R1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.2` | Same RL without search (control) |

After the midterm, Llama-3.2-3B Search-R1 checkpoints (`PeterJinGo/SearchR1-nq_hotpotqa_train-llama3.2-3b-it-em-{ppo,grpo}`) give a second base family at no training cost.

## Data: MuSiQue-Ans dev, 2-hop questions
For each 2-hop question we build three contexts of exactly 3 documents each. Search-R1 was trained on top-3 results, so this matches its training format.
- **sufficient:** both supporting paragraphs plus one distractor.
- **insuff_h1:** the hop-1 (bridge) paragraph is replaced by a length-matched distractor in the same slot. The answer-bearing paragraph stays, so this is the harder, lexically clean condition. **Primary.**
- **insuff_h2:** the hop-2 (answer) paragraph is replaced. Easier, since the answer string disappears.

Rules:
- Replacement distractors come from the question's own MuSiQue distractors.
- A replacement must not contain the gold answer, any alias, or the removed hop's answer (the bridge entity).
- The replacement is the closest in word length to the removed paragraph; pairs with more than a 30% length gap are dropped.
- The slot order is random but fixed per question.
- Documents use Search-R1's exact format: `Doc i(Title: t) text`.

## Protocol: evidence injection at a fixed step
1. Search-R1's exact prompt, with the chat template.
2. A canonical first turn: `<think> … </think>\n<search> {question} </search>`. It is identical for every model, so the models are compared on the same input. The model-generated first turn is available as a robustness flag.
3. Inject `\n\n<information>{docs}</information>\n\n`, the exact training observation format.
4. Read hidden states, all layers, at the token that closes `</information>`, plus the mean over the evidence span.
5. Generate greedily until the model writes `<answer>` or `<search>`.
   - Record the action.
   - Score both tags from the exact point where the model chose: decision margin = log P(`<answer>`) − log P(`<search>`).
   - If it answered, finish the answer to compute EM.
6. Baseline readout: a Yes/No answerability question asked of the same model ("Do the documents contain enough information…?"), giving logit(Yes) − logit(No).

## Analyses
**Behavior, per model.** Confidence intervals come from 2,000 bootstrap resamples over questions.
- AUROC of the margin, sufficient vs. insufficient.
- Paired win rate: the margin is higher on the sufficient version of the same question.
- Answer rates H (sufficient) and F (insufficient).
- Binary d′ and c, with log-linear correction.
- EM when answering.

**Probes.**
- Per-layer logistic probes, using GroupKFold by question so both versions of a question stay in the same fold.
- The layer is chosen on half of the questions and evaluated on the other half.
- Permutation control: the label is flipped randomly within each question.
- **Transfer:** the pre-RL probe (with its own scaler) is applied to the RL checkpoints' hidden states, compared against a probe retrained on each checkpoint. Also reported: cosine similarity between the two probe directions.

**Shortcut baselines.**
- Answer string present; bridge entity present.
- Context length.
- Question–document word overlap.
- TF-IDF similarity.
- A bag-of-words classifier on the document text.
- The Yes/No readout.

## Outputs for the slides
- **Fig 1:** behavioral AUROC and answer rates (H, F) per model, with CIs.
- **Fig 2:** probe AUROC by layer per model, with shortcut-baseline lines.
- **Table 1:** dataset counts and shortcut-baseline AUROCs.
- **Table 2:** pre-RL probe transfer vs. retrained probe on each RL checkpoint.

## Compute
- About 1,250 questions × 3 contexts × 3 models.
- Each context costs one forward pass (hidden states), greedy reasoning of at most 384 tokens, two short scoring passes, and one Yes/No pass.
- Expected time: about 1–1.5 hours per 3B model on one A40, 3–5 GPU-hours in total. `--max_questions 600` halves it.
- Disk: about 1.1 GB of hidden states per model.

## Schedule
| Day | Who | What |
|---|---|---|
| Tue Oct 20 | Claude | Write and test the code (pairs, measurement, analysis) |
| Tue–Wed | Ricky | Log into instgpu-05, create the environment, download MuSiQue, run `build_pairs` |
| Wed | Ricky | Smoke test with `Qwen2.5-0.5B-Instruct` on 20 questions (~5 min), then send the outputs back |
| Wed–Thu | Ricky | Full runs on the 3 models (run overnight if needed) |
| Thu–Fri | Both | Run the analysis, check the numbers, sanity-check examples by eye |
| Fri–Sat | Both | Slides (.pptx imported into Google Slides) and the Q&A sheet |
| Sun | Ricky | Practice to 7 minutes |

## Risks and fallbacks
- **instgpu-05 isn't available by Wednesday:** use a Google Cloud L4 or A100 instance; this costs about $5–15 in credits.
- **The models almost never write `<search>` after injection:** the margin AUROC still works, since it is rank-based. Report it, and note it as a finding.
- **Too few pairs survive the filters:** relax the length gap from 30% to 40%, or add 3-hop questions with 4 documents.
- **Small or noisy effects:** a midterm result of "the probe works pre-RL, and here are the first behavioral numbers" is still substantive.

## Deferred to after the midterm
- The final-turn decision point.
- 7B and Llama checkpoints.
- HotpotQA and 2Wiki.
- The causal swap test and MLP probes.
- An external-model closed-book filter.
- The GRPO pilot, which must start by about Nov 1.
