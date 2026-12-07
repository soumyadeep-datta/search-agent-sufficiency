"""Create a tiny random Qwen2 model + BPE tokenizer locally (no downloads) to smoke-test run_models.py."""
import json
import sys

from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

out = sys.argv[1]
pairs = sys.argv[2]

texts = []
for line in open(pairs):
    it = json.loads(line)
    texts.append(it["question"])
    for c in it["contexts"].values():
        for d in c["docs"]:
            texts.append(d["title"] + " " + d["text"])
texts += ["<think> reasoning </think> <search> query </search> <information> Doc 1(Title: x) y </information> "
          "<answer> Beijing </answer> Answer the given question. Yes No"] * 50

specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
tk = Tokenizer(models.BPE(unk_token=None))
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=600, special_tokens=specials,
                                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                     "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
tok.save_pretrained(out)

cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                  eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
Qwen2ForCausalLM(cfg).save_pretrained(out)
print("saved tiny model to", out, "vocab", len(tok))
