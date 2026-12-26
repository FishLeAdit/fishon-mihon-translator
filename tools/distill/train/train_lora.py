"""Step 5: LoRA fine-tune of CAT-Translate-0.8b on data/train.jsonl.

  python -m train.train_lora --name overfit --pages 100 --overfit   (first: can it learn 100 pages by heart?)
  python -m train.train_lora --name pilot-250 --pages 250
  python -m train.train_lora --name pilot-500

The result is a small adapter in models/NAME, to be merged into CAT in step 6.
Stop the teacher's llama-server first: both need the graphics card.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from common.prompt import CAT, messages, number

BASE = "cyberagent/CAT-Translate-0.8b"
IGNORE = -100  # marks the tokens that don't count in the loss


def read(path, limit=None):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()][:limit]


def load_tokenizer(base):
    """AutoTokenizer picks the wrong kind for CAT and splits English into single letters."""
    tokenizer = PreTrainedTokenizerFast.from_pretrained(base)
    if tokenizer.tokenize("Japanese text") != ["Japanese", "▁text"]:
        raise SystemExit(f"Wrong tokenizer: {tokenizer.tokenize('Japanese text')}")
    return tokenizer


def prompt_for(tokenizer, japanese):
    """The exact text the phone sends for this page."""
    text = tokenizer.apply_chat_template(
        messages(number(japanese), "cat"), tokenize=False, add_generation_prompt=True)
    phone = f"<|user|>{CAT}{number(japanese)}</s><|assistant|>"  # build_prompt() in fishon.cpp
    if text != phone:
        raise SystemExit(f"The prompt differs from the phone's:\n{text!r}\n{phone!r}")
    return text


def encode(tokenizer, pair):
    """One page as tokens, and the same tokens with the prompt blanked out for the loss."""
    prompt = tokenizer(prompt_for(tokenizer, pair["ja"]), add_special_tokens=False)["input_ids"]
    reply = tokenizer(number(pair["en"]), add_special_tokens=False)["input_ids"]
    reply.append(tokenizer.eos_token_id)  # teaches it to stop
    return prompt + reply, [IGNORE] * len(prompt) + reply


def loss_of(model, batch, device):
    """Summed loss over the reply tokens of a few pages, and how many tokens that was."""
    longest = max(len(tokens) for tokens, _ in batch)
    ids = torch.tensor([t + [0] * (longest - len(t)) for t, _ in batch], device=device)
    labels = torch.tensor([l + [IGNORE] * (longest - len(l)) for _, l in batch], device=device)
    mask = torch.tensor([[1] * len(t) + [0] * (longest - len(t)) for t, _ in batch], device=device)

    base = model.get_base_model()
    with torch.autocast(device, dtype=torch.bfloat16):
        hidden = base.model(input_ids=ids, attention_mask=mask).last_hidden_state
        # The output at one position predicts the NEXT token, so the labels shift by one
        target = labels[:, 1:]
        counts = target != IGNORE
        logits = base.lm_head(hidden[:, :-1][counts])  # reply positions only, which saves memory
    return cross_entropy(logits.float(), target[counts], reduction="sum"), int(counts.sum())


@torch.no_grad()
def evaluate(model, data, micro, device):
    model.eval()
    total = count = 0
    for i in range(0, len(data), micro):
        loss, tokens = loss_of(model, data[i:i + micro], device)
        total, count = total + loss.item(), count + tokens
    model.train()
    return total / count


@torch.no_grad()
def recite(model, tokenizer, pairs, device):
    """How many lines the model repeats exactly as it was taught."""
    model.eval()
    right = lines = 0
    for pair in pairs:
        ids = tokenizer(prompt_for(tokenizer, pair["ja"]), add_special_tokens=False,
                        return_tensors="pt")["input_ids"].to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 max_new_tokens=512, do_sample=False, use_cache=True,
                                 eos_token_id=tokenizer.eos_token_id,
                                 pad_token_id=tokenizer.pad_token_id)
        said = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).splitlines()
        taught = number(pair["en"]).splitlines()
        right += sum(a.strip() == b.strip() for a, b in zip(said, taught))
        lines += len(taught)
    return right, lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="folder name under models/")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--pages", type=int, help="only the first N training pages")
    parser.add_argument("--epochs", type=int, help="times through the data (default 4, overfit 20)")
    parser.add_argument("--rate", type=float, default=2e-4, help="learning rate")
    parser.add_argument("--batch", type=int, default=8, help="pages per update")
    parser.add_argument("--micro", type=int, default=2, help="pages at once. Use 1 if memory runs out")
    parser.add_argument("--rank", type=int, default=16, help="size of the LoRA layers")
    parser.add_argument("--overfit", action="store_true", help="test: learn the pages by heart")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    epochs = args.epochs or (20 if args.overfit else 4)
    output = Path("models") / args.name
    if output.exists():
        raise SystemExit(f"{output} already exists. Pick another --name")
    random.seed(1)
    torch.manual_seed(1)

    # 1. The data
    tokenizer = load_tokenizer(args.base)
    pairs = read("data/train.jsonl", args.pages)
    train = [encode(tokenizer, pair) for pair in pairs]
    dev = train if args.overfit else [encode(tokenizer, p) for p in read("data/dev.jsonl")]
    if not train or not dev:
        raise SystemExit("data/train.jsonl or data/dev.jsonl is missing or empty")
    if args.pages and len(train) < args.pages:
        print(f"Note: asked for {args.pages} pages, but there are only {len(train)}")
    print(f"{len(train)} training pages, {len(dev)} dev pages, "
          f"longest {max(len(t) for t, _ in train + dev)} tokens")
    tokens, labels = train[0]
    print("NOT counted:", repr(tokenizer.decode([t for t, l in zip(tokens, labels) if l == IGNORE])))
    print("Counted:    ", repr(tokenizer.decode([l for l in labels if l != IGNORE])))

    # 2. The model: CAT frozen, plus small LoRA layers that learn
    # use_kernels=False: transformers would download speed-up code that needs triton, and crash
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, use_kernels=False).to(args.device)
    model.config.use_cache = False
    model.activation_checkpointing_enable()  # slower, but needs much less memory
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=args.rank, lora_alpha=2 * args.rank,
        lora_dropout=0.0 if args.overfit else 0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    learning = [p for p in model.parameters() if p.requires_grad]
    for p in learning:
        p.data = p.data.float()  # tiny updates get lost in 16-bit numbers
    model.print_trainable_parameters()

    # 3. The training loop
    steps = epochs * math.ceil(len(train) / args.batch)
    warmup = max(1, steps // 20)
    optimizer = torch.optim.AdamW(learning, lr=args.rate, weight_decay=0.0 if args.overfit else 0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps))))  # rise quickly, then fade out

    best = evaluate(model, dev, args.micro, args.device)
    print(f"Before training: dev loss {best:.3f}")
    start, step = time.perf_counter(), 0
    for epoch in range(1, epochs + 1):
        random.shuffle(train)
        total = count = 0
        for i in range(0, len(train), args.batch):
            batch = train[i:i + args.batch]
            size = sum(l != IGNORE for _, labels in batch for l in labels)
            for j in range(0, len(batch), args.micro):
                loss, tokens = loss_of(model, batch[j:j + args.micro], args.device)
                (loss / size).backward()  # adds up until the whole batch is in
                total, count = total + loss.item(), count + tokens
            torch.nn.utils.clip_grad_norm_(learning, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            left = (time.perf_counter() - start) / step * (steps - step) / 60
            print(f"\repoch {epoch}/{epochs}, step {step}/{steps}, loss {total / count:.3f}, "
                  f"{left:.0f} min left   ", end="", flush=True)

        dev_loss = evaluate(model, dev, args.micro, args.device)
        better = dev_loss < best
        print(f"\repoch {epoch}/{epochs}: train loss {total / count:.3f}, dev loss {dev_loss:.3f}"
              f"{' (best, saved)' if better else ''}          ")
        if better:
            best = dev_loss
            model.save_pretrained(output)
            tokenizer.save_pretrained(output)

    if args.overfit:
        right, lines = recite(model, tokenizer, pairs[:10], args.device)
        print(f"Recited {right} of {lines} lines exactly, on the first 10 pages")
    if args.device == "cuda":
        print(f"Most graphics memory used: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    print(f"Best dev loss {best:.3f}, adapter in {output}" if output.exists()
          else "The dev loss never improved, so nothing was saved")


if __name__ == "__main__":
    main()
