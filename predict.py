#!/usr/bin/env python3
"""
Предсказание вызовов инструментов с помощью Qwen3.5-0.8B (+LoRA-адаптер)

python predict.py --adapter <path or HF id | none> --input data/test_inputs.jsonl --output test_answers.jsonl
"""

import argparse, json, re, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3.5-0.8B"

SYSTEM = (
    "You are a function-calling assistant. You are given a user query and a list of available tools.\n"
    "Reply with ONLY a JSON list of calls, each of the form "
    '{"name": <tool name>, "arguments": {<parameter>: <value>}}.\n'
    "If none of the tools fits the query, reply with an empty list: []\n"
    "Do not add explanations."
)

def build_messages(row):
    user = f"Tools:\n{json.dumps(row['tools'], ensure_ascii=False)}\n\nQuery: {row['query']}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

def parse_calls(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="adapter path / HF id, or 'none' for the base model")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (for quick tests)")
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        rows = rows[:args.limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device)
    if args.adapter.lower() != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    prompts = [tokenizer.apply_chat_template(build_messages(r), tokenize=False,
               add_generation_prompt=True, enable_thinking=False) for r in rows]

    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    texts = [None] * len(rows)
    with torch.inference_mode():
        for s in range(0, len(order), args.batch_size):
            idx = order[s:s + args.batch_size]
            enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 eos_token_id=eos_id, pad_token_id=pad_id)
            new = out[:, enc["input_ids"].shape[1]:]
            for i, t in zip(idx, tokenizer.batch_decode(new, skip_special_tokens=True)):
                texts[i] = t
            print(f"{min(s + args.batch_size, len(order))}/{len(order)}", end="\r", file=sys.stderr)

    with open(args.output, "w", encoding="utf-8") as f:
        for r, t in zip(rows, texts):
            f.write(json.dumps({"id": r["id"], "calls": parse_calls(t)}, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(rows)} rows to {args.output}", file=sys.stderr)

if __name__ == "__main__":
    main()
