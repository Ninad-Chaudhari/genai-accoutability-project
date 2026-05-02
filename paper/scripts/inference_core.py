#!/usr/bin/env python3
"""Core inference utilities — load a HuggingFace model and do greedy generation
with per-token log-probabilities.

Used by scripts/generate.py. Standalone-runnable for smoke test via
    python3 inference_core.py --model meta-llama/Llama-3.1-8B-Instruct
"""
import argparse, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(model_id, dtype=torch.float16, device="cuda:0"):
    """Load tokenizer + model on one CUDA device (no HF device_map='auto')."""
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map={"": device})
    mdl.eval()
    print(f"[load] {model_id} ready in {time.time()-t0:.1f}s  |  dtype={dtype}  |  device={mdl.device}")
    return tok, mdl


def build_chat_prompt(tok, user_message, system_message=None):
    msgs = []
    if system_message:
        msgs.append({"role": "system", "content": system_message})
    msgs.append({"role": "user", "content": user_message})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _entropy_from_logits(logits_row):
    lp = F.log_softmax(logits_row, dim=-1)
    p = torch.exp(lp)
    return float(-(p * lp).sum().item())


@torch.no_grad()
def generate_with_logprobs(tok, mdl, prompt, max_new_tokens=40, seed=0):
    """Greedy generation, returns text + per-token [{token, token_id, prob, logprob, entropy}, ...]."""
    torch.manual_seed(seed)
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=4096).to(mdl.device)
    prompt_len = inputs["input_ids"].shape[1]
    out = mdl.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_dict_in_generate=True,
        output_scores=True,
        pad_token_id=tok.pad_token_id,
    )
    gen_ids = out.sequences[0, prompt_len:]
    text = tok.decode(gen_ids, skip_special_tokens=True)
    per_token = []
    for i, logits in enumerate(out.scores):
        if i >= len(gen_ids):
            break
        row = logits[0]
        lp = F.log_softmax(row, dim=-1)
        tid = int(gen_ids[i])
        per_token.append({
            "token": tok.decode(tid),
            "token_id": tid,
            "prob": float(torch.exp(lp[tid]).item()),
            "logprob": float(lp[tid].item()),
            "entropy": _entropy_from_logits(row),
        })
    return {"text": text, "per_token": per_token}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="What is the requirement for diversity jurisdiction?")
    args = ap.parse_args()
    tok, mdl = load(args.model)
    chat = build_chat_prompt(tok, args.prompt)
    gen = generate_with_logprobs(tok, mdl, chat, max_new_tokens=50)
    print(f"\nResponse: {gen['text']}")
    print(f"First 5 tokens:")
    for t in gen["per_token"][:5]:
        print(f"  {t['token']!r:<15} prob={t['prob']:.3f} ent={t['entropy']:.2f}")
