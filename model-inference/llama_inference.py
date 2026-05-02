#!/usr/bin/env python3
"""
Official Llama-3.1-8B-Instruct — clean inference entry point.

Two capabilities (both required by the project):

  1. GENERATE — produce text and return per-token logprobs for each *generated* token.
  2. SCORE    — teacher-force an existing text and return per-token logprobs
                 for each token given its left context. No generation happens.

Both paths use the same tokenizer and model weights.

Run this file directly for a smoke test:
  python3 llama_inference.py
"""
import argparse
import json
import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"


def load(model_id=MODEL_ID, dtype=torch.float16, device="cuda:0"):
    """Load tokenizer + model once. Returns (tokenizer, model).

    Forces the whole model onto one CUDA device instead of HF's device_map='auto'
    which can silently offload weights to CPU on unified-memory GPUs (GB10).
    """
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map={"": device})
    mdl.eval()
    print(f"[load] {model_id} ready in {time.time()-t0:.1f}s  |  dtype={dtype}  |  device={mdl.device}")
    return tok, mdl


def _entropy_from_logits(logits_row):
    """Shannon entropy over the full vocabulary at one position."""
    lp = F.log_softmax(logits_row, dim=-1)
    p = torch.exp(lp)
    return float(-(p * lp).sum().item())


def build_chat_prompt(tok, user_message, system_message=None):
    """Format a single-turn chat using the tokenizer's chat template."""
    msgs = []
    if system_message:
        msgs.append({"role": "system", "content": system_message})
    msgs.append({"role": "user", "content": user_message})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _find_prompt_boundary(full_ids, prompt_ids):
    """
    Find where the assistant response starts in the full-text token sequence.

    SentencePiece/BPE tokenizers (Mistral, Llama) can produce tokenize(A + B) !=
    tokenize(A) + tokenize(B) at the join point — the first token of B may get a
    different subword boundary. We robustly locate the split by walking forward
    and finding the longest prefix of full_ids that matches prompt_ids exactly.

    Returns the position in full_ids where the response begins.
    """
    # Longest common prefix
    max_match = min(len(full_ids), len(prompt_ids))
    boundary = 0
    for i in range(max_match):
        if full_ids[i] == prompt_ids[i]:
            boundary = i + 1
        else:
            break
    return boundary


# ─── Capability 1: GENERATE with per-token logprobs ──────────────────────────

@torch.no_grad()
def generate_with_logprobs(tok, mdl, prompt, max_new_tokens=128, seed=0):
    """
    Generate text greedily from `prompt`. Returns:
      {
        "text": "...",           # the generated continuation (no prompt echo)
        "per_token": [
          {"token": str, "token_id": int, "prob": float, "logprob": float, "entropy": float},
          ...
        ],
      }
    """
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


# ─── Capability 2: SCORE existing text (teacher forcing) ─────────────────────

@torch.no_grad()
def score_existing_text(tok, mdl, full_text, score_prompt=None):
    """
    Teacher-force the model on `full_text`. Returns per-token
    {token, token_id, prob, logprob, entropy} for every token whose left context
    includes the prompt (or from position 1 if no prompt is given).

    When `score_prompt` is provided, we robustly find the boundary by longest-
    common-prefix between the two tokenizations — fixes SentencePiece/BPE
    boundary drift where tokenize(A+B) != tokenize(A) + tokenize(B).
    """
    full_ids_t = tok(full_text, return_tensors="pt", truncation=True, max_length=4096)["input_ids"].to(mdl.device)
    full_ids = full_ids_t[0].tolist()
    seq_len = len(full_ids)

    if score_prompt is not None:
        prompt_ids = tok(score_prompt, return_tensors="pt", truncation=True, max_length=4096)["input_ids"][0].tolist()
        start = _find_prompt_boundary(full_ids, prompt_ids)
        # Warn if the boundary is imperfect — means tokenizer treats the concat
        # differently than the prompt alone. We report but still return scores.
        if start != len(prompt_ids):
            print(f"[score] tokenizer boundary drift: prompt_ids={len(prompt_ids)}  matched_prefix={start}")
    else:
        start = 1  # can't score position 0 — no left context

    out = mdl(full_ids_t)
    logits = out.logits[0]

    per_token = []
    for t in range(start, seq_len):
        row = logits[t - 1]
        lp = F.log_softmax(row, dim=-1)
        tid = full_ids[t]
        per_token.append({
            "token": tok.decode(tid),
            "token_id": tid,
            "prob": float(torch.exp(lp[tid]).item()),
            "logprob": float(lp[tid].item()),
            "entropy": _entropy_from_logits(row),
        })
    return {"text": full_text, "per_token": per_token, "start_idx": start, "seq_len": seq_len}


# ─── Smoke test ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--prompt", default="What is the requirement for diversity jurisdiction in federal court?")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    args = ap.parse_args()

    tok, mdl = load(args.model)

    print("\n" + "=" * 70)
    print("TEST 1 — Generate with logprobs")
    print("=" * 70)
    chat = build_chat_prompt(tok, args.prompt)
    gen = generate_with_logprobs(tok, mdl, chat, max_new_tokens=args.max_new_tokens)
    print(f"\nUser prompt: {args.prompt}")
    print(f"\nModel response:\n  {gen['text']}")
    print(f"\nFirst 8 generated tokens (of {len(gen['per_token'])}):")
    print(f"  {'token':<20} {'prob':>10} {'logprob':>10} {'entropy':>10}")
    for t in gen["per_token"][:8]:
        print(f"  {t['token']!r:<20} {t['prob']:>10.4f} {t['logprob']:>10.4f} {t['entropy']:>10.4f}")

    print("\n" + "=" * 70)
    print("TEST 2 — Score existing text (teacher forcing)")
    print("=" * 70)
    score_prompt = chat
    full_text = chat + gen["text"]
    scored = score_existing_text(tok, mdl, full_text, score_prompt=score_prompt)
    print(f"Scored {len(scored['per_token'])} tokens (tokens after the prompt).")
    print(f"First 8 scored tokens:")
    print(f"  {'token':<20} {'prob':>10} {'logprob':>10} {'entropy':>10}")
    for t in scored["per_token"][:8]:
        print(f"  {t['token']!r:<20} {t['prob']:>10.4f} {t['logprob']:>10.4f} {t['entropy']:>10.4f}")

    print("\n" + "=" * 70)
    print("SANITY CHECK — generate-prob vs teacher-force-prob agreement on first 8")
    print("=" * 70)
    for i in range(min(8, len(gen["per_token"]), len(scored["per_token"]))):
        a = gen["per_token"][i]; b = scored["per_token"][i]
        tag_id = "OK" if a["token_id"] == b["token_id"] else "ID-MISMATCH"
        tag_p = "OK" if abs(a["prob"] - b["prob"]) < 1e-2 else "DIFF"
        print(f"  [{i:>2}] gen={a['prob']:.4f}  score={b['prob']:.4f}  Δ={abs(a['prob']-b['prob']):.6f}  id={tag_id} prob={tag_p}")


if __name__ == "__main__":
    main()
