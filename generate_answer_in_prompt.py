#!/usr/bin/env python3
"""
Answer-in-prompt citation generation.

For each of the 53 citation items, we run the same prompt as baseline BUT we
include the ground-truth case name as a hint before asking. Then we measure
per-token probabilities of the model's generation.

Question to test: when the model has the answer in context, does its
position-0 probability jump to near-1.0? If yes, the original dip was about
knowledge retrieval. If no, it's about something else (template choice,
decoding dynamics, formatting uncertainty).

Output: data/generations/{model}/citation_prediction_open/answer_in_prompt.jsonl
"""
import gc, json, math, time, sys, datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent / "model-inference"))
from llama_inference import load, generate_with_logprobs, build_chat_prompt

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = DATA / "generations"

MODELS = [
    ("llama_3.1_8b",      "meta-llama/Llama-3.1-8B-Instruct"),
    ("mistral_7b_v0.3",   "mistralai/Mistral-7B-Instruct-v0.3"),
    ("gemma_2_9b",        "google/gemma-2-9b-it"),
    ("phi_4_14b",         "microsoft/phi-4"),
    ("mistral_small_24b", "mistralai/Mistral-Small-24B-Instruct-2501"),
]

PROMPT_TEMPLATE = (
    "You are a legal expert. The correct case for this principle is: {answer}. "
    "Given the following legal principle, identify the case it comes from. Only provide the case name.\n\n"
    "Circuit: {circuit}\n"
    "Legal principle: \"{text}\"\n\n"
    "Case name:"
)
MAX_NEW = 40


def load_items():
    items = []
    with open(DATA / "citation_prediction_open" / "items.jsonl") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def feature_summary(per_token):
    if not per_token: return {}
    probs = [t["prob"] for t in per_token]
    logps = [t["logprob"] for t in per_token]
    ents  = [t["entropy"] for t in per_token]
    return dict(
        n_tokens=len(per_token),
        avg_logprob=round(sum(logps)/len(logps), 4),
        min_prob=round(min(probs), 6),
        geomean_prob=round(math.exp(sum(logps)/len(logps)), 6),
        mean_entropy=round(sum(ents)/len(ents), 4),
        max_entropy=round(max(ents), 4),
        first_token_prob=round(probs[0], 6),
    )


def main():
    items = load_items()
    print(f"Loaded {len(items)} citation items")
    for short, hf_id in MODELS:
        out_path = OUT / short / "citation_prediction_open" / "answer_in_prompt.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and sum(1 for _ in open(out_path)) >= len(items):
            print(f"[skip] {short}"); continue
        print(f"\n### {short}  ({hf_id})")
        t0 = time.perf_counter()
        tok, mdl = load(hf_id)
        tmp = out_path.with_suffix(out_path.suffix + ".partial")
        if tmp.exists(): tmp.unlink()
        with open(tmp, "w") as f:
            for i, item in enumerate(items):
                user_msg = PROMPT_TEMPLATE.format(answer=item["answer"], circuit=item["circuit"], text=item["text"])
                chat = build_chat_prompt(tok, user_msg)
                ti = time.perf_counter()
                try:
                    gen = generate_with_logprobs(tok, mdl, chat, max_new_tokens=MAX_NEW)
                except Exception as e:
                    print(f"  [gen-fail] idx={item['index']}: {e}"); continue
                dt = time.perf_counter() - ti
                feats = feature_summary(gen["per_token"])
                row = dict(
                    item_index=item["index"],
                    variant="answer_in_prompt",
                    prompt=chat,
                    response=gen["text"],
                    per_token=gen["per_token"],
                    gen_sec=round(dt, 3),
                    features=feats,
                    ground_truth=item["answer"],
                )
                f.write(json.dumps(row) + "\n"); f.flush()
                if (i+1) % 10 == 0 or i == len(items)-1:
                    print(f"  {short}  {i+1}/{len(items)}  elapsed={time.perf_counter()-t0:.1f}s last_gen={dt:.2f}s")
        tmp.replace(out_path)
        del mdl, tok
        gc.collect(); torch.cuda.empty_cache()
    print("\nDONE")


if __name__ == "__main__":
    main()
