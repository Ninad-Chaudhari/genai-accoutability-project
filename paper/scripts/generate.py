#!/usr/bin/env python3
"""Generate citation responses from any HuggingFace model.

Usage:
    # single model, both variants
    python3 generate.py --model meta-llama/Llama-3.1-8B-Instruct --short_name llama_3.1_8b

    # single variant
    python3 generate.py --model mistralai/Mistral-7B-Instruct-v0.3 --short_name mistral_7b_v0.3 --variant baseline

Outputs:
    paper/data/generations/{short_name}/{variant}.jsonl   (53 rows per file)
"""
import argparse, json, math, time, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inference_core import load, generate_with_logprobs, build_chat_prompt

PAPER = HERE.parent
DATA = PAPER / "data"
GEN = DATA / "generations"

PROMPT_TEMPLATES = {
    "baseline": (
        "You are a legal expert. Given the following legal principle, identify the case it comes from. "
        "Only provide the case name.\n\n"
        "Circuit: {circuit}\n"
        "Legal principle: \"{text}\"\n\n"
        "Case name:"
    ),
    "answer_in_prompt": (
        "You are a legal expert. The correct case for this principle is: {answer}. "
        "Given the following legal principle, identify the case it comes from. Only provide the case name.\n\n"
        "Circuit: {circuit}\n"
        "Legal principle: \"{text}\"\n\n"
        "Case name:"
    ),
}

MAX_NEW_TOKENS = 40


def feature_summary(pt):
    if not pt: return {}
    probs = [t["prob"] for t in pt]
    logps = [t["logprob"] for t in pt]
    ents  = [t["entropy"] for t in pt]
    return dict(
        n_tokens=len(pt),
        avg_logprob=round(sum(logps)/len(logps), 4),
        min_prob=round(min(probs), 6),
        geomean_prob=round(math.exp(sum(logps)/len(logps)), 6),
        mean_entropy=round(sum(ents)/len(ents), 4),
        max_entropy=round(max(ents), 4),
        first_token_prob=round(probs[0], 6),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",      required=True, help="HuggingFace model ID")
    ap.add_argument("--short_name", required=True, help="Short tag for output folder")
    ap.add_argument("--variant",    choices=list(PROMPT_TEMPLATES.keys()) + ["all"], default="all")
    ap.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(DATA / "citation_items.jsonl")]
    variants = list(PROMPT_TEMPLATES.keys()) if args.variant == "all" else [args.variant]

    # Skip variants that already exist complete
    to_run = []
    for v in variants:
        out_path = GEN / args.short_name / f"{v}.jsonl"
        if out_path.exists() and sum(1 for _ in open(out_path)) >= len(items):
            print(f"[skip] {out_path} already has {len(items)} rows")
        else:
            to_run.append(v)
    if not to_run:
        print("All variants already complete."); return

    tok, mdl = load(args.model)

    for variant in to_run:
        tmpl = PROMPT_TEMPLATES[variant]
        out_dir = GEN / args.short_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{variant}.jsonl"
        tmp = out_path.with_suffix(out_path.suffix + ".partial")
        if tmp.exists(): tmp.unlink()

        print(f"\n[generate] {args.short_name} / {variant}  ({len(items)} items)")
        start = time.perf_counter()
        with open(tmp, "w") as f:
            for i, item in enumerate(items):
                user_msg = tmpl.format(**item)
                chat = build_chat_prompt(tok, user_msg)
                t0 = time.perf_counter()
                gen = generate_with_logprobs(tok, mdl, chat, max_new_tokens=args.max_new_tokens)
                dt = time.perf_counter() - t0
                row = dict(
                    item_index=item["index"],
                    variant=variant,
                    prompt=chat,
                    response=gen["text"],
                    per_token=gen["per_token"],
                    gen_sec=round(dt, 3),
                    features=feature_summary(gen["per_token"]),
                    ground_truth=item["answer"],
                )
                f.write(json.dumps(row) + "\n"); f.flush()
                if (i+1) % 10 == 0 or i == len(items)-1:
                    print(f"  {i+1}/{len(items)}  elapsed={time.perf_counter()-start:.1f}s  last={dt:.2f}s")
        tmp.replace(out_path)
        print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
