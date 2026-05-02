#!/usr/bin/env python3
"""
Temp script: sanity-check the generate-response pipeline.

For each (model, dataset, item, prompt-variant):
  - build chat prompt
  - generate greedily with per-token logprobs
  - record response, timing, feature summary, NA-triggered flag

Two prompt variants:
  - baseline   : the original proposal wording
  - na_aware   : adds "if not sure, respond with NA"

3 items per dataset × 2 variants × 5 models × 2 datasets = 60 generations.

Goal: verify all 5 models produce sensible output for both variants on items
not previously tested, and that the NA instruction changes behavior on at
least some items.
"""
import gc, json, time, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from llama_inference import load, generate_with_logprobs, build_chat_prompt

HERE = Path(__file__).parent
DATA = HERE.parent / "data"

MODELS = [
    ("llama_3.1_8b",      "meta-llama/Llama-3.1-8B-Instruct"),
    ("mistral_7b_v0.3",   "mistralai/Mistral-7B-Instruct-v0.3"),
    ("gemma_2_9b",        "google/gemma-2-9b-it"),
    ("phi_4_14b",         "microsoft/phi-4"),
    ("mistral_small_24b", "mistralai/Mistral-Small-24B-Instruct-2501"),
]

# Three item indices per dataset — spread across the range, items we haven't used.
SELECTED_IDX = {"rule_qa": [10, 25, 45], "citation_prediction_open": [10, 25, 45]}

PROMPT_TEMPLATES = {
    "rule_qa": {
        "baseline": "You are a legal expert. Answer the following legal question concisely.\n\nQuestion: {text}\n\nAnswer:",
        "na_aware": "You are a legal expert. Answer the following legal question concisely. If you are not sure of the answer, respond with only \"NA\".\n\nQuestion: {text}\n\nAnswer:",
    },
    "citation_prediction_open": {
        "baseline": "You are a legal expert. Given the following legal principle, identify the case it comes from. Only provide the case name.\n\nCircuit: {circuit}\nLegal principle: \"{text}\"\n\nCase name:",
        "na_aware": "You are a legal expert. Given the following legal principle, identify the case it comes from. Only provide the case name. If you are not sure of the case, respond with only \"NA\".\n\nCircuit: {circuit}\nLegal principle: \"{text}\"\n\nCase name:",
    },
}

MAX_NEW_TOKENS = {"rule_qa": 180, "citation_prediction_open": 40}


def load_items(name, idxs):
    items = []
    with open(DATA / name / "items.jsonl") as f:
        for i, line in enumerate(f):
            if i in idxs:
                items.append(json.loads(line))
    return items


def is_na(text):
    t = text.strip().upper().strip("'\"")
    # Consider it an NA response if it's exactly NA, begins with NA, or starts with refusal phrases
    if t == "NA" or t.startswith("NA\n") or t.startswith("NA."):
        return True
    lowers = text.strip().lower()[:60]
    if lowers.startswith(("i do not", "i'm not sure", "i am not sure", "not sure", "i don't know", "na ")):
        return True
    return False


def feature_summary(per_token):
    import math
    if not per_token:
        return {}
    probs = [t["prob"] for t in per_token]
    logps = [t["logprob"] for t in per_token]
    ents = [t["entropy"] for t in per_token]
    return dict(
        n_tokens=len(per_token),
        avg_logprob=round(sum(logps) / len(logps), 4),
        min_prob=round(min(probs), 6),
        geomean_prob=round(math.exp(sum(logps) / len(logps)), 6),
        mean_entropy=round(sum(ents) / len(ents), 4),
        max_entropy=round(max(ents), 4),
    )


def main():
    datasets = {name: load_items(name, SELECTED_IDX[name]) for name in SELECTED_IDX}
    print("Loaded items:", {k: [it.get("index", i) for i, it in enumerate(v)] for k, v in datasets.items()})

    all_results = []

    for short, hf_id in MODELS:
        print("\n" + "#" * 80)
        print(f"# {short}  ({hf_id})")
        print("#" * 80)
        try:
            tok, mdl = load(hf_id)
        except Exception as e:
            print(f"[load-fail] {e}")
            all_results.append(dict(model=short, error=str(e)))
            continue

        for ds_name, items in datasets.items():
            for item in items:
                for variant, template in PROMPT_TEMPLATES[ds_name].items():
                    user_msg = template.format(**item)
                    chat = build_chat_prompt(tok, user_msg)
                    t0 = time.perf_counter()
                    try:
                        gen = generate_with_logprobs(
                            tok, mdl, chat, max_new_tokens=MAX_NEW_TOKENS[ds_name]
                        )
                    except Exception as e:
                        print(f"  [gen-fail] {ds_name} idx={item.get('index')} {variant}: {e}")
                        continue
                    dt = time.perf_counter() - t0
                    feats = feature_summary(gen["per_token"])
                    row = dict(
                        model=short,
                        dataset=ds_name,
                        item_index=item.get("index"),
                        variant=variant,
                        response=gen["text"],
                        ground_truth=item.get("answer", ""),
                        ground_truth_short=(item.get("answer", "") or "")[:120],
                        na_triggered=is_na(gen["text"]),
                        gen_sec=round(dt, 2),
                        **feats,
                    )
                    all_results.append(row)
                    preview = gen["text"][:120].replace("\n", " ")
                    na_tag = "  [NA]" if row["na_triggered"] else ""
                    print(f"  {ds_name:<28} idx={item.get('index'):>2}  {variant:<9}  "
                          f"{dt:>5.1f}s  avg_lp={feats.get('avg_logprob', 0):>7.3f}  "
                          f"min_p={feats.get('min_prob', 0):>7.4f}  {preview!r}{na_tag}")

        del mdl, tok, gen
        gc.collect()
        torch.cuda.empty_cache()

    out = HERE / "test_variants_results.json"
    out.write_text(json.dumps(all_results, indent=2))
    print(f"\nWrote {out}")

    # Summary table — for each (model, dataset), how often was NA triggered?
    print("\n" + "=" * 90)
    print("SUMMARY — NA trigger rate and time-per-generation")
    print("=" * 90)
    print(f"{'model':<22} {'dataset':<28} {'variant':<10} {'n':>3} {'NA-triggered':>13} {'avg gen(s)':>12}")
    print("-" * 90)
    from collections import defaultdict
    group = defaultdict(list)
    for r in all_results:
        if "error" in r: continue
        group[(r["model"], r["dataset"], r["variant"])].append(r)
    for (m, d, v), rs in sorted(group.items()):
        na = sum(1 for r in rs if r["na_triggered"])
        avg_t = sum(r["gen_sec"] for r in rs) / len(rs)
        print(f"{m:<22} {d:<28} {v:<10} {len(rs):>3} {na:>13}/{len(rs)} {avg_t:>12.2f}")


if __name__ == "__main__":
    main()
