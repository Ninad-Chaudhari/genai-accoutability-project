#!/usr/bin/env python3
"""
Full generation run.

Produces: data/generations/{model}/{dataset}/{variant}.jsonl
Each line: {item_index, variant, prompt, response, per_token, n_tokens, gen_sec, na_triggered, features}

Resume-safe: if a jsonl file already exists with >= n_items lines, that
(model, dataset, variant) tuple is skipped.
"""
import gc, json, time, sys, math, datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent / "model-inference"))
from llama_inference import load, generate_with_logprobs, build_chat_prompt

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = DATA / "generations"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("llama_3.1_8b",      "meta-llama/Llama-3.1-8B-Instruct"),
    ("mistral_7b_v0.3",   "mistralai/Mistral-7B-Instruct-v0.3"),
    ("gemma_2_9b",        "google/gemma-2-9b-it"),
    ("phi_4_14b",         "microsoft/phi-4"),
    ("mistral_small_24b", "mistralai/Mistral-Small-24B-Instruct-2501"),
]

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

MAX_NEW_TOKENS = {"rule_qa": 256, "citation_prediction_open": 40}


def load_items(ds_name):
    items = []
    with open(DATA / ds_name / "items.jsonl") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def is_na(text):
    t = text.strip().upper().strip("'\"")
    if t == "NA" or t.startswith("NA\n") or t.startswith("NA.") or t.startswith("NA "):
        return True
    lowers = text.strip().lower()[:60]
    if lowers.startswith(("i do not", "i'm not sure", "i am not sure", "not sure", "i don't know")):
        return True
    return False


def feature_summary(per_token):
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


def file_complete(path: Path, n_expected: int) -> bool:
    if not path.exists(): return False
    n = sum(1 for _ in open(path))
    return n >= n_expected


def run_one(tok, mdl, model_short, ds_name, variant, items, out_path):
    tmpl = PROMPT_TEMPLATES[ds_name][variant]
    mnt = MAX_NEW_TOKENS[ds_name]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".partial")
    if tmp.exists(): tmp.unlink()
    t_start = time.perf_counter()
    with open(tmp, "w") as f:
        for i, item in enumerate(items):
            user_msg = tmpl.format(**item)
            chat = build_chat_prompt(tok, user_msg)
            t0 = time.perf_counter()
            try:
                gen = generate_with_logprobs(tok, mdl, chat, max_new_tokens=mnt)
            except Exception as e:
                print(f"  [gen-fail] {model_short}/{ds_name}/{variant} idx={item.get('index')}: {e}")
                continue
            dt = time.perf_counter() - t0
            feats = feature_summary(gen["per_token"])
            row = dict(
                item_index=item.get("index"),
                variant=variant,
                prompt=chat,
                response=gen["text"],
                per_token=gen["per_token"],
                gen_sec=round(dt, 3),
                na_triggered=is_na(gen["text"]),
                features=feats,
            )
            f.write(json.dumps(row) + "\n")
            f.flush()
            if (i + 1) % 10 == 0 or i == len(items) - 1:
                elapsed = time.perf_counter() - t_start
                print(f"  {model_short}/{ds_name}/{variant:<9}  {i+1:>3}/{len(items)}  elapsed={elapsed:6.1f}s  last_gen={dt:5.2f}s")
    tmp.replace(out_path)
    return time.perf_counter() - t_start


def main():
    global_start = time.perf_counter()
    manifest_rows = []
    datasets = {ds: load_items(ds) for ds in PROMPT_TEMPLATES}

    for short, hf_id in MODELS:
        print("\n" + "#" * 80)
        print(f"# {short}  ({hf_id})")
        print("#" * 80)

        # Are all outputs for this model already complete?
        model_pending = []
        for ds_name, items in datasets.items():
            for variant in PROMPT_TEMPLATES[ds_name]:
                out_path = OUT / short / ds_name / f"{variant}.jsonl"
                if file_complete(out_path, len(items)):
                    print(f"  [skip] {out_path} already has {len(items)} rows")
                else:
                    model_pending.append((ds_name, variant, items, out_path))

        if not model_pending:
            print(f"  [skip] all outputs present for {short}")
            continue

        t_load0 = time.perf_counter()
        try:
            tok, mdl = load(hf_id)
        except Exception as e:
            print(f"  [load-fail] {e}")
            manifest_rows.append(dict(model=short, error=str(e)))
            continue
        load_sec = time.perf_counter() - t_load0

        totals = dict(model=short, hf_id=hf_id, load_sec=round(load_sec, 2), runs=[])

        for ds_name, variant, items, out_path in model_pending:
            print(f"\n[run] {short} / {ds_name} / {variant}  ({len(items)} items)")
            elapsed = run_one(tok, mdl, short, ds_name, variant, items, out_path)
            totals["runs"].append(dict(dataset=ds_name, variant=variant, n=len(items), sec=round(elapsed, 2)))

        # save manifest
        manifest_path = OUT / short / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        totals["finished_at"] = datetime.datetime.utcnow().isoformat() + "Z"
        manifest_path.write_text(json.dumps(totals, indent=2))
        manifest_rows.append(totals)

        del mdl, tok
        gc.collect(); torch.cuda.empty_cache()

    print("\n" + "=" * 80)
    print(f"ALL DONE in {time.perf_counter()-global_start:.1f}s")
    print("=" * 80)
    for r in manifest_rows:
        if "error" in r:
            print(f"  {r['model']:<22}  ERROR: {r['error']}")
            continue
        total = sum(x["sec"] for x in r["runs"])
        print(f"  {r['model']:<22}  load={r['load_sec']:>5.1f}s  total_gen={total:>7.1f}s  runs={len(r['runs'])}")


if __name__ == "__main__":
    main()
