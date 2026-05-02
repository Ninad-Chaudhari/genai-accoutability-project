#!/usr/bin/env python3
"""
Run the llama_inference smoke test on every model in our shortlist.

For each model:
  - load time
  - generation time + tokens/sec
  - teacher-force scoring time
  - first 8 generated tokens (prob/logprob/entropy)
  - first 8 scored tokens (same positions)
  - max |prob_gen - prob_score| over the first 8
  - sanity flags: vocab size, max entropy expected vs observed

Frees GPU memory between models.
"""
import gc, time, json, sys
import torch
sys.path.insert(0, ".")
from llama_inference import load, generate_with_logprobs, score_existing_text, build_chat_prompt

MODELS = [
    ("llama_3.1_8b",        "meta-llama/Llama-3.1-8B-Instruct",           "Meta"),
    ("mistral_7b_v0.3",     "mistralai/Mistral-7B-Instruct-v0.3",         "Mistral"),
    ("gemma_2_9b",          "google/gemma-2-9b-it",                        "Google"),
    ("phi_4_14b",           "microsoft/phi-4",                             "Microsoft"),
    ("mistral_small_24b",   "mistralai/Mistral-Small-24B-Instruct-2501",  "Mistral"),
]

PROMPT = "What is the requirement for diversity jurisdiction in federal court?"
MAX_NEW = 80

results = []

for short, hf_id, family in MODELS:
    print("\n" + "#" * 80)
    print(f"# {short}  ({hf_id})  family={family}")
    print("#" * 80)
    row = {"short": short, "hf_id": hf_id, "family": family}

    # LOAD
    t0 = time.perf_counter()
    try:
        tok, mdl = load(hf_id)
    except Exception as e:
        print(f"[load-fail] {e}")
        row["error"] = f"load failed: {e}"
        results.append(row); continue
    row["load_sec"] = round(time.perf_counter() - t0, 2)
    row["vocab_size"] = tok.vocab_size
    row["model_dtype"] = str(mdl.dtype)

    chat = build_chat_prompt(tok, PROMPT)

    # GENERATE
    t0 = time.perf_counter()
    try:
        gen = generate_with_logprobs(tok, mdl, chat, max_new_tokens=MAX_NEW)
    except Exception as e:
        print(f"[gen-fail] {e}")
        row["error"] = f"gen failed: {e}"
        results.append(row)
        del mdl, tok; gc.collect(); torch.cuda.empty_cache(); continue
    dt_gen = time.perf_counter() - t0
    n_gen = len(gen["per_token"])
    row["gen_sec"] = round(dt_gen, 2)
    row["gen_tokens"] = n_gen
    row["gen_tok_per_s"] = round(n_gen/dt_gen, 1) if dt_gen > 0 else 0
    row["gen_text_head"] = gen["text"][:200].replace("\n", " ")

    # Print first 8 generated tokens
    print(f"\n[GENERATE] {dt_gen:.2f}s  |  {n_gen} tokens  |  {row['gen_tok_per_s']} tok/s")
    print(f"  response preview: {gen['text'][:150].strip()!r}")
    print(f"  first 8 tokens  token               prob      logprob     entropy")
    for t in gen["per_token"][:8]:
        print(f"    {t['token']!r:<20} {t['prob']:>9.4f} {t['logprob']:>10.4f} {t['entropy']:>10.4f}")

    # SCORE (teacher-force)
    full_text = chat + gen["text"]
    t0 = time.perf_counter()
    try:
        scored = score_existing_text(tok, mdl, full_text, score_prompt=chat)
    except Exception as e:
        print(f"[score-fail] {e}")
        row["error"] = f"score failed: {e}"
    else:
        dt_sc = time.perf_counter() - t0
        n_sc = len(scored["per_token"])
        row["score_sec"] = round(dt_sc, 2)
        row["score_tokens"] = n_sc
        row["score_tok_per_s"] = round(n_sc/dt_sc, 1) if dt_sc > 0 else 0
        print(f"\n[SCORE] {dt_sc:.2f}s  |  {n_sc} tokens  |  {row['score_tok_per_s']} tok/s")
        print(f"  first 8 tokens  token               prob      logprob     entropy")
        for t in scored["per_token"][:8]:
            print(f"    {t['token']!r:<20} {t['prob']:>9.4f} {t['logprob']:>10.4f} {t['entropy']:>10.4f}")

        # CONSISTENCY
        k = min(8, n_gen, n_sc)
        deltas_prob = [abs(gen["per_token"][i]["prob"] - scored["per_token"][i]["prob"]) for i in range(k)]
        deltas_logp = [abs(gen["per_token"][i]["logprob"] - scored["per_token"][i]["logprob"]) for i in range(k)]
        id_mismatches = sum(1 for i in range(k) if gen["per_token"][i]["token_id"] != scored["per_token"][i]["token_id"])
        row["consistency_max_dprob_first8"] = round(max(deltas_prob), 6)
        row["consistency_max_dlogp_first8"] = round(max(deltas_logp), 6)
        row["consistency_tokenid_mismatches_first8"] = id_mismatches

        print(f"\n[CONSISTENCY first 8]")
        print(f"  token-id mismatches (gen vs score): {id_mismatches}")
        print(f"  max |Δ prob|    : {max(deltas_prob):.6f}")
        print(f"  max |Δ logprob| : {max(deltas_logp):.6f}")

        # Scale sanity
        all_entropies_gen = [t["entropy"] for t in gen["per_token"]]
        import math
        max_ent_theory = math.log(tok.vocab_size)
        obs_max_ent = max(all_entropies_gen) if all_entropies_gen else 0.0
        row["vocab_log"] = round(max_ent_theory, 3)
        row["obs_max_entropy"] = round(obs_max_ent, 3)
        in_bounds = obs_max_ent <= max_ent_theory * 1.02
        print(f"\n[SCALE CHECK]")
        print(f"  vocab={tok.vocab_size}  log(vocab)={max_ent_theory:.3f}  observed max entropy={obs_max_ent:.3f}  {'OK' if in_bounds else 'OUT-OF-RANGE'}")

    # unload
    del mdl, tok, gen
    if "scored" in dir(): del scored
    gc.collect(); torch.cuda.empty_cache()
    results.append(row)

# summary
print("\n" + "=" * 110)
print(f"{'model':<22} {'family':<11} {'load(s)':>8} {'gen(s)':>7} {'gen tps':>8} {'score(s)':>9} {'score tps':>10} {'dprob@8':>9} {'ID mism':>8}")
print("-" * 110)
for r in results:
    print(f"{r.get('short','?'):<22} {r.get('family','?'):<11} "
          f"{r.get('load_sec',0):>8} {r.get('gen_sec',0):>7} {r.get('gen_tok_per_s',0):>8} "
          f"{r.get('score_sec',0):>9} {r.get('score_tok_per_s',0):>10} "
          f"{r.get('consistency_max_dprob_first8',0):>9} {r.get('consistency_tokenid_mismatches_first8',0):>8}")

with open("smoke_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nWrote smoke_results.json")
