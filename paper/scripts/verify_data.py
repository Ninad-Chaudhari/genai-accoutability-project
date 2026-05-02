#!/usr/bin/env python3
"""Verify counts and per-model accuracy. Uses judge.py for correctness."""
import json, sys
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from judge import judge_response

PAPER = HERE.parent
DATA = PAPER / "data"
GEN = DATA / "generations"

items = [json.loads(l) for l in open(DATA / "citation_items.jsonl")]
gt = {it["index"]: it["answer"] for it in items}

print(f"[1] Dataset size: {len(items)}  (expected 53)")
circuits = Counter(it["circuit"] for it in items)
print(f"[2] Circuits ({len(circuits)}): {dict(circuits.most_common())}")

SEEN = ["llama_3.1_8b","mistral_7b_v0.3","gemma_2_9b","phi_4_14b","mistral_small_24b"]
OOD  = ["qwen2.5_7b","gemma_4_e4b","olmo2_7b"]
ALL_M = SEEN + OOD

def load_all(models):
    rows = []
    for m in models:
        for v in ("baseline","answer_in_prompt"):
            for line in open(GEN/m/f"{v}.jsonl"):
                g = json.loads(line)
                judg = judge_response(g["response"], gt[g["item_index"]])
                rows.append(dict(model=m, variant=v, correct=(judg=="correct"),
                                 n_tokens=len(g.get("per_token", []))))
    return rows

print(f"\n[3] Per-model accuracy:")
for m in ALL_M:
    rs = load_all([m])
    bl = [r for r in rs if r["variant"]=="baseline"]
    ap = [r for r in rs if r["variant"]=="answer_in_prompt"]
    bc = sum(1 for r in bl if r["correct"]); ac = sum(1 for r in ap if r["correct"])
    print(f"    {m:<22} baseline={bc}/{len(bl)} ({bc/len(bl)*100:.1f}%)  aip={ac}/{len(ap)} ({ac/len(ap)*100:.1f}%)")

seen_rows = load_all(SEEN); ood_rows = load_all(OOD)
print(f"\n[4] Totals: seen={len(seen_rows)}  unseen={len(ood_rows)}  total={len(seen_rows)+len(ood_rows)}")
print(f"    Seen halluc%:  {sum(1 for r in seen_rows if not r['correct'])/len(seen_rows)*100:.1f}%")
print(f"    Unseen halluc%: {sum(1 for r in ood_rows if not r['correct'])/len(ood_rows)*100:.1f}%")
