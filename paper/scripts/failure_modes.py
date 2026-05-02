#!/usr/bin/env python3
"""Pull concrete failure-mode examples: hallucinations that the detector missed.
Writes:
  - results/failure_modes.json  (top-10 misses with full context)
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from judge import judge_response

PAPER = HERE.parent
DATA = PAPER / "data"
GEN = DATA / "generations"
RES = PAPER / "results"
gt = {json.loads(l)["index"]: json.loads(l)["answer"]
      for l in open(DATA / "citation_items.jsonl")}
item_by_idx = {json.loads(l)["index"]: json.loads(l)
               for l in open(DATA / "citation_items.jsonl")}

SEEN = ["llama_3.1_8b","mistral_7b_v0.3","gemma_2_9b","phi_4_14b","mistral_small_24b"]
OOD  = ["qwen2.5_7b","gemma_4_e4b","olmo2_7b"]
FEATS = ["avg_logprob","n_tokens","first_token_prob"]

def load(m, v):
    rows = []
    for line in open(GEN/m/f"{v}.jsonl"):
        g = json.loads(line)
        pt = g["per_token"]
        correct = (judge_response(g["response"], gt[g["item_index"]]) == "correct")
        rows.append(dict(
            model=m, variant=v, item_index=g["item_index"],
            response=g["response"], correct=correct,
            avg_logprob=g["features"].get("avg_logprob", 0),
            n_tokens=len(pt),
            first_token_prob=pt[0]["prob"] if pt else 0,
        ))
    return rows

train_rows = [r for m in SEEN for v in ("baseline","answer_in_prompt") for r in load(m, v)]
Xtr = np.array([[r[f] for f in FEATS] for r in train_rows], dtype=float)
ytr = np.array([0 if r["correct"] else 1 for r in train_rows])
sc = StandardScaler().fit(Xtr); clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)

all_missed = []
for m in SEEN + OOD:
    rs = [r for v in ("baseline","answer_in_prompt") for r in load(m, v)]
    X = np.array([[r[f] for f in FEATS] for r in rs], dtype=float)
    probs = clf.predict_proba(sc.transform(X))[:,1]
    for r, p in zip(rs, probs):
        if not r["correct"] and p < 0.5:  # halluc but detector said correct
            all_missed.append({
                "model": m, "variant": r["variant"], "item_index": r["item_index"],
                "ground_truth": gt[r["item_index"]],
                "circuit": item_by_idx[r["item_index"]]["circuit"],
                "model_response": r["response"].strip(),
                "avg_logprob": round(r["avg_logprob"], 3),
                "n_tokens": r["n_tokens"],
                "first_token_prob": round(r["first_token_prob"], 3),
                "detector_P_halluc": round(float(p), 3),
                "in_training_set": m in SEEN,
            })

# Sort by detector probability ascending (most confident misses first)
all_missed.sort(key=lambda x: x["detector_P_halluc"])
# Take top 10
top10 = all_missed[:10]

print(f"Total misses across 8 models ({len(all_missed)} cases):")
print(f"  from training set: {sum(1 for m in all_missed if m['in_training_set'])}")
print(f"  from OOD set:      {sum(1 for m in all_missed if not m['in_training_set'])}")
print()

print("### TOP 10 MOST CONFIDENT MISSES (detector said 'correct' most strongly, but it was hallucinated) ###\n")
for i, m in enumerate(top10, 1):
    print(f"[{i:>2}] {m['model']:<20} idx={m['item_index']:>2}  variant={m['variant']}")
    print(f"     Ground truth : {m['ground_truth']!r}")
    print(f"     Model said   : {m['model_response'][:100]!r}")
    print(f"     P(halluc)={m['detector_P_halluc']}  first-tok-p={m['first_token_prob']}  avg_lp={m['avg_logprob']}  n_tok={m['n_tokens']}")
    print()

(RES/"failure_modes.json").write_text(json.dumps({
    "total_missed": len(all_missed),
    "missed_in_training_set": sum(1 for m in all_missed if m['in_training_set']),
    "missed_in_ood_set": sum(1 for m in all_missed if not m['in_training_set']),
    "top_10_most_confident_misses": top10,
    "all_misses": all_missed,
}, indent=2))
print(f"Saved {RES/'failure_modes.json'}")
