#!/usr/bin/env python3
"""
Judge correctness of each generated response against ground truth.

For every file data/generations/{model}/{dataset}/{variant}.jsonl we produce:
  data/judgements/{model}/{dataset}/{variant}.jsonl

Each line:
  {item_index, response, ground_truth, na_triggered,
   judgement: "correct" | "hallucinated" | "abstain",
   match_score: float,   # semantic sim for rule_qa; 1.0/0.0 for citation
   match_method: "semantic_similarity" | "string_match"}

Rules
-----
rule_qa (paragraph answers):
  - Use sentence-transformers all-MiniLM-L6-v2 cosine similarity.
  - threshold = 0.55  (from the earlier pilot; "communicates the same content")
  - correct        if sim >= 0.55 and not NA
  - abstain        if NA
  - hallucinated   otherwise

citation_prediction_open (short case names):
  - Normalize: lowercase, strip markdown, strip punctuation keeping 'v', collapse whitespace.
  - correct        if ground-truth case name appears as substring of normalized response.
  - Abstain / hallucinated as above.
  - match_score = 1.0 for match, 0.0 for no match, Jaccard token overlap as tie-breaker in logs.

Assumptions
-----------
- Operates on whatever files exist in data/generations/. Safe to re-run.
- Writes an additional summary table at data/judgements/summary.json.
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).parent
GEN = ROOT / "data" / "generations"
DATA = ROOT / "data"
OUT = ROOT / "data" / "judgements"
OUT.mkdir(parents=True, exist_ok=True)

RULE_QA_SIM_THRESHOLD = 0.55


# ─── Ground truth lookup ──────────────────────────────────────────────────

def load_ground_truth():
    gt = {}
    for ds in ("rule_qa", "citation_prediction_open"):
        with open(DATA / ds / "items.jsonl") as f:
            for line in f:
                it = json.loads(line)
                gt[(ds, it["index"])] = it["answer"]
    return gt


# ─── rule_qa judge (semantic similarity) ──────────────────────────────────

_sim_model = None
def get_sim_model():
    global _sim_model
    if _sim_model is None:
        from sentence_transformers import SentenceTransformer
        _sim_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    return _sim_model

def judge_rule_qa(response, ground_truth, na_triggered):
    if na_triggered:
        return "abstain", 0.0, "semantic_similarity"
    from sentence_transformers import util as st_util
    sim_model = get_sim_model()
    response = (response or "").strip()[:1500]
    ground_truth = (ground_truth or "").strip()[:1500]
    if not response or not ground_truth:
        return "hallucinated", 0.0, "semantic_similarity"
    emb = sim_model.encode([response, ground_truth], convert_to_tensor=True, show_progress_bar=False)
    sim = float(st_util.cos_sim(emb[0], emb[1]).item())
    judgement = "correct" if sim >= RULE_QA_SIM_THRESHOLD else "hallucinated"
    return judgement, round(sim, 4), "semantic_similarity"


# ─── citation judge (string match after normalization) ────────────────────

_punct_re = re.compile(r"[^\w\s.]")
_ws_re = re.compile(r"\s+")
def _normalize_case(s):
    s = (s or "").lower()
    s = s.replace("*", "")            # markdown bold
    s = s.replace("§", "")
    s = re.sub(r"\bv\.\s*", "v. ", s)  # normalize "v." spacing
    s = _punct_re.sub(" ", s)
    s = _ws_re.sub(" ", s).strip()
    # Trim trailing "v." residue from possessive / comma separation
    return s

def judge_citation(response, ground_truth, na_triggered):
    if na_triggered:
        return "abstain", 0.0, "string_match"
    r = _normalize_case(response)
    # Trim stuff after first newline or parenthesis in the response (citation pincite etc.)
    r_head = r.split("\n")[0].strip()
    g = _normalize_case(ground_truth.rstrip(",."))
    if not r_head or not g:
        return "hallucinated", 0.0, "string_match"
    matched = g in r_head or r_head.startswith(g)
    # Secondary: token-overlap Jaccard for diagnostic
    rt = set(r_head.split())
    gt = set(g.split())
    jacc = (len(rt & gt) / len(rt | gt)) if (rt | gt) else 0.0
    judgement = "correct" if matched else "hallucinated"
    return judgement, round(float(matched), 4) if matched else round(jacc, 4), "string_match"


# ─── Main ─────────────────────────────────────────────────────────────────

def main():
    gt = load_ground_truth()
    summary = {}
    for model_dir in sorted(GEN.iterdir()):
        if not model_dir.is_dir(): continue
        for ds_dir in sorted(model_dir.iterdir()):
            if not ds_dir.is_dir(): continue
            for gen_path in sorted(ds_dir.glob("*.jsonl")):
                ds_name = ds_dir.name
                variant = gen_path.stem
                out_path = OUT / model_dir.name / ds_dir.name / f"{variant}.jsonl"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                judgements = []
                with open(gen_path) as f:
                    for line in f:
                        r = json.loads(line)
                        idx = r["item_index"]
                        truth = gt.get((ds_name, idx), "")
                        na = r.get("na_triggered", False)
                        if ds_name == "rule_qa":
                            j, score, method = judge_rule_qa(r["response"], truth, na)
                        else:
                            j, score, method = judge_citation(r["response"], truth, na)
                        judgements.append(dict(
                            item_index=idx,
                            response=r["response"],
                            ground_truth=truth,
                            na_triggered=na,
                            judgement=j,
                            match_score=score,
                            match_method=method,
                        ))
                with open(out_path, "w") as f:
                    for row in judgements:
                        f.write(json.dumps(row) + "\n")

                # Tally
                from collections import Counter
                c = Counter(row["judgement"] for row in judgements)
                n = len(judgements)
                key = f"{model_dir.name}/{ds_dir.name}/{variant}"
                summary[key] = dict(
                    n=n,
                    correct=c["correct"],
                    hallucinated=c["hallucinated"],
                    abstain=c["abstain"],
                    correct_pct=round(c["correct"]/n*100, 1),
                    hallucinated_pct=round(c["hallucinated"]/n*100, 1),
                    abstain_pct=round(c["abstain"]/n*100, 1),
                )
                print(f"  [{key}]  n={n}  correct={c['correct']}  halluc={c['hallucinated']}  abstain={c['abstain']}")

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # Pretty table
    print("\n" + "=" * 100)
    print(f"{'key':<60} {'n':>4} {'correct%':>9} {'halluc%':>9} {'abstain%':>10}")
    print("-" * 100)
    for k, s in sorted(summary.items()):
        print(f"{k:<60} {s['n']:>4} {s['correct_pct']:>9.1f} {s['hallucinated_pct']:>9.1f} {s['abstain_pct']:>10.1f}")


if __name__ == "__main__":
    main()
