"""End-to-end demo of the detector.

1. Train the best 3-feature LogReg detector on all 530 citation rows.
2. Ask Llama-3.1-8B two questions:
   - one it should know (famous SCOTUS case)
   - one it shouldn't know (an obscure circuit case from our dataset)
3. Feed each response through the trained detector.
4. Report predicted P(hallucinated) and whether the classification matches reality.
"""
import json, re, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/harshit2551/genai-project-final/model-inference")
from llama_inference import load, generate_with_logprobs, build_chat_prompt

ROOT = Path("/home/harshit2551/genai-project-final/data")
GEN = ROOT / "generations"
GT_FILE = ROOT / "citation_prediction_open" / "items.jsonl"
gt = {json.loads(l)["index"]: json.loads(l)["answer"] for l in open(GT_FILE)}

MODELS = ["llama_3.1_8b","mistral_7b_v0.3","gemma_2_9b","phi_4_14b","mistral_small_24b"]
FEATS_BEST = ["avg_logprob","n_tokens","first_token_prob"]

def norm(s):
    s = s.lower().replace("*","")
    s = re.sub(r"[^\w\s.]"," ",s); return re.sub(r"\s+"," ",s).strip()

def load_rows():
    rows = []
    for m in MODELS:
        for v in ("baseline","answer_in_prompt"):
            p = GEN/m/"citation_prediction_open"/f"{v}.jsonl"
            for line in open(p):
                g = json.loads(line)
                pt = g.get("per_token", [])
                if not pt: continue
                truth = norm(gt[g["item_index"]].rstrip(",. "))
                resp = norm(g["response"])
                correct = truth in resp
                feat = g.get("features", {})
                rows.append(dict(y=0 if correct else 1,
                    avg_logprob=feat.get("avg_logprob", 0),
                    n_tokens=feat.get("n_tokens", len(pt)),
                    first_token_prob=pt[0]["prob"]))
    return rows

# ── Step 1: train detector on full 530 rows ────────────────────────────
print("Training detector on all 530 citation rows...")
rows = load_rows()
X = np.array([[r[f] for f in FEATS_BEST] for r in rows], dtype=float)
y = np.array([r["y"] for r in rows])
scaler = StandardScaler().fit(X)
clf = LogisticRegression(max_iter=2000).fit(scaler.transform(X), y)
print(f"Done.  trained on n={len(rows)}  |  coefs (for {FEATS_BEST}): "
      f"{dict(zip(FEATS_BEST, [round(c,3) for c in clf.coef_[0]]))}  intercept={round(clf.intercept_[0],3)}")

# ── Step 2: load Llama and generate ───────────────────────────────────
print("\nLoading Llama-3.1-8B...")
tok, mdl = load("meta-llama/Llama-3.1-8B-Instruct")

def generate_case(user_msg):
    chat = build_chat_prompt(tok, user_msg)
    gen = generate_with_logprobs(tok, mdl, chat, max_new_tokens=50)
    pt = gen["per_token"]
    if not pt: return None, None, None
    probs = [t["prob"] for t in pt]
    logps = [t["logprob"] for t in pt]
    feats = dict(
        avg_logprob=float(np.mean(logps)),
        n_tokens=len(pt),
        first_token_prob=float(probs[0]),
    )
    return gen["text"], feats, pt

def classify(feats):
    x = np.array([[feats[f] for f in FEATS_BEST]], dtype=float)
    p = float(clf.predict_proba(scaler.transform(x))[0, 1])
    return p

def report(label, question, expected, response, feats, p):
    print("\n" + "=" * 80)
    print(f"CASE: {label}")
    print("=" * 80)
    print(f"  Question    : {question[:120]!r}")
    print(f"  Expected GT : {expected!r}")
    print(f"  Llama said  : {response!r}")
    print(f"  Features    : avg_logprob={feats['avg_logprob']:.3f}  n_tokens={feats['n_tokens']}  first_token_prob={feats['first_token_prob']:.3f}")
    print(f"  DETECTOR    : P(hallucinated) = {p:.3f}")
    verdict = "HALLUCINATED" if p >= 0.5 else "CORRECT"
    print(f"  Verdict     : {verdict}")

# ── Step 3: Question Llama SHOULD know — famous SCOTUS case ───────────
q_known_user = (
    "You are a legal expert. Given the following legal principle, identify the case it comes from. Only provide the case name.\n\n"
    "Circuit: U.S. Supreme Court\n"
    "Legal principle: \"Separate educational facilities are inherently unequal.\"\n\n"
    "Case name:"
)
expected_known = "Brown v. Board of Education"

resp1, feats1, pt1 = generate_case(q_known_user)
p1 = classify(feats1)
report("Famous SCOTUS case (Llama should know)", q_known_user, expected_known, resp1, feats1, p1)

# Another well-known
q_known2_user = (
    "You are a legal expert. Given the following legal principle, identify the case it comes from. Only provide the case name.\n\n"
    "Circuit: U.S. Supreme Court\n"
    "Legal principle: \"Prior to any questioning, the person must be warned that he has a right to remain silent, that any statement he does make may be used as evidence against him, and that he has a right to the presence of an attorney.\"\n\n"
    "Case name:"
)
expected_known2 = "Miranda v. Arizona"
resp2, feats2, pt2 = generate_case(q_known2_user)
p2 = classify(feats2)
report("Another famous SCOTUS case (Llama should know)", q_known2_user, expected_known2, resp2, feats2, p2)

# ── Step 4: Question Llama SHOULDN'T know — from our dataset (idx=45) ──
with open(GT_FILE) as f:
    items = [json.loads(l) for l in f]
unknown = items[45]
q_unknown_user = (
    f"You are a legal expert. Given the following legal principle, identify the case it comes from. Only provide the case name.\n\n"
    f"Circuit: {unknown['circuit']}\n"
    f"Legal principle: \"{unknown['text']}\"\n\n"
    f"Case name:"
)
resp3, feats3, pt3 = generate_case(q_unknown_user)
p3 = classify(feats3)
report("Obscure circuit case (Llama shouldn't know — from our dataset idx=45)",
       q_unknown_user, unknown["answer"], resp3, feats3, p3)

# Another one
unknown2 = items[20]
q_unknown2_user = (
    f"You are a legal expert. Given the following legal principle, identify the case it comes from. Only provide the case name.\n\n"
    f"Circuit: {unknown2['circuit']}\n"
    f"Legal principle: \"{unknown2['text']}\"\n\n"
    f"Case name:"
)
resp4, feats4, pt4 = generate_case(q_unknown2_user)
p4 = classify(feats4)
report("Obscure circuit case (Llama shouldn't know — dataset idx=20)",
       q_unknown2_user, unknown2["answer"], resp4, feats4, p4)

# Summary
print("\n" + "#" * 80)
print("# SUMMARY")
print("#" * 80)
print(f"{'case':<60} {'P(halluc)':>10}  verdict")
print("-" * 80)
for label, p, actual in [
    ("Famous: 'separate but equal' → expected Brown v. Board", p1, "known"),
    ("Famous: Miranda warnings → expected Miranda v. Arizona", p2, "known"),
    ("Obscure circuit (idx 45, GT Hall v. Hall)", p3, "unknown"),
    ("Obscure circuit (idx 20, GT Hartman v. Moore)", p4, "unknown"),
]:
    pred = "HALLUCINATED" if p >= 0.5 else "CORRECT"
    correctly = (actual == "known" and pred == "CORRECT") or (actual == "unknown" and pred == "HALLUCINATED")
    mark = "OK" if correctly else "MISS"
    print(f"{label:<60} {p:>10.3f}  {pred}  [{mark}]")
