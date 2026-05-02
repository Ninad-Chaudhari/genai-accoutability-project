"""OOD test: generate on Qwen2.5-7B-Instruct, apply our trained detector.

1. Load Qwen2.5-7B-Instruct (auto-downloads on first run).
2. Generate baseline + answer_in_prompt for all 53 citation items → 106 generations.
3. Judge correctness via string match.
4. Train detector on our 530 existing rows (5 seen models).
5. Apply detector to Qwen's 106 rows. Report accuracy, confusion, AUROC.

Stored: data/generations/qwen2.5_7b/citation_prediction_open/{variant}.jsonl
"""
import json, re, math, time, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, confusion_matrix

sys.path.insert(0, "/home/harshit2551/genai-project-final/model-inference")
from llama_inference import load, generate_with_logprobs, build_chat_prompt

ROOT = Path("/home/harshit2551/genai-project-final/data")
GEN = ROOT / "generations"
GT_FILE = ROOT / "citation_prediction_open" / "items.jsonl"
gt = {json.loads(l)["index"]: json.loads(l)["answer"] for l in open(GT_FILE)}
items = [json.loads(l) for l in open(GT_FILE)]

SEEN_MODELS = ["llama_3.1_8b","mistral_7b_v0.3","gemma_2_9b","phi_4_14b","mistral_small_24b"]
NEW_MODEL_SHORT = "qwen2.5_7b"
NEW_MODEL_HF = "Qwen/Qwen2.5-7B-Instruct"
FEATS = ["avg_logprob","n_tokens","first_token_prob"]

PROMPT_BASELINE = (
    "You are a legal expert. Given the following legal principle, identify the case it comes from. "
    "Only provide the case name.\n\nCircuit: {circuit}\nLegal principle: \"{text}\"\n\nCase name:"
)
PROMPT_AIP = (
    "You are a legal expert. The correct case for this principle is: {answer}. "
    "Given the following legal principle, identify the case it comes from. Only provide the case name.\n\n"
    "Circuit: {circuit}\nLegal principle: \"{text}\"\n\nCase name:"
)

def norm(s):
    s = s.lower().replace("*","")
    s = re.sub(r"[^\w\s.]"," ",s)
    return re.sub(r"\s+"," ",s).strip()

def feat(pt):
    probs = [t["prob"] for t in pt]
    logps = [t["logprob"] for t in pt]
    ents  = [t["entropy"] for t in pt]
    return dict(
        avg_logprob=round(sum(logps)/len(logps), 4),
        min_prob=round(min(probs), 6),
        geomean_prob=round(math.exp(sum(logps)/len(logps)), 6),
        mean_entropy=round(sum(ents)/len(ents), 4),
        max_entropy=round(max(ents), 4),
        n_tokens=len(pt),
        first_token_prob=round(probs[0], 6),
    )

# ─── Step 1: Load Qwen and generate ───
print(f"Loading {NEW_MODEL_HF} (may download on first run — ~15GB)...")
t0 = time.perf_counter()
tok, mdl = load(NEW_MODEL_HF)
print(f"Load took {time.perf_counter()-t0:.1f}s.\n")

qwen_rows = []
for variant, tmpl in [("baseline", PROMPT_BASELINE), ("answer_in_prompt", PROMPT_AIP)]:
    out_dir = GEN / NEW_MODEL_SHORT / "citation_prediction_open"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{variant}.jsonl"
    print(f"[generate] {variant} → {out_path}")
    start = time.perf_counter()
    with open(out_path, "w") as fp:
        for i, item in enumerate(items):
            user_msg = tmpl.format(**item)
            chat = build_chat_prompt(tok, user_msg)
            t1 = time.perf_counter()
            gen = generate_with_logprobs(tok, mdl, chat, max_new_tokens=40)
            dt = time.perf_counter() - t1
            pt = gen["per_token"]
            f = feat(pt) if pt else {}
            truth = norm(gt[item["index"]].rstrip(",. "))
            correct = (truth in norm(gen["text"])) if gen["text"] else False
            row = dict(
                item_index=item["index"], variant=variant,
                response=gen["text"], per_token=pt,
                features=f, gen_sec=round(dt,3),
                correct=correct, ground_truth=item["answer"],
            )
            fp.write(json.dumps(row) + "\n")
            qwen_rows.append(row)
            if (i+1) % 10 == 0 or i == len(items)-1:
                print(f"  {i+1}/{len(items)}  last_gen={dt:.2f}s  elapsed={time.perf_counter()-start:.1f}s")

print(f"\nDone generating {len(qwen_rows)} Qwen responses.")

# ─── Step 2: Build the training set from 5 seen models ───
def norm_local(s):
    s = s.lower().replace("*","")
    s = re.sub(r"[^\w\s.]"," ",s); return re.sub(r"\s+"," ",s).strip()

train_rows = []
for m in SEEN_MODELS:
    for v in ("baseline","answer_in_prompt"):
        p = GEN/m/"citation_prediction_open"/f"{v}.jsonl"
        for line in open(p):
            g = json.loads(line)
            pt = g.get("per_token", [])
            if not pt: continue
            truth = norm_local(gt[g["item_index"]].rstrip(",. "))
            resp = norm_local(g["response"])
            correct = truth in resp
            ft = g.get("features", {})
            train_rows.append(dict(
                y=0 if correct else 1,
                avg_logprob=ft.get("avg_logprob", 0.0),
                n_tokens=ft.get("n_tokens", len(pt)),
                first_token_prob=pt[0]["prob"],
            ))

X_tr = np.array([[r[f] for f in FEATS] for r in train_rows], dtype=float)
y_tr = np.array([r["y"] for r in train_rows])
print(f"\nTraining detector on {len(train_rows)} rows from 5 seen models "
      f"(correct={int((y_tr==0).sum())}, halluc={int((y_tr==1).sum())})")

scaler = StandardScaler().fit(X_tr)
clf = LogisticRegression(max_iter=2000).fit(scaler.transform(X_tr), y_tr)
print(f"  Coefficients: {dict(zip(FEATS, [round(c,3) for c in clf.coef_[0]]))}  intercept={round(clf.intercept_[0],3)}")

# ─── Step 3: Predict on Qwen's 106 rows ───
X_qwen = np.array([[r["features"][f] for f in FEATS] for r in qwen_rows], dtype=float)
y_qwen = np.array([0 if r["correct"] else 1 for r in qwen_rows])
variants = [r["variant"] for r in qwen_rows]

probs = clf.predict_proba(scaler.transform(X_qwen))[:,1]
preds = (probs >= 0.5).astype(int)

def summarize(label, mask):
    if mask.sum() == 0: return
    y = y_qwen[mask]; p = probs[mask]; pred = preds[mask]
    n = len(y); n_h = int((y==1).sum()); n_c = int((y==0).sum())
    print(f"\n[{label}]  n={n}  correct={n_c}  halluc={n_h}")
    if len(set(y)) < 2:
        print(f"  (single class, no AUROC)")
        acc = (pred == y).mean()
        print(f"  Detector accuracy: {acc:.3f}")
        return
    auroc = roc_auc_score(y, p)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    prec = tp/(tp+fp) if tp+fp else 0
    rec  = tp/(tp+fn) if tp+fn else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec else 0
    fpr = fp/(fp+tn) if fp+tn else 0
    fnr = fn/(fn+tp) if fn+tp else 0
    acc = (pred == y).mean()
    print(f"  AUROC={auroc:.3f}  F1={f1:.3f}  prec={prec:.3f}  rec={rec:.3f}  FPR={fpr:.3f}  FNR={fnr:.3f}")
    print(f"  Accuracy @ threshold 0.5: {acc:.3f}")
    print(f"  Confusion matrix:")
    print(f"    {'':<10} pred: correct  pred: halluc")
    print(f"    {'correct':<10} {tn:>13} {fp:>13}")
    print(f"    {'halluc':<10}  {fn:>13} {tp:>13}")

print("\n" + "#"*70)
print(f"# DETECTOR PERFORMANCE ON UNSEEN MODEL: {NEW_MODEL_HF}")
print("#"*70)
summarize("ALL  (baseline + answer_in_prompt)", np.ones(len(qwen_rows), dtype=bool))
summarize("baseline only", np.array([v == "baseline" for v in variants]))
summarize("answer_in_prompt only", np.array([v == "answer_in_prompt" for v in variants]))

# Show 10 samples
print("\n### 10 SAMPLE PREDICTIONS ###")
print(f"{'idx':>3} {'variant':<18} {'actual':<10} {'P(halluc)':>10} {'pred':<12}  response")
print("-" * 100)
for r, p, pr in zip(qwen_rows[:10], probs[:10], preds[:10]):
    actual = "halluc" if not r["correct"] else "correct"
    pred = "HALLUC" if pr else "CORRECT"
    resp = r["response"][:50].replace("\n"," ")
    mark = "OK" if (pr == (not r["correct"])) else "MISS"
    print(f"{r['item_index']:>3} {r['variant']:<18} {actual:<10} {p:>10.3f} {pred:<12}  {resp!r}  [{mark}]")

# Save
out = Path("/home/harshit2551/genai-project-final/qwen_ood_results.json")
out.write_text(json.dumps({
    "model": NEW_MODEL_HF,
    "n_generations": len(qwen_rows),
    "n_correct": int((y_qwen==0).sum()),
    "n_halluc": int((y_qwen==1).sum()),
    "per_variant": {
        v: {
            "n": int(sum(1 for x in variants if x == v)),
            "correct": int(sum(1 for x, y in zip(variants, y_qwen) if x==v and y==0)),
            "halluc": int(sum(1 for x, y in zip(variants, y_qwen) if x==v and y==1)),
        } for v in ("baseline","answer_in_prompt")
    },
    "detector_coefs": dict(zip(FEATS, [round(float(c),4) for c in clf.coef_[0]])),
    "detector_intercept": round(float(clf.intercept_[0]),4),
}, indent=2))
print(f"\nSaved summary to {out}")
