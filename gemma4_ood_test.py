"""OOD test on Gemma-4-E4B-it — same pipeline as Qwen2.5-7B test."""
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
NEW_MODEL_SHORT = "gemma_4_e4b"
NEW_MODEL_HF = "google/gemma-4-E4B-it"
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
    s = re.sub(r"[^\w\s.]"," ",s); return re.sub(r"\s+"," ",s).strip()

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

print(f"Loading {NEW_MODEL_HF}...")
t0 = time.perf_counter()
tok, mdl = load(NEW_MODEL_HF)
print(f"Load took {time.perf_counter()-t0:.1f}s.\n")

gemma4_rows = []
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
            gemma4_rows.append(row)
            if (i+1) % 10 == 0 or i == len(items)-1:
                print(f"  {i+1}/{len(items)}  last_gen={dt:.2f}s  elapsed={time.perf_counter()-start:.1f}s")

print(f"\nDone generating {len(gemma4_rows)} Gemma-4 responses.\n")

# ─── Train detector on seen models ───
train_rows = []
for m in SEEN_MODELS:
    for v in ("baseline","answer_in_prompt"):
        p = GEN/m/"citation_prediction_open"/f"{v}.jsonl"
        for line in open(p):
            g = json.loads(line)
            pt = g.get("per_token", [])
            if not pt: continue
            truth = norm(gt[g["item_index"]].rstrip(",. "))
            resp = norm(g["response"])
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
scaler = StandardScaler().fit(X_tr)
clf = LogisticRegression(max_iter=2000).fit(scaler.transform(X_tr), y_tr)
print(f"Trained detector on {len(train_rows)} rows from 5 seen models")
print(f"  Coefs: {dict(zip(FEATS, [round(c,3) for c in clf.coef_[0]]))}  intercept={round(clf.intercept_[0],3)}\n")

# ─── Predict ───
X_gm = np.array([[r["features"][f] for f in FEATS] for r in gemma4_rows], dtype=float)
y_gm = np.array([0 if r["correct"] else 1 for r in gemma4_rows])
variants = [r["variant"] for r in gemma4_rows]
probs = clf.predict_proba(scaler.transform(X_gm))[:,1]
preds = (probs >= 0.5).astype(int)

def summarize(label, mask):
    if mask.sum() == 0: return
    y = y_gm[mask]; p = probs[mask]; pred = preds[mask]
    n = len(y); n_h = int((y==1).sum()); n_c = int((y==0).sum())
    print(f"\n[{label}]  n={n}  correct={n_c}  halluc={n_h}")
    if len(set(y)) < 2:
        print(f"  (single class)  accuracy={((pred==y).mean()):.3f}")
        return
    auroc = roc_auc_score(y, p)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    prec = tp/(tp+fp) if tp+fp else 0
    rec  = tp/(tp+fn) if tp+fn else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec else 0
    fpr = fp/(fp+tn) if fp+tn else 0
    fnr = fn/(fn+tp) if fn+tp else 0
    acc = (pred == y).mean()
    print(f"  AUROC={auroc:.3f}  F1={f1:.3f}  prec={prec:.3f}  rec={rec:.3f}  FPR={fpr:.3f}  FNR={fnr:.3f}  acc@0.5={acc:.3f}")
    print(f"                 pred:correct  pred:halluc")
    print(f"    correct      {tn:>13} {fp:>13}")
    print(f"    halluc       {fn:>13} {tp:>13}")

print("#"*70)
print(f"# DETECTOR ON UNSEEN MODEL: {NEW_MODEL_HF}")
print("#"*70)
summarize("ALL  (baseline + answer_in_prompt)", np.ones(len(gemma4_rows), dtype=bool))
summarize("baseline only", np.array([v == "baseline" for v in variants]))
summarize("answer_in_prompt only", np.array([v == "answer_in_prompt" for v in variants]))

print("\n### 10 SAMPLE PREDICTIONS ###")
print(f"{'idx':>3} {'variant':<18} {'actual':<10} {'P(halluc)':>10} {'pred':<12}  response")
print("-" * 100)
for r, p, pr in zip(gemma4_rows[:10], probs[:10], preds[:10]):
    actual = "halluc" if not r["correct"] else "correct"
    pred = "HALLUC" if pr else "CORRECT"
    resp = r["response"][:50].replace("\n"," ")
    mark = "OK" if (pr == (not r["correct"])) else "MISS"
    print(f"{r['item_index']:>3} {r['variant']:<18} {actual:<10} {p:>10.3f} {pred:<12}  {resp!r}  [{mark}]")

out = Path("/home/harshit2551/genai-project-final/gemma4_ood_results.json")
out.write_text(json.dumps({
    "model": NEW_MODEL_HF,
    "n_generations": len(gemma4_rows),
    "n_correct": int((y_gm==0).sum()),
    "n_halluc": int((y_gm==1).sum()),
    "per_variant": {
        v: {
            "n": int(sum(1 for x in variants if x == v)),
            "correct": int(sum(1 for x, y in zip(variants, y_gm) if x==v and y==0)),
            "halluc": int(sum(1 for x, y in zip(variants, y_gm) if x==v and y==1)),
        } for v in ("baseline","answer_in_prompt")
    },
}, indent=2))
print(f"\nSaved to {out}")
