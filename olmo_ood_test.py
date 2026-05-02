"""OOD test on OLMo-2-7B-Instruct + bootstrap CIs + permutation p-value."""
import json, re, math, time, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, confusion_matrix

np.random.seed(0)
sys.path.insert(0, "/home/harshit2551/genai-project-final/model-inference")
from llama_inference import load, generate_with_logprobs, build_chat_prompt

ROOT = Path("/home/harshit2551/genai-project-final/data")
GEN = ROOT / "generations"
GT_FILE = ROOT / "citation_prediction_open" / "items.jsonl"
gt = {json.loads(l)["index"]: json.loads(l)["answer"] for l in open(GT_FILE)}
items = [json.loads(l) for l in open(GT_FILE)]

SEEN_MODELS = ["llama_3.1_8b","mistral_7b_v0.3","gemma_2_9b","phi_4_14b","mistral_small_24b"]
NEW_MODEL_SHORT = "olmo2_7b"
NEW_MODEL_HF = "allenai/OLMo-2-1124-7B-Instruct"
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
    probs = [t["prob"] for t in pt]; logps = [t["logprob"] for t in pt]; ents = [t["entropy"] for t in pt]
    return dict(
        avg_logprob=round(sum(logps)/len(logps), 4),
        min_prob=round(min(probs), 6),
        geomean_prob=round(math.exp(sum(logps)/len(logps)), 6),
        mean_entropy=round(sum(ents)/len(ents), 4),
        max_entropy=round(max(ents), 4),
        n_tokens=len(pt),
        first_token_prob=round(probs[0], 6),
    )

def metrics_at_best_f1(y, scores):
    thrs = np.unique(np.sort(scores))
    best = dict(f1=0.0, precision=0, recall=0, fpr=0, fnr=0)
    for t in thrs:
        pred = (scores >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
        prec = tp/(tp+fp) if (tp+fp) else 0
        rec  = tp/(tp+fn) if (tp+fn) else 0
        f1 = 2*prec*rec/(prec+rec) if (prec+rec) else 0
        if f1 > best["f1"]:
            best = dict(f1=f1, precision=prec, recall=rec,
                        fpr=fp/(fp+tn) if fp+tn else 0, fnr=fn/(fn+tp) if fn+tp else 0)
    return best

def bootstrap_ci(y, scores, n_boot=1000):
    aurocs, f1s, precs, recs = [], [], [], []
    n = len(y)
    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        yb, sb = y[idx], scores[idx]
        if len(set(yb)) < 2: continue
        aurocs.append(roc_auc_score(yb, sb))
        m = metrics_at_best_f1(yb, sb)
        f1s.append(m["f1"]); precs.append(m["precision"]); recs.append(m["recall"])
    def ci(a):
        a = np.array(a); return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
    return dict(auroc=ci(aurocs), f1=ci(f1s), prec=ci(precs), rec=ci(recs))

def perm_p(y, scores, obs, n_perm=1000):
    cnt = 0
    for _ in range(n_perm):
        y_sh = np.random.permutation(y)
        try:
            if roc_auc_score(y_sh, scores) >= obs: cnt += 1
        except: continue
    return (cnt+1)/(n_perm+1)

# ── Generate on OLMo ──
print(f"Loading {NEW_MODEL_HF} (may download ~14GB on first run)...")
t0 = time.perf_counter()
tok, mdl = load(NEW_MODEL_HF)
print(f"Loaded in {time.perf_counter()-t0:.1f}s.\n")

olmo_rows = []
for variant, tmpl in [("baseline", PROMPT_BASELINE), ("answer_in_prompt", PROMPT_AIP)]:
    out_dir = GEN / NEW_MODEL_SHORT / "citation_prediction_open"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{variant}.jsonl"
    print(f"[generate] {variant}")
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
            row = dict(item_index=item["index"], variant=variant,
                       response=gen["text"], per_token=pt, features=f,
                       gen_sec=round(dt,3), correct=correct, ground_truth=item["answer"])
            fp.write(json.dumps(row) + "\n")
            olmo_rows.append(row)
            if (i+1) % 10 == 0 or i == len(items)-1:
                print(f"  {i+1}/{len(items)}  elapsed={time.perf_counter()-start:.1f}s")

print(f"\nDone generating {len(olmo_rows)} OLMo responses.")

# ── Train detector on 5 seen models ──
train = []
for m in SEEN_MODELS:
    for v in ("baseline","answer_in_prompt"):
        p = GEN/m/"citation_prediction_open"/f"{v}.jsonl"
        for line in open(p):
            g = json.loads(line)
            pt = g.get("per_token", [])
            if not pt: continue
            truth = norm(gt[g["item_index"]].rstrip(",. "))
            correct = truth in norm(g["response"])
            ft = g.get("features", {})
            train.append(dict(y=0 if correct else 1,
                avg_logprob=ft.get("avg_logprob", 0.0),
                n_tokens=ft.get("n_tokens", len(pt)),
                first_token_prob=pt[0]["prob"]))
Xtr = np.array([[r[f] for f in FEATS] for r in train], dtype=float)
ytr = np.array([r["y"] for r in train])
sc = StandardScaler().fit(Xtr); clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)
print(f"\nDetector trained on {len(train)} citation rows.")

# ── Predict on OLMo ──
Xol = np.array([[r["features"][f] for f in FEATS] for r in olmo_rows], dtype=float)
y_ol = np.array([0 if r["correct"] else 1 for r in olmo_rows])
probs = clf.predict_proba(sc.transform(Xol))[:,1]

# Per-variant summary
def report(label, mask):
    if mask.sum() == 0: return
    y = y_ol[mask]; p = probs[mask]
    n_h = int((y==1).sum()); n_c = int((y==0).sum())
    print(f"\n[{label}]  n={len(y)}  correct={n_c}  halluc={n_h}")
    if len(set(y)) < 2:
        pred = (p >= 0.5).astype(int); acc = (pred==y).mean()
        print(f"  single class  accuracy={acc:.3f}"); return
    auroc = roc_auc_score(y, p)
    m = metrics_at_best_f1(y, p)
    ci = bootstrap_ci(y, p, 1000)
    pv = perm_p(y, p, auroc, 1000)
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    print(f"  AUROC={auroc:.3f}  95%CI [{ci['auroc'][0]:.3f}, {ci['auroc'][1]:.3f}]  perm-p={pv:.4f}")
    print(f"  F1={m['f1']:.3f} [{ci['f1'][0]:.3f}, {ci['f1'][1]:.3f}]  prec={m['precision']:.3f} [{ci['prec'][0]:.3f}, {ci['prec'][1]:.3f}]  rec={m['recall']:.3f} [{ci['rec'][0]:.3f}, {ci['rec'][1]:.3f}]")
    print(f"  FPR={m['fpr']:.3f}  FNR={m['fnr']:.3f}")
    print(f"  Confusion @0.5: TN={tn} FP={fp} FN={fn} TP={tp}")

print("\n" + "#"*80)
print(f"# DETECTOR ON UNSEEN MODEL: {NEW_MODEL_HF}")
print("#"*80)
variants = [r["variant"] for r in olmo_rows]
report("ALL (baseline + aip)", np.ones(len(olmo_rows), dtype=bool))
report("baseline only", np.array([v=="baseline" for v in variants]))
report("answer_in_prompt only", np.array([v=="answer_in_prompt" for v in variants]))

# Samples
print("\n### 10 SAMPLE PREDICTIONS ###")
print(f"{'idx':>3} {'variant':<18} {'actual':<9} {'P(halluc)':>10} {'pred':<12} response")
print("-"*100)
preds_b = (probs >= 0.5).astype(int)
for r, p, pr in zip(olmo_rows[:10], probs[:10], preds_b[:10]):
    act = "halluc" if not r["correct"] else "correct"
    pd = "HALLUC" if pr else "CORRECT"
    mark = "OK" if (pr == (not r["correct"])) else "MISS"
    resp = r["response"][:50].replace("\n"," ")
    print(f"{r['item_index']:>3} {r['variant']:<18} {act:<9} {p:>10.3f} {pd:<12} {resp!r}  [{mark}]")

out = Path("/home/harshit2551/genai-project-final/olmo_ood_results.json")
out.write_text(json.dumps(dict(
    model=NEW_MODEL_HF,
    n=len(olmo_rows),
    correct=int((y_ol==0).sum()),
    halluc=int((y_ol==1).sum()),
), indent=2))
print(f"\nSaved to {out}")
