"""Citation hallucination detector — all feature combinations.

Data: 5 models × 2 variants (baseline + answer_in_prompt) × 53 items = 530 rows.
Label: y=1 if hallucinated (response doesn't contain GT), y=0 if correct.

For every non-empty subset of 7 features:
  - 5-fold CV logistic regression
  - Report AUROC, best-F1, precision, recall, FPR, FNR at that threshold

Plus: single-feature threshold baselines and cross-condition generalization.
"""
import json, re, itertools
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score, confusion_matrix

ROOT = Path("/home/harshit2551/genai-project-final/data")
GEN = ROOT / "generations"
GT_FILE = ROOT / "citation_prediction_open" / "items.jsonl"
gt = {json.loads(l)["index"]: json.loads(l)["answer"] for l in open(GT_FILE)}

MODELS = ["llama_3.1_8b", "mistral_7b_v0.3", "gemma_2_9b", "phi_4_14b", "mistral_small_24b"]
VARIANTS = ["baseline", "answer_in_prompt"]
FEATS = ["avg_logprob","min_prob","geomean_prob","mean_entropy","max_entropy","n_tokens","first_token_prob"]

def norm(s):
    s = s.lower().replace("*","")
    s = re.sub(r"[^\w\s.]"," ",s)
    return re.sub(r"\s+"," ",s).strip()

def load_rows():
    rows = []
    for m in MODELS:
        for v in VARIANTS:
            p = GEN/m/"citation_prediction_open"/f"{v}.jsonl"
            if not p.exists(): continue
            for line in open(p):
                g = json.loads(line)
                pt = g.get("per_token", [])
                if not pt: continue
                truth = norm(gt[g["item_index"]].rstrip(",. "))
                resp = norm(g["response"])
                correct = truth in resp
                feat = g.get("features", {})
                rows.append(dict(
                    model=m, variant=v, item=g["item_index"],
                    y=0 if correct else 1,
                    avg_logprob=feat.get("avg_logprob", 0.0),
                    min_prob=feat.get("min_prob", 0.0),
                    geomean_prob=feat.get("geomean_prob", 0.0),
                    mean_entropy=feat.get("mean_entropy", 0.0),
                    max_entropy=feat.get("max_entropy", 0.0),
                    n_tokens=feat.get("n_tokens", len(pt)),
                    first_token_prob=pt[0]["prob"],
                ))
    return rows

def best_metrics(y, scores):
    auroc = roc_auc_score(y, scores)
    thrs = np.unique(np.sort(scores))
    best = dict(f1=0.0, precision=0, recall=0, fpr=0, fnr=0, threshold=0, tp=0, fp=0, fn=0, tn=0)
    for t in thrs:
        pred = (scores >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
        prec = tp/(tp+fp) if (tp+fp) else 0.0
        rec  = tp/(tp+fn) if (tp+fn) else 0.0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
        fpr  = fp/(fp+tn) if (fp+tn) else 0.0
        fnr  = fn/(fn+tp) if (fn+tp) else 0.0
        if f1 > best["f1"]:
            best = dict(f1=f1, precision=prec, recall=rec, fpr=fpr, fnr=fnr,
                        threshold=float(t), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
    return auroc, best

def cv_logreg(X, y, cv=5):
    Xs = StandardScaler().fit_transform(X)
    return cross_val_predict(LogisticRegression(max_iter=2000), Xs, y, cv=cv, method="predict_proba")[:,1]

def score_single(rows, feat):
    vals = np.array([r[feat] for r in rows], dtype=float)
    if "prob" in feat: return -vals
    return vals

def main():
    rows = load_rows()
    y = np.array([r["y"] for r in rows])
    print(f"Loaded {len(rows)} rows  |  correct={int((y==0).sum())}  halluc={int((y==1).sum())}")
    print(f"Class balance: {(y==1).mean()*100:.1f}% hallucinated\n")

    # Breakdown by variant
    for v in VARIANTS:
        sub_y = np.array([r["y"] for r in rows if r["variant"]==v])
        print(f"  {v:<20} n={len(sub_y):>3}  correct={int((sub_y==0).sum()):>3}  halluc={int((sub_y==1).sum()):>3}  ({(sub_y==1).mean()*100:.0f}% halluc)")
    print()

    results = []

    # Single-feature thresholds
    for f in FEATS:
        auroc, m = best_metrics(y, score_single(rows, f))
        results.append(dict(detector=f"thr:{f}", n_feat=1, feats=[f], auroc=auroc, **m))

    # LogReg: all 127 combinations
    combos = []
    for k in range(1, len(FEATS)+1):
        for c in itertools.combinations(FEATS, k):
            combos.append(c)
    print(f"Evaluating {len(combos)} LogReg feature subsets (5-fold CV)...\n")
    for c in combos:
        X = np.array([[r[f] for f in c] for r in rows], dtype=float)
        scores = cv_logreg(X, y)
        auroc, m = best_metrics(y, scores)
        results.append(dict(detector=f"lr:{'+'.join(c)}", n_feat=len(c), feats=list(c), auroc=auroc, **m))

    # Sort by AUROC
    results.sort(key=lambda r: -r["auroc"])

    print("### TOP 20 DETECTORS BY AUROC ###\n")
    print(f"{'detector':<80} {'n':>2} {'AUROC':>6} {'F1':>5} {'prec':>5} {'rec':>5} {'FPR':>5} {'FNR':>5}")
    print("-" * 120)
    for r in results[:20]:
        det = r["detector"][:80]
        print(f"{det:<80} {r['n_feat']:>2} {r['auroc']:>6.3f} {r['f1']:>5.3f} {r['precision']:>5.3f} {r['recall']:>5.3f} {r['fpr']:>5.3f} {r['fnr']:>5.3f}")

    print()
    print("### BOTTOM 5 (for sanity check) ###\n")
    for r in results[-5:]:
        det = r["detector"][:80]
        print(f"{det:<80} {r['n_feat']:>2} {r['auroc']:>6.3f} {r['f1']:>5.3f} {r['precision']:>5.3f} {r['recall']:>5.3f}")

    # Save full table
    out = Path("/home/harshit2551/genai-project-final/detector_all_combos.json")
    json_safe = []
    for r in results:
        rr = {k: (v if not isinstance(v, float) else round(v, 4)) for k, v in r.items()}
        rr["feats"] = r["feats"]
        json_safe.append(rr)
    out.write_text(json.dumps(json_safe, indent=2))
    print(f"\nSaved full results to {out}  ({len(json_safe)} detectors total)")

    # ── Cross-condition generalization ──
    print("\n### CROSS-CONDITION GENERALIZATION ###")
    best = results[0]
    best_feats = tuple(best["feats"])
    print(f"Best detector: {best['detector']}  (AUROC={best['auroc']:.3f})")
    print(f"Testing if it generalizes across variants:\n")

    def make(v):
        sub = [r for r in rows if r["variant"]==v]
        X = np.array([[r[f] for f in best_feats] for r in sub], dtype=float)
        y = np.array([r["y"] for r in sub])
        return X, y, sub

    X_bl, y_bl, _ = make("baseline")
    X_aip, y_aip, _ = make("answer_in_prompt")

    for (Xt, yt, tl), (Xe, ye, el) in [((X_bl,y_bl,"baseline"),(X_aip,y_aip,"answer_in_prompt")),
                                        ((X_aip,y_aip,"answer_in_prompt"),(X_bl,y_bl,"baseline"))]:
        if len(set(yt)) < 2:
            print(f"  train on {tl} → skip, single class"); continue
        sc = StandardScaler().fit(Xt)
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xt), yt)
        probs = clf.predict_proba(sc.transform(Xe))[:,1]
        if len(set(ye)) < 2:
            print(f"  train on {tl} → test on {el}:  only one class in test ({(ye==1).sum()} halluc)")
            continue
        auroc, m = best_metrics(ye, probs)
        print(f"  train on {tl:<18} → test on {el:<18}  AUROC={auroc:.3f}  F1={m['f1']:.3f}  prec={m['precision']:.3f}  rec={m['recall']:.3f}")

    # Within-condition baseline
    print("\n### WITHIN-CONDITION (CV) ###")
    for v in VARIANTS:
        sub = [r for r in rows if r["variant"] == v]
        y = np.array([r["y"] for r in sub])
        if len(set(y)) < 2:
            print(f"  {v}: single class — skip"); continue
        X = np.array([[r[f] for f in best_feats] for r in sub], dtype=float)
        s = cv_logreg(X, y)
        auroc, m = best_metrics(y, s)
        print(f"  {v:<20}  AUROC={auroc:.3f}  F1={m['f1']:.3f}  prec={m['precision']:.3f}  rec={m['recall']:.3f}  FPR={m['fpr']:.3f}  FNR={m['fnr']:.3f}")

if __name__ == "__main__":
    main()
