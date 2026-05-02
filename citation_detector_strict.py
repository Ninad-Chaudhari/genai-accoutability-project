"""Citation detector — stricter evaluation.

Two changes vs the original:
1. GROUP-K-FOLD BY MODEL: each fold holds out all rows from one model.
   Tests whether the detector generalizes to a model it never saw.
2. HELD-OUT TEST SET: a random 20% split never seen during feature search.
   Controls the multiple-comparisons problem.
"""
import json, re, itertools, random
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score, confusion_matrix

ROOT = Path("/home/harshit2551/genai-project-final/data")
GEN = ROOT / "generations"
GT_FILE = ROOT / "citation_prediction_open" / "items.jsonl"
gt = {json.loads(l)["index"]: json.loads(l)["answer"] for l in open(GT_FILE)}

MODELS = ["llama_3.1_8b","mistral_7b_v0.3","gemma_2_9b","phi_4_14b","mistral_small_24b"]
VARIANTS = ["baseline","answer_in_prompt"]
FEATS = ["avg_logprob","min_prob","geomean_prob","mean_entropy","max_entropy","n_tokens","first_token_prob"]
random.seed(0); np.random.seed(0)

def norm(s):
    s = s.lower().replace("*","")
    s = re.sub(r"[^\w\s.]"," ",s)
    return re.sub(r"\s+"," ",s).strip()

def load_rows():
    rows = []
    for m in MODELS:
        for v in VARIANTS:
            p = GEN/m/"citation_prediction_open"/f"{v}.jsonl"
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
    best = dict(f1=0.0, precision=0, recall=0, fpr=0, fnr=0, threshold=0)
    for t in thrs:
        pred = (scores >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
        prec = tp/(tp+fp) if (tp+fp) else 0.0
        rec  = tp/(tp+fn) if (tp+fn) else 0.0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
        fpr  = fp/(fp+tn) if (fp+tn) else 0.0
        fnr  = fn/(fn+tp) if (fn+tp) else 0.0
        if f1 > best["f1"]:
            best = dict(f1=f1, precision=prec, recall=rec, fpr=fpr, fnr=fnr, threshold=float(t))
    return auroc, best

def main():
    rows = load_rows()
    y_all = np.array([r["y"] for r in rows])
    groups = np.array([MODELS.index(r["model"]) for r in rows])
    print(f"Loaded {len(rows)} rows  |  correct={int((y_all==0).sum())}  halluc={int((y_all==1).sum())}")
    print(f"Models: {MODELS}\n")

    # ─── PART 1: Group-K-fold by model — for every subset ─────────────────
    print("#" * 90)
    print("# PART 1 — GROUP-K-FOLD BY MODEL (each fold holds out one model)")
    print("#" * 90)
    gkf = GroupKFold(n_splits=5)

    combos = []
    for k in range(1, len(FEATS)+1):
        for c in itertools.combinations(FEATS, k):
            combos.append(c)

    results = []
    for c in combos:
        X = np.array([[r[f] for f in c] for r in rows], dtype=float)
        preds = np.zeros(len(rows))
        for tr, te in gkf.split(X, y_all, groups):
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y_all[tr])
            preds[te] = clf.predict_proba(sc.transform(X[te]))[:,1]
        auroc, m = best_metrics(y_all, preds)
        results.append(dict(features=list(c), n=len(c), auroc=auroc, **m))

    results.sort(key=lambda r: -r["auroc"])
    print("\n### TOP 15 UNDER GROUP-CV (holds out an entire model per fold) ###\n")
    print(f"{'features':<65} {'n':>2} {'AUROC':>6} {'F1':>5} {'prec':>5} {'rec':>5} {'FPR':>5} {'FNR':>5}")
    print("-" * 110)
    for r in results[:15]:
        feat_s = '+'.join(r["features"])[:63]
        print(f"{feat_s:<65} {r['n']:>2} {r['auroc']:>6.3f} {r['f1']:>5.3f} {r['precision']:>5.3f} {r['recall']:>5.3f} {r['fpr']:>5.3f} {r['fnr']:>5.3f}")

    # Per-held-out-model AUROC for the best subset
    best_feats = tuple(results[0]["features"])
    print(f"\n### PER-HELD-OUT-MODEL BREAKDOWN (best feature set: {'+'.join(best_feats)}) ###\n")
    print(f"{'held-out model':<22} {'n_test':>7} {'halluc%':>8} {'AUROC':>6} {'F1':>5} {'prec':>5} {'rec':>5}")
    print("-" * 70)
    X = np.array([[r[f] for f in best_feats] for r in rows], dtype=float)
    for mi, m in enumerate(MODELS):
        tr = np.where(groups != mi)[0]
        te = np.where(groups == mi)[0]
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y_all[tr])
        preds = clf.predict_proba(sc.transform(X[te]))[:,1]
        if len(set(y_all[te])) < 2:
            print(f"{m:<22} {len(te):>7} {(y_all[te]==1).mean()*100:>7.0f}%  single class")
            continue
        auroc, stats = best_metrics(y_all[te], preds)
        print(f"{m:<22} {len(te):>7} {(y_all[te]==1).mean()*100:>7.0f}%  {auroc:>5.3f} {stats['f1']:>5.3f} {stats['precision']:>5.3f} {stats['recall']:>5.3f}")

    # ─── PART 2: Held-out test set (20%) with feature search on 80% ──────
    print()
    print("#" * 90)
    print("# PART 2 — HELD-OUT 20% TEST SET (controls multiple-comparisons optimism)")
    print("#" * 90)
    idx = np.arange(len(rows))
    np.random.shuffle(idx)
    split = int(len(idx) * 0.8)
    train_idx, test_idx = idx[:split], idx[split:]
    y_tr, y_te = y_all[train_idx], y_all[test_idx]
    print(f"\nTrain: {len(train_idx)} rows   Test: {len(test_idx)} rows")
    print(f"Train halluc={int((y_tr==1).sum())}/{len(y_tr)}   Test halluc={int((y_te==1).sum())}/{len(y_te)}")

    # Feature search: 5-fold stratified CV on training only
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    search_results = []
    for c in combos:
        Xtr = np.array([[rows[i][f] for f in c] for i in train_idx], dtype=float)
        preds = cross_val_predict(
            LogisticRegression(max_iter=2000),
            StandardScaler().fit_transform(Xtr), y_tr, cv=skf, method="predict_proba"
        )[:,1]
        auroc = roc_auc_score(y_tr, preds)
        search_results.append((c, auroc))
    search_results.sort(key=lambda x: -x[1])
    best_search_feats = search_results[0][0]
    best_search_auroc = search_results[0][1]
    print(f"\nBest feature set from 80%-CV search: {'+'.join(best_search_feats)}")
    print(f"80%-CV AUROC of that set: {best_search_auroc:.3f}")

    # Retrain on full 80%, evaluate on 20% test
    Xtr = np.array([[rows[i][f] for f in best_search_feats] for i in train_idx], dtype=float)
    Xte = np.array([[rows[i][f] for f in best_search_feats] for i in test_idx], dtype=float)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), y_tr)
    preds = clf.predict_proba(sc.transform(Xte))[:,1]
    test_auroc, test_m = best_metrics(y_te, preds)
    print(f"\nHELD-OUT TEST SET metrics (truly unseen data):")
    print(f"  AUROC     = {test_auroc:.3f}")
    print(f"  F1        = {test_m['f1']:.3f}  (at threshold {test_m['threshold']:.3f})")
    print(f"  Precision = {test_m['precision']:.3f}")
    print(f"  Recall    = {test_m['recall']:.3f}")
    print(f"  FPR       = {test_m['fpr']:.3f}")
    print(f"  FNR       = {test_m['fnr']:.3f}")

    # Save
    out = Path("/home/harshit2551/genai-project-final/detector_strict.json")
    out.write_text(json.dumps(dict(
        group_cv=[{"features":r["features"],"auroc":round(r["auroc"],4),"f1":round(r["f1"],4),
                   "precision":round(r["precision"],4),"recall":round(r["recall"],4),
                   "fpr":round(r["fpr"],4),"fnr":round(r["fnr"],4)} for r in results[:30]],
        best_features=list(best_feats),
        held_out_test={"features":list(best_search_feats),"test_auroc":round(test_auroc,4),**{k:round(v,4) if isinstance(v,float) else v for k,v in test_m.items()}},
    ), indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
