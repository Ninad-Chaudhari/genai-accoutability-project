#!/usr/bin/env python3
"""Train detector, compute AUROC + bootstrap CIs + permutation p-values.
Uses judge.py for correctness labels. Writes results/paper_results.json."""
import json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.metrics import roc_auc_score, confusion_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from judge import judge_response

PAPER = HERE.parent
DATA = PAPER / "data"
GEN = DATA / "generations"
RES = PAPER / "results"
RES.mkdir(parents=True, exist_ok=True)

items = [json.loads(l) for l in open(DATA / "citation_items.jsonl")]
gt = {it["index"]: it["answer"] for it in items}

SEEN = ["llama_3.1_8b","mistral_7b_v0.3","gemma_2_9b","phi_4_14b","mistral_small_24b"]
OOD  = ["qwen2.5_7b","gemma_4_e4b","olmo2_7b"]
ALL_M = SEEN + OOD
FEATS = ["avg_logprob","n_tokens","first_token_prob"]

def load(m, v):
    rows = []
    for line in open(GEN/m/f"{v}.jsonl"):
        g = json.loads(line)
        pt = g["per_token"]
        correct = (judge_response(g["response"], gt[g["item_index"]]) == "correct")
        rows.append(dict(
            model=m, variant=v, item_index=g["item_index"], correct=correct,
            n_tokens=len(pt), avg_logprob=g["features"].get("avg_logprob", 0),
            first_token_prob=pt[0]["prob"] if pt else 0,
        ))
    return rows

# Dataset summary
ds_summary = dict(n_items=len(items),
                   circuits=dict(Counter(it["circuit"] for it in items).most_common()),
                   fields=list(items[0].keys()))

# Per-model accuracy
per_model = {}
for m in ALL_M:
    bl = load(m, "baseline"); ap = load(m, "answer_in_prompt")
    per_model[m] = dict(
        baseline=dict(n=len(bl), correct=sum(1 for r in bl if r["correct"]),
                      hallucinated=sum(1 for r in bl if not r["correct"])),
        answer_in_prompt=dict(n=len(ap), correct=sum(1 for r in ap if r["correct"]),
                               hallucinated=sum(1 for r in ap if not r["correct"])),
    )

# Totals
def rollup(rows):
    n = len(rows); c = sum(1 for r in rows if r["correct"])
    return dict(n=n, correct=c, hallucinated=n-c, halluc_pct=round((n-c)/n*100, 2))

seen_rows = [r for m in SEEN for v in ("baseline","answer_in_prompt") for r in load(m,v)]
ood_rows  = [r for m in OOD  for v in ("baseline","answer_in_prompt") for r in load(m,v)]
totals = dict(seen=rollup(seen_rows),
              seen_baseline=rollup([r for r in seen_rows if r["variant"]=="baseline"]),
              seen_answer_in_prompt=rollup([r for r in seen_rows if r["variant"]=="answer_in_prompt"]),
              unseen=rollup(ood_rows), total=rollup(seen_rows+ood_rows))

# Detector
def build_X_y(rows):
    X = np.array([[r[f] for f in FEATS] for r in rows], dtype=float)
    y = np.array([0 if r["correct"] else 1 for r in rows])
    return X, y

Xtr, ytr = build_X_y(seen_rows)
sc = StandardScaler().fit(Xtr); clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)

def metrics_best_f1(y, p):
    thrs = np.unique(np.sort(p))
    best = dict(f1=0.0, precision=0, recall=0, fpr=0, fnr=0, threshold=0)
    for t in thrs:
        pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
        prec = tp/(tp+fp) if tp+fp else 0
        rec  = tp/(tp+fn) if tp+fn else 0
        f1 = 2*prec*rec/(prec+rec) if prec+rec else 0
        if f1 > best["f1"]:
            best = dict(f1=f1, precision=prec, recall=rec, threshold=float(t),
                        fpr=fp/(fp+tn) if fp+tn else 0, fnr=fn/(fn+tp) if fn+tp else 0)
    return best

np.random.seed(0)
def boot_ci(y, p, n=1000):
    ar = []
    for _ in range(n):
        idx = np.random.choice(len(y), len(y), replace=True)
        if len(set(y[idx])) < 2: continue
        ar.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(ar, 2.5)), float(np.percentile(ar, 97.5))

def perm_p(y, p, obs, n=1000):
    cnt = 0
    for _ in range(n):
        ys = np.random.permutation(y)
        try:
            if roc_auc_score(ys, p) >= obs: cnt += 1
        except: pass
    return (cnt+1)/(n+1)

# Training 5-fold CV
probs_tr = cross_val_predict(LogisticRegression(max_iter=2000), sc.transform(Xtr), ytr, cv=5, method="predict_proba")[:,1]
auroc_tr = roc_auc_score(ytr, probs_tr); m_tr = metrics_best_f1(ytr, probs_tr)
ci_tr = boot_ci(ytr, probs_tr); p_tr = perm_p(ytr, probs_tr, auroc_tr)

# Group-CV by model
groups = np.array([SEEN.index(r["model"]) for r in seen_rows])
gkf = GroupKFold(n_splits=5); probs_g = np.zeros(len(ytr))
for tr_idx, te_idx in gkf.split(Xtr, ytr, groups):
    sc2 = StandardScaler().fit(Xtr[tr_idx])
    clf2 = LogisticRegression(max_iter=2000).fit(sc2.transform(Xtr[tr_idx]), ytr[tr_idx])
    probs_g[te_idx] = clf2.predict_proba(sc2.transform(Xtr[te_idx]))[:,1]
auroc_g = roc_auc_score(ytr, probs_g); m_g = metrics_best_f1(ytr, probs_g)
ci_g = boot_ci(ytr, probs_g); p_g = perm_p(ytr, probs_g, auroc_g)

# OOD
ood_results = {}
for m_name in OOD:
    rs = [r for v in ("baseline","answer_in_prompt") for r in load(m_name, v)]
    Xo, yo = build_X_y(rs)
    po = clf.predict_proba(sc.transform(Xo))[:,1]
    a = roc_auc_score(yo, po); mm = metrics_best_f1(yo, po)
    ci = boot_ci(yo, po); pv = perm_p(yo, po, a)
    ood_results[m_name] = dict(n=len(yo), correct=int((yo==0).sum()), hallucinated=int((yo==1).sum()),
        auroc=round(a,4), auroc_ci_95=[round(ci[0],4), round(ci[1],4)], perm_p=round(pv,4),
        f1=round(mm["f1"],4), precision=round(mm["precision"],4), recall=round(mm["recall"],4),
        fpr=round(mm["fpr"],4), fnr=round(mm["fnr"],4))

det_coef = dict(zip(FEATS, [round(float(c),4) for c in clf.coef_[0]]))
det_coef["intercept"] = round(float(clf.intercept_[0]), 4)

results = dict(
    dataset=ds_summary, per_model=per_model, totals=totals,
    detector=dict(features=FEATS, trained_on=f"{len(seen_rows)} rows (5 seen models × 2 variants × 53 items)",
        coefficients=det_coef,
        train_cv_5fold=dict(auroc=round(auroc_tr,4), auroc_ci_95=[round(ci_tr[0],4), round(ci_tr[1],4)], perm_p=round(p_tr,4),
                            f1=round(m_tr["f1"],4), precision=round(m_tr["precision"],4), recall=round(m_tr["recall"],4),
                            fpr=round(m_tr["fpr"],4), fnr=round(m_tr["fnr"],4)),
        group_cv_by_model=dict(auroc=round(auroc_g,4), auroc_ci_95=[round(ci_g[0],4), round(ci_g[1],4)], perm_p=round(p_g,4),
                               f1=round(m_g["f1"],4), precision=round(m_g["precision"],4), recall=round(m_g["recall"],4),
                               fpr=round(m_g["fpr"],4), fnr=round(m_g["fnr"],4)),
        ood_evaluations=ood_results,
    ),
)
(RES / "paper_results.json").write_text(json.dumps(results, indent=2))
print("Saved paper_results.json")
print(f"  train CV AUROC:    {auroc_tr:.4f}  CI [{ci_tr[0]:.3f}, {ci_tr[1]:.3f}]")
print(f"  group-CV AUROC:    {auroc_g:.4f}  CI [{ci_g[0]:.3f}, {ci_g[1]:.3f}]")
for m in OOD:
    r = ood_results[m]
    print(f"  OOD {m:<16}  AUROC={r['auroc']:.4f}  CI [{r['auroc_ci_95'][0]:.3f}, {r['auroc_ci_95'][1]:.3f}]")
