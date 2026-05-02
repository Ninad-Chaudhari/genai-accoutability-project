#!/usr/bin/env python3
"""Compute FPR/FNR tradeoff at target recall levels. Writes:
  - results/operating_points.json
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from judge import judge_response

PAPER = HERE.parent
DATA = PAPER / "data"
GEN = DATA / "generations"
RES = PAPER / "results"
gt = {json.loads(l)["index"]: json.loads(l)["answer"]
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
            model=m, variant=v, correct=correct,
            avg_logprob=g["features"].get("avg_logprob", 0),
            n_tokens=len(pt),
            first_token_prob=pt[0]["prob"] if pt else 0,
        ))
    return rows

def at_recall(y, scores, target):
    thrs = np.unique(np.sort(scores))
    best_fpr = 2.0; best = None
    for t in thrs:
        pred = (scores >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
        rec = tp/(tp+fn) if tp+fn else 0
        fpr = fp/(fp+tn) if fp+tn else 0
        if rec >= target and fpr < best_fpr:
            best_fpr = fpr
            prec = tp/(tp+fp) if tp+fp else 0
            best = dict(threshold=float(t), fpr=round(fpr,4), fnr=round(1-rec,4),
                        precision=round(prec,4), recall=round(rec,4),
                        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
    return best

# Train
train_rows = [r for m in SEEN for v in ("baseline","answer_in_prompt") for r in load(m, v)]
Xtr = np.array([[r[f] for f in FEATS] for r in train_rows], dtype=float)
ytr = np.array([0 if r["correct"] else 1 for r in train_rows])
sc = StandardScaler().fit(Xtr); clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)

# Setting 1: 5-fold CV predictions on seen
probs_cv = cross_val_predict(LogisticRegression(max_iter=2000), sc.transform(Xtr), ytr,
                              cv=5, method="predict_proba")[:,1]
# Setting 2: group-CV by model
groups = np.array([SEEN.index(r["model"]) for r in train_rows])
gkf = GroupKFold(n_splits=5); probs_g = np.zeros(len(ytr))
for tr_idx, te_idx in gkf.split(Xtr, ytr, groups):
    sc2 = StandardScaler().fit(Xtr[tr_idx])
    clf2 = LogisticRegression(max_iter=2000).fit(sc2.transform(Xtr[tr_idx]), ytr[tr_idx])
    probs_g[te_idx] = clf2.predict_proba(sc2.transform(Xtr[te_idx]))[:,1]

# Setting 3: OOD
ood_probs = {}
for m in OOD:
    rs = [r for v in ("baseline","answer_in_prompt") for r in load(m, v)]
    Xo = np.array([[r[f] for f in FEATS] for r in rs], dtype=float)
    yo = np.array([0 if r["correct"] else 1 for r in rs])
    ood_probs[m] = (yo, clf.predict_proba(sc.transform(Xo))[:,1])

# Operating points
TARGETS = [0.80, 0.85, 0.90, 0.95, 0.99]
out = {"targets": TARGETS, "settings": {}}
for label, (y, p) in [
    ("train_cv_5fold",          (ytr, probs_cv)),
    ("group_cv_by_model",        (ytr, probs_g)),
    ("ood_qwen2.5_7b",           ood_probs["qwen2.5_7b"]),
    ("ood_gemma_4_e4b",          ood_probs["gemma_4_e4b"]),
    ("ood_olmo2_7b",             ood_probs["olmo2_7b"]),
]:
    out["settings"][label] = {f"recall_{int(t*100)}": at_recall(y, p, t) for t in TARGETS}

(RES/"operating_points.json").write_text(json.dumps(out, indent=2))

# Pretty print
print(f"{'setting':<22} " + " ".join(f"{'r>='+str(int(t*100))+'% FPR':>11}" for t in TARGETS))
print(f"{'':<22} " + " ".join(f"{'(FNR)':>11}" for _ in TARGETS))
print("-" * 100)
for label, settings in out["settings"].items():
    line = f"{label:<22} "
    for t in TARGETS:
        s = settings[f"recall_{int(t*100)}"]
        if s is None:
            line += f"{'unreach':>11} "
        else:
            line += f"{s['fpr']*100:>6.1f}% ({s['fnr']*100:>3.0f}%) "
    print(line)
print(f"\nSaved {RES/'operating_points.json'}")
