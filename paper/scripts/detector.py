#!/usr/bin/env python3
"""Detector module — trains and applies the 3-feature LogReg.

As a library:
    from detector import load_rows, build_features, train, predict, evaluate
    rows = load_rows(["llama_3.1_8b", ...])
    y, X = build_features(rows)
    scaler, clf = train(X, y)
    probs = predict(scaler, clf, X_test)
    metrics = evaluate(y_test, probs)

As a CLI:
    python3 detector.py --train_on seen --test_on ood
    python3 detector.py --train_on seen --test_on qwen2.5_7b
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from judge import judge_response

PAPER = HERE.parent
DATA = PAPER / "data"
GEN = DATA / "generations"

SEEN = ["llama_3.1_8b","mistral_7b_v0.3","gemma_2_9b","phi_4_14b","mistral_small_24b"]
OOD  = ["qwen2.5_7b","gemma_4_e4b","olmo2_7b"]
FEATURES = ["avg_logprob", "n_tokens", "first_token_prob"]

_gt = {json.loads(l)["index"]: json.loads(l)["answer"]
       for l in open(DATA / "citation_items.jsonl")}


def load_rows(models, variants=("baseline","answer_in_prompt")):
    """Load all generation rows for the given models, labeled via judge.py."""
    rows = []
    for m in models:
        for v in variants:
            for line in open(GEN/m/f"{v}.jsonl"):
                g = json.loads(line)
                pt = g.get("per_token", [])
                if not pt: continue
                correct = (judge_response(g["response"], _gt[g["item_index"]]) == "correct")
                rows.append(dict(
                    model=m, variant=v, item_index=g["item_index"],
                    y=0 if correct else 1,
                    avg_logprob=g["features"].get("avg_logprob", 0.0),
                    n_tokens=len(pt),
                    first_token_prob=pt[0]["prob"],
                    response=g["response"],
                ))
    return rows


def build_features(rows, features=FEATURES):
    X = np.array([[r[f] for f in features] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows])
    return X, y


def train(X, y):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(X), y)
    return sc, clf


def predict(scaler, clf, X):
    return clf.predict_proba(scaler.transform(X))[:, 1]


def evaluate(y, probs):
    """AUROC + best-F1 operating-point stats."""
    auroc = float(roc_auc_score(y, probs))
    thrs = np.unique(np.sort(probs))
    best = dict(f1=0.0, precision=0, recall=0, fpr=0, fnr=0, threshold=0)
    for t in thrs:
        pred = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
        prec = tp/(tp+fp) if tp+fp else 0
        rec  = tp/(tp+fn) if tp+fn else 0
        f1 = 2*prec*rec/(prec+rec) if prec+rec else 0
        if f1 > best["f1"]:
            best = dict(f1=float(f1), precision=float(prec), recall=float(rec),
                        fpr=float(fp/(fp+tn) if fp+tn else 0),
                        fnr=float(fn/(fn+tp) if fn+tp else 0),
                        threshold=float(t),
                        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
    return dict(auroc=auroc, **best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_on", default="seen", help="'seen' or comma-separated model short-names")
    ap.add_argument("--test_on", default="ood", help="'seen', 'ood', or a model short-name")
    args = ap.parse_args()

    def resolve(spec):
        if spec == "seen": return SEEN
        if spec == "ood":  return OOD
        return spec.split(",")

    train_models = resolve(args.train_on)
    test_models = resolve(args.test_on)

    print(f"Train on: {train_models}")
    print(f"Test on:  {test_models}")

    train_rows = load_rows(train_models)
    X_tr, y_tr = build_features(train_rows)
    sc, clf = train(X_tr, y_tr)

    coefs = dict(zip(FEATURES, [round(float(c),4) for c in clf.coef_[0]]))
    coefs["intercept"] = round(float(clf.intercept_[0]),4)
    print(f"Trained on {len(train_rows)} rows.  Coefficients:")
    for k, v in coefs.items():
        print(f"  {k:<20} {v:>+.4f}")

    test_rows = load_rows(test_models)
    X_te, y_te = build_features(test_rows)
    probs = predict(sc, clf, X_te)
    m = evaluate(y_te, probs)

    print(f"\nEvaluated on {len(test_rows)} rows.")
    print(f"  AUROC      = {m['auroc']:.4f}")
    print(f"  Best F1    = {m['f1']:.4f}  at threshold {m['threshold']:.4f}")
    print(f"  Precision  = {m['precision']:.4f}")
    print(f"  Recall     = {m['recall']:.4f}")
    print(f"  FPR        = {m['fpr']:.4f}")
    print(f"  FNR        = {m['fnr']:.4f}")
    print(f"  TP/FP/FN/TN = {m['tp']}/{m['fp']}/{m['fn']}/{m['tn']}")


if __name__ == "__main__":
    main()
