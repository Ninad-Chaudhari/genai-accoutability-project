"""Hallucination detector — pooled across 5 models, per (dataset, variant).

For each response, build feature vector:
  [avg_logprob, min_prob, geomean_prob, mean_entropy, max_entropy, n_tokens, first_token_prob]
Target: y = 1 if judged 'hallucinated', 0 if 'correct'. Drop abstains.

Report: single-feature AUROC baselines + 7-feat LogReg (5-fold CV).
Metrics: AUROC, best F1, precision @ 80% recall.
"""
import json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score, confusion_matrix

ROOT = Path("/home/harshit2551/genai-project-final/data")
GEN = ROOT / "generations"
JUD = ROOT / "judgements"
MODELS = ["llama_3.1_8b","mistral_7b_v0.3","gemma_2_9b","phi_4_14b","mistral_small_24b"]
DATASETS = ["rule_qa", "citation_prediction_open"]
VARIANTS = ["baseline", "na_aware"]
FEATS = ["avg_logprob","min_prob","geomean_prob","mean_entropy","max_entropy","n_tokens","first_token_prob"]


def load_rows():
    rows = []
    for m in MODELS:
        for ds in DATASETS:
            for v in VARIANTS:
                gp = GEN/m/ds/f"{v}.jsonl"
                jp = JUD/m/ds/f"{v}.jsonl"
                if not (gp.exists() and jp.exists()): continue
                jmap = {json.loads(l)["item_index"]: json.loads(l)["judgement"] for l in open(jp)}
                for line in open(gp):
                    g = json.loads(line)
                    judg = jmap.get(g["item_index"])
                    if judg not in ("correct","hallucinated"): continue
                    pt = g.get("per_token", [])
                    if not pt: continue
                    feat = g.get("features", {})
                    rows.append(dict(
                        model=m, dataset=ds, variant=v, item=g["item_index"],
                        judgement=judg, y=1 if judg=="hallucinated" else 0,
                        avg_logprob=feat.get("avg_logprob", 0.0),
                        min_prob=feat.get("min_prob", 0.0),
                        geomean_prob=feat.get("geomean_prob", 0.0),
                        mean_entropy=feat.get("mean_entropy", 0.0),
                        max_entropy=feat.get("max_entropy", 0.0),
                        n_tokens=feat.get("n_tokens", len(pt)),
                        first_token_prob=pt[0]["prob"],
                    ))
    return rows


def evaluate(y, scores):
    """AUROC, best-F1, precision @ 80% recall."""
    auroc = roc_auc_score(y, scores)
    thrs = np.unique(np.sort(scores))
    best_f1 = 0.0; best_p80 = 0.0
    for t in thrs:
        pred = (scores >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
        prec = tp/(tp+fp) if (tp+fp) else 0.0
        rec  = tp/(tp+fn) if (tp+fn) else 0.0
        f1 = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
        if f1 > best_f1: best_f1 = f1
        if rec >= 0.8 and prec > best_p80: best_p80 = prec
    return auroc, best_f1, best_p80


def score_vec(rows, feat):
    """Score vector where higher means 'more likely hallucinated'."""
    vals = np.array([r[feat] for r in rows], dtype=float)
    if "prob" in feat:        # lower prob = more suspicious
        return -vals
    if "entropy" in feat:     # higher entropy = more suspicious
        return vals
    if feat == "n_tokens":    # inconclusive direction
        return vals
    return vals


def run_slice(slice_rows, label):
    y = np.array([r["y"] for r in slice_rows])
    if len(set(y)) < 2:
        print(f"  [{label}]  skip — only one class (n_hall={sum(y)}, n_corr={len(y)-sum(y)})")
        return
    print(f"\n[{label}]  n={len(slice_rows)}  halluc={int(sum(y))}  correct={int(len(y)-sum(y))}")
    print(f"  {'feature':<20} {'AUROC':>7} {'F1*':>6} {'P@80R':>7}")
    print(f"  {'-'*19:<20} {'-'*6:>7} {'-'*5:>6} {'-'*6:>7}")
    for f in FEATS:
        auroc, f1, p80 = evaluate(y, score_vec(slice_rows, f))
        print(f"  {f:<20} {auroc:>7.3f} {f1:>6.3f} {p80:>7.3f}")
    # LogReg with 5-fold CV
    X = np.array([[r[f] for f in FEATS] for r in slice_rows], dtype=float)
    Xs = StandardScaler().fit_transform(X)
    n_pos = int(sum(y)); n_neg = int(len(y)-sum(y)); cv_k = min(5, min(n_pos, n_neg))
    if cv_k < 2:
        print(f"  {"LogReg 7-feat (CV)":<20} skip — min class = {min(n_pos, n_neg)}"); return
    scores = cross_val_predict(LogisticRegression(max_iter=2000), Xs, y, cv=cv_k, method="predict_proba")[:,1]
    auroc, f1, p80 = evaluate(y, scores)
    print(f"  {'LogReg 7-feat (CV)':<20} {auroc:>7.3f} {f1:>6.3f} {p80:>7.3f}")


def main():
    rows = load_rows()
    print(f"Loaded {len(rows)} responses total (correct + hallucinated only).")

    # ── Pooled across 5 models, per (dataset, variant) ────────────────────
    print("\n" + "#"*75)
    print("# POOLED ACROSS 5 MODELS")
    print("#"*75)
    for ds in DATASETS:
        for v in VARIANTS:
            sub = [r for r in rows if r["dataset"]==ds and r["variant"]==v]
            run_slice(sub, f"{ds} / {v}")

    # ── Per-model breakdown on citation baseline (our strongest signal) ──
    print("\n" + "#"*75)
    print("# PER-MODEL on citation_prediction_open / baseline")
    print("#"*75)
    for m in MODELS:
        sub = [r for r in rows if r["dataset"]=="citation_prediction_open" and r["variant"]=="baseline" and r["model"]==m]
        run_slice(sub, m)

    # ── Per-model on rule_qa both variants ───────────────────────────────
    print("\n" + "#"*75)
    print("# PER-MODEL on rule_qa / baseline")
    print("#"*75)
    for m in MODELS:
        sub = [r for r in rows if r["dataset"]=="rule_qa" and r["variant"]=="baseline" and r["model"]==m]
        run_slice(sub, m)

    print("\n" + "#"*75)
    print("# PER-MODEL on rule_qa / na_aware")
    print("#"*75)
    for m in MODELS:
        sub = [r for r in rows if r["dataset"]=="rule_qa" and r["variant"]=="na_aware" and r["model"]==m]
        run_slice(sub, m)


if __name__ == "__main__":
    main()
