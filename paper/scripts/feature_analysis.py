#!/usr/bin/env python3
"""Feature correlation + all-subsets AUROC search. Writes:
  - results/feature_analysis.json
  - figures/fig5_feature_correlation.png
  - figures/fig6_subset_auroc.png
"""
import json, sys, itertools
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from judge import judge_response

PAPER = HERE.parent
DATA = PAPER / "data"
GEN = DATA / "generations"
FIG = PAPER / "figures"
RES = PAPER / "results"
FIG.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)

SEEN = ["llama_3.1_8b","mistral_7b_v0.3","gemma_2_9b","phi_4_14b","mistral_small_24b"]
FEATS_ALL = ["avg_logprob","min_prob","geomean_prob","mean_entropy","max_entropy","n_tokens","first_token_prob"]
gt = {json.loads(l)["index"]: json.loads(l)["answer"]
      for l in open(DATA / "citation_items.jsonl")}

def load_seen():
    rows = []
    for m in SEEN:
        for v in ("baseline","answer_in_prompt"):
            for line in open(GEN/m/f"{v}.jsonl"):
                g = json.loads(line)
                pt = g["per_token"]
                correct = (judge_response(g["response"], gt[g["item_index"]]) == "correct")
                row = dict(y=0 if correct else 1)
                for f in FEATS_ALL:
                    if f == "first_token_prob":
                        row[f] = pt[0]["prob"]
                    else:
                        row[f] = g["features"].get(f, 0.0)
                rows.append(row)
    return rows

rows = load_seen()
X = np.array([[r[f] for f in FEATS_ALL] for r in rows], dtype=float)
y = np.array([r["y"] for r in rows])
print(f"Loaded {len(rows)} seen-set rows (correct={int((y==0).sum())}, halluc={int((y==1).sum())})")

# ─── 1. Correlation matrix ─────────────────────────────────────────
corr = np.corrcoef(X.T)
print("\nFeature correlation matrix (Pearson, seen set):")
print("  " + " ".join(f"{f[:10]:>10}" for f in FEATS_ALL))
for i, fi in enumerate(FEATS_ALL):
    print(f"{fi[:10]:<10}" + " ".join(f"{corr[i,j]:>10.2f}" for j in range(len(FEATS_ALL))))

# Label correlations
label_corr = {}
for i, f in enumerate(FEATS_ALL):
    pr, _ = pearsonr(X[:,i], y); sr, _ = spearmanr(X[:,i], y)
    label_corr[f] = dict(pearson=round(float(pr),4), spearman=round(float(sr),4))
print("\nCorrelation with label (y=1 = hallucinated):")
for f in FEATS_ALL:
    print(f"  {f:<20} Pearson {label_corr[f]['pearson']:+.3f}  Spearman {label_corr[f]['spearman']:+.3f}")

# VIF for the 3 selected features
FEATS_SEL = ["avg_logprob","n_tokens","first_token_prob"]
vifs = {}
for f_target in FEATS_SEL:
    other_idx = [FEATS_ALL.index(f) for f in FEATS_SEL if f != f_target]
    y_t = X[:, FEATS_ALL.index(f_target)]
    lr = LinearRegression().fit(X[:, other_idx], y_t); r2 = lr.score(X[:, other_idx], y_t)
    vifs[f_target] = dict(r2=round(float(r2),4), vif=round(float(1/(1-r2)) if r2 < 1 else float("inf"), 4))
print("\nVIF for the 3 selected features:")
for f, v in vifs.items():
    print(f"  {f:<18} R²={v['r2']}  VIF={v['vif']}")

# ─── 2. All-subsets search ─────────────────────────────────────────
results = []
for k in range(1, len(FEATS_ALL)+1):
    for c in itertools.combinations(FEATS_ALL, k):
        X_sub = np.array([[r[f] for f in c] for r in rows], dtype=float)
        Xs = StandardScaler().fit_transform(X_sub)
        probs = cross_val_predict(LogisticRegression(max_iter=2000), Xs, y, cv=5, method="predict_proba")[:,1]
        auroc = roc_auc_score(y, probs)
        results.append(dict(features=list(c), n=len(c), auroc=round(float(auroc), 4)))

results.sort(key=lambda r: -r["auroc"])
print("\nTop 5 feature subsets:")
for r in results[:5]:
    print(f"  n={r['n']}  AUROC={r['auroc']:.4f}  {'+'.join(r['features'])}")
print("\nBottom 5:")
for r in results[-5:]:
    print(f"  n={r['n']}  AUROC={r['auroc']:.4f}  {'+'.join(r['features'])}")

# Best AUROC per subset size
best_by_k = {}
for r in results:
    k = r["n"]
    if k not in best_by_k or r["auroc"] > best_by_k[k]["auroc"]:
        best_by_k[k] = r
print("\nBest AUROC by subset size:")
for k in sorted(best_by_k):
    r = best_by_k[k]
    print(f"  k={k}  AUROC={r['auroc']:.4f}  {'+'.join(r['features'])}")

# ─── 3. Figure 5: correlation heatmap ──────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
ax.set_xticks(range(len(FEATS_ALL))); ax.set_yticks(range(len(FEATS_ALL)))
ax.set_xticklabels(FEATS_ALL, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(FEATS_ALL, fontsize=9)
for i in range(len(FEATS_ALL)):
    for j in range(len(FEATS_ALL)):
        val = corr[i, j]
        color = "white" if abs(val) > 0.6 else "black"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)
plt.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Pairwise Pearson correlation between features (seen set, n=530)")
plt.tight_layout(); plt.savefig(FIG/"fig5_feature_correlation.png", dpi=150, bbox_inches="tight"); plt.close()
print("\nSaved fig5_feature_correlation.png")

# ─── 4. Figure 6: best AUROC by subset size ────────────────────────
fig, ax = plt.subplots(figsize=(8, 4.5))
ks = sorted(best_by_k); aurocs = [best_by_k[k]["auroc"] for k in ks]
ax.plot(ks, aurocs, marker="o", linewidth=2, markersize=8, color="#2a6dba")
for k, a in zip(ks, aurocs):
    ax.annotate(f"{a:.3f}", (k, a), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
# Annotate best subset's features at k=3
best3 = best_by_k[3]
ax.annotate("Selected:\n" + " + ".join(best3["features"]),
            xy=(3, best3["auroc"]), xytext=(3.5, 0.88),
            arrowprops=dict(arrowstyle="->", color="darkred"), fontsize=9, color="darkred")
ax.set_xlabel("Number of features in subset")
ax.set_ylabel("Best 5-fold CV AUROC across all $\\binom{7}{k}$ subsets")
ax.set_title("Feature-subset AUROC ceiling by subset size (127 subsets searched)")
ax.set_ylim(0.55, 0.96); ax.set_xticks(ks); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(FIG/"fig6_subset_auroc.png", dpi=150, bbox_inches="tight"); plt.close()
print("Saved fig6_subset_auroc.png")

# ─── 5. Save JSON ──────────────────────────────────────────────────
out = dict(
    n_rows=len(rows), n_correct=int((y==0).sum()), n_halluc=int((y==1).sum()),
    feature_correlations={FEATS_ALL[i]: {FEATS_ALL[j]: round(float(corr[i,j]),4) for j in range(len(FEATS_ALL))} for i in range(len(FEATS_ALL))},
    label_correlations=label_corr,
    vif_selected=vifs,
    best_by_subset_size={str(k): best_by_k[k] for k in best_by_k},
    top_10_subsets=results[:10],
    bottom_5_subsets=results[-5:],
)
(RES/"feature_analysis.json").write_text(json.dumps(out, indent=2))
print(f"\nSaved {RES/'feature_analysis.json'}")
