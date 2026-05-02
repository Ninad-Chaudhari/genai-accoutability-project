#!/usr/bin/env python3
"""Generate stats-visualization figures:
  fig7: bootstrap AUROC distribution per setting (5-panel)
  fig8: permutation-null AUROC distribution per setting (5-panel)
  fig9: ROC curves for all 5 settings on one panel
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from detector import load_rows, build_features, train, predict, SEEN, OOD, FEATURES

PAPER = HERE.parent
FIG = PAPER / "figures"
FIG.mkdir(parents=True, exist_ok=True)

np.random.seed(0)

# ── Collect predictions under all 5 settings ──
train_rows = load_rows(SEEN)
X_tr, y_tr = build_features(train_rows)

# Setting 1: 5-fold CV
probs_cv = cross_val_predict(LogisticRegression(max_iter=2000),
                              StandardScaler().fit_transform(X_tr), y_tr,
                              cv=5, method="predict_proba")[:,1]

# Setting 2: Group-CV
groups = np.array([SEEN.index(r["model"]) for r in train_rows])
probs_g = np.zeros(len(y_tr))
gkf = GroupKFold(n_splits=5)
for tr_idx, te_idx in gkf.split(X_tr, y_tr, groups):
    sc2 = StandardScaler().fit(X_tr[tr_idx])
    clf2 = LogisticRegression(max_iter=2000).fit(sc2.transform(X_tr[tr_idx]), y_tr[tr_idx])
    probs_g[te_idx] = clf2.predict_proba(sc2.transform(X_tr[te_idx]))[:,1]

# Train once on full seen for OOD
sc, clf = train(X_tr, y_tr)

ood_results = {}
for m in OOD:
    rs = load_rows([m]); Xo, yo = build_features(rs)
    po = predict(sc, clf, Xo)
    ood_results[m] = (yo, po)

# Assemble all 5 settings
settings = [
    ("Training 5-fold CV\n(530 rows)",       y_tr, probs_cv, "#5b8dd6"),
    ("Group-CV by model\n(530 rows)",         y_tr, probs_g,  "#e0843a"),
    ("Qwen2.5-7B (OOD)\n(106 rows)",          *ood_results["qwen2.5_7b"],  "#52a152"),
    ("Gemma-4-E4B-it (OOD)\n(106 rows)",      *ood_results["gemma_4_e4b"], "#c45454"),
    ("OLMo-2-7B (OOD)\n(106 rows)",           *ood_results["olmo2_7b"],    "#7d529e"),
]
# re-pack: the tuple unpacking above flattens OOD tuples wrong — fix:
settings = [
    ("Training 5-fold CV\n(530 rows)",       y_tr, probs_cv, "#5b8dd6"),
    ("Group-CV by model\n(530 rows)",         y_tr, probs_g,  "#e0843a"),
    ("Qwen2.5-7B (OOD)\n(106 rows)",          ood_results["qwen2.5_7b"][0],  ood_results["qwen2.5_7b"][1],  "#52a152"),
    ("Gemma-4-E4B-it (OOD)\n(106 rows)",      ood_results["gemma_4_e4b"][0], ood_results["gemma_4_e4b"][1], "#c45454"),
    ("OLMo-2-7B (OOD)\n(106 rows)",           ood_results["olmo2_7b"][0],    ood_results["olmo2_7b"][1],    "#7d529e"),
]

# ── Figure 7: bootstrap AUROC distribution ──
fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=False)
for ax, (label, y, p, color) in zip(axes, settings):
    observed = roc_auc_score(y, p)
    boots = []
    for _ in range(1000):
        idx = np.random.choice(len(y), len(y), replace=True)
        if len(set(y[idx])) < 2: continue
        boots.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(boots, 2.5), np.percentile(boots, 97.5)
    ax.hist(boots, bins=30, color=color, alpha=0.7, edgecolor="black", linewidth=0.3)
    ax.axvline(observed, color="black", linewidth=2, label=f"observed = {observed:.3f}")
    ax.axvline(lo, color="gray", linestyle="--", linewidth=1.3, label=f"95% CI [{lo:.3f}, {hi:.3f}]")
    ax.axvline(hi, color="gray", linestyle="--", linewidth=1.3)
    ax.set_xlabel("AUROC on bootstrap resample")
    ax.set_title(label, fontsize=10)
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Count (1000 bootstrap resamples)")
plt.suptitle("Bootstrap distribution of AUROC under each evaluation setting (1000 resamples)", fontsize=11, y=1.03)
plt.tight_layout()
plt.savefig(FIG/"fig7_bootstrap_auroc.png", dpi=140, bbox_inches="tight")
plt.close()
print("Saved fig7_bootstrap_auroc.png")

# ── Figure 8: permutation-null distribution ──
fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=False)
for ax, (label, y, p, color) in zip(axes, settings):
    observed = roc_auc_score(y, p)
    perms = []
    for _ in range(1000):
        ys = np.random.permutation(y)
        try: perms.append(roc_auc_score(ys, p))
        except: pass
    ax.hist(perms, bins=30, color=color, alpha=0.5, edgecolor="black", linewidth=0.3, label="1000 label shuffles")
    ax.axvline(observed, color="red", linewidth=2.5, label=f"observed = {observed:.3f}")
    ax.axvline(0.5, color="gray", linestyle=":", linewidth=1)
    p_val = (sum(1 for v in perms if v >= observed) + 1) / (len(perms) + 1)
    ax.text(0.95, 0.95, f"$p$ < {1/(len(perms)+1):.3f}" if p_val <= 1/(len(perms)+1) else f"$p$ = {p_val:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=11,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="red", alpha=0.9))
    ax.set_xlabel("AUROC on permuted labels")
    ax.set_title(label, fontsize=10)
    ax.legend(loc="upper left", fontsize=7)
    ax.set_xlim(0.3, 1.02)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Count (1000 permutations)")
plt.suptitle("Permutation null distribution of AUROC vs.\\ observed (1000 shuffles)", fontsize=11, y=1.03)
plt.tight_layout()
plt.savefig(FIG/"fig8_permutation_null.png", dpi=140, bbox_inches="tight")
plt.close()
print("Saved fig8_permutation_null.png")

# ── Figure 9: ROC curves on one panel ──
plt.figure(figsize=(7, 6))
for label, y, p, color in settings:
    fpr, tpr, _ = roc_curve(y, p)
    auroc = roc_auc_score(y, p)
    plt.plot(fpr, tpr, color=color, linewidth=2,
             label=f"{label.replace(chr(10),' — ')}: AUROC = {auroc:.3f}")
plt.plot([0,1],[0,1],"k--",alpha=0.5,label="chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC curves across all 5 evaluation settings")
plt.legend(loc="lower right", fontsize=8)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG/"fig9_roc_curves.png", dpi=140, bbox_inches="tight")
plt.close()
print("Saved fig9_roc_curves.png")

print(f"\nAll stats figures saved to {FIG}")
