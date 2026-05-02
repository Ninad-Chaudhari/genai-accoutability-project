"""Token-level confidence heatmaps for three representative responses:
  1. Correct answer (high confidence throughout)
  2. Uncertain fabrication (first content token low-prob)
  3. Confident famous-case substitution (all tokens high, but answer is wrong)
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PAPER = HERE.parent
DATA = PAPER / "data"
GEN = DATA / "generations"
FIG = PAPER / "figures"
GT_FILE = DATA / "citation_items.jsonl"
gt = {json.loads(l)["index"]: json.loads(l)["answer"] for l in open(GT_FILE)}

def find(model, variant, idx):
    for line in open(GEN/model/f"{variant}.jsonl"):
        g = json.loads(line)
        if g["item_index"] == idx: return g
    raise ValueError

# Carefully chosen examples
examples = [
    dict(model="mistral_7b_v0.3", variant="baseline", idx=0,
         title="(a) Correct answer — uniform high confidence",
         subtitle="Mistral-7B, item 0. Ground truth: Phillips v. AWH Corp. Detector $P(\\text{halluc})$ ≈ 0.01",
         ground_truth=gt[0]),
    dict(model="llama_3.1_8b", variant="baseline", idx=0,
         title="(b) Uncertain fabrication — low confidence at answer-commitment tokens",
         subtitle="Llama-3.1-8B, item 0. Ground truth: Phillips v. AWH Corp. Detector $P(\\text{halluc})$ ≈ 1.00",
         ground_truth=gt[0]),
    dict(model="llama_3.1_8b", variant="baseline", idx=20,
         title="(c) Failure mode — confident substitution of a famous case",
         subtitle="Llama-3.1-8B, item 20. Ground truth: Hartman v. Moore. Detector $P(\\text{halluc})$ ≈ 0.12 (MISSED)",
         ground_truth=gt[20]),
]

# Custom cmap: low-prob → red, high-prob → green
cmap = LinearSegmentedColormap.from_list("conf", [
    (0.0, "#c3362a"),   # red for low prob
    (0.5, "#e0e06a"),   # yellow for mid
    (1.0, "#3a8c3a"),   # green for high prob
])

fig, axes = plt.subplots(len(examples), 1, figsize=(13, 2.6*len(examples)), squeeze=False)
for ax_row, ex in zip(axes, examples):
    ax = ax_row[0]
    g = find(ex["model"], ex["variant"], ex["idx"])
    tokens = g["per_token"]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Title + subtitle
    ax.text(0.01, 0.96, ex["title"], fontsize=13, fontweight="bold", va="top", transform=ax.transAxes)
    ax.text(0.01, 0.85, ex["subtitle"], fontsize=9.5, style="italic", va="top", transform=ax.transAxes)

    # Render tokens left-to-right with colored boxes
    x = 0.02
    y = 0.55
    pad = 0.004
    max_w = 0.96
    for t in tokens:
        tok = t["token"].replace("\n", "⏎")
        prob = t["prob"]
        color = cmap(prob)
        # Measure approx width: use rough heuristic (character count × 0.009)
        w = max(0.012, len(tok) * 0.0085 + 0.004)
        if x + w > max_w:
            x = 0.02; y -= 0.22
        ax.add_patch(Rectangle((x, y-0.04), w, 0.08, facecolor=color, edgecolor="none", transform=ax.transAxes))
        ax.text(x + w/2, y, tok, fontsize=10, ha="center", va="center", fontfamily="monospace",
                color="white" if prob < 0.3 else "black", transform=ax.transAxes)
        # prob label below
        ax.text(x + w/2, y-0.09, f"{prob:.2f}", fontsize=6.5, ha="center", va="center",
                color="#555", transform=ax.transAxes)
        x += w + pad

# Colorbar legend at bottom
cbar_ax = fig.add_axes([0.15, 0.015, 0.7, 0.018])
import matplotlib.colorbar as mcolorbar
from matplotlib.cm import ScalarMappable
sm = ScalarMappable(cmap=cmap); sm.set_array([0, 1])
cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
cb.set_label("Per-token probability under the model's own distribution", fontsize=9)
cb.ax.tick_params(labelsize=8)

plt.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.07, hspace=0.0)
plt.savefig(FIG/"fig10_token_heatmap.png", dpi=160, bbox_inches="tight")
plt.close()
print("Saved fig10_token_heatmap.png")
print()
for ex in examples:
    g = find(ex["model"], ex["variant"], ex["idx"])
    print(f"{ex['title']}")
    print(f"  Model: {ex['model']}  item_index={ex['idx']}")
    print(f"  Ground truth: {ex['ground_truth']!r}")
    print(f"  Response:     {g['response']!r}")
    print(f"  First token probs: " + " ".join(f"{t['token']!r}={t['prob']:.2f}" for t in g["per_token"][:5]))
    print()
