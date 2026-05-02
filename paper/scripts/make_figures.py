#!/usr/bin/env python3
"""Generate paper figures 1-4. Uses judge.py for correctness labels."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from judge import judge_response

PAPER = HERE.parent
DATA = PAPER / "data"
GEN = DATA / "generations"
FIG = PAPER / "figures"
FIG.mkdir(parents=True, exist_ok=True)

gt = {json.loads(l)["index"]: json.loads(l)["answer"]
      for l in open(DATA / "citation_items.jsonl")}

SEEN = ["llama_3.1_8b","mistral_7b_v0.3","gemma_2_9b","phi_4_14b","mistral_small_24b"]
OOD  = ["qwen2.5_7b","gemma_4_e4b","olmo2_7b"]
ALL_M = SEEN + OOD
LABELS = {
    "llama_3.1_8b":"Llama-3.1-8B","mistral_7b_v0.3":"Mistral-7B","gemma_2_9b":"Gemma-2-9B",
    "phi_4_14b":"Phi-4","mistral_small_24b":"Mistral-24B",
    "qwen2.5_7b":"Qwen2.5-7B","gemma_4_e4b":"Gemma-4-E4B","olmo2_7b":"OLMo-2-7B",
}

def load(m, v):
    rows = []
    for line in open(GEN / m / f"{v}.jsonl"):
        g = json.loads(line)
        pt = g["per_token"]
        correct = (judge_response(g["response"], gt[g["item_index"]]) == "correct")
        rows.append(dict(
            correct=correct, n_tokens=len(pt),
            avg_logprob=g["features"].get("avg_logprob", 0),
            first_token_prob=pt[0]["prob"] if pt else 0,
        ))
    return rows

# FIG 1
plt.figure(figsize=(10,5))
acc_bl, acc_ap = [], []
for m in ALL_M:
    bl = load(m, "baseline"); ap = load(m, "answer_in_prompt")
    acc_bl.append(sum(r["correct"] for r in bl)/len(bl)*100)
    acc_ap.append(sum(r["correct"] for r in ap)/len(ap)*100)
x = np.arange(len(ALL_M)); w = 0.38
b1 = plt.bar(x - w/2, acc_bl, w, label="Baseline (no hint)", color="#c45454", edgecolor="black", linewidth=0.5)
b2 = plt.bar(x + w/2, acc_ap, w, label="Answer-in-prompt", color="#4f7ec9", edgecolor="black", linewidth=0.5)
plt.axvline(x=4.5, color="gray", linestyle="--", alpha=0.6)
plt.text(2, 105, "Seen models", ha="center", fontsize=10, style="italic")
plt.text(6, 105, "Unseen (OOD)", ha="center", fontsize=10, style="italic")
plt.xticks(x, [LABELS[m] for m in ALL_M], rotation=20, ha="right")
plt.ylabel("Accuracy (%)")
plt.title("Per-model accuracy on citation_prediction_open (53 items)")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False)
plt.ylim(0, 115)
for bar, v in zip(b1, acc_bl): plt.text(bar.get_x()+bar.get_width()/2, v+1.5, f"{v:.0f}%", ha="center", fontsize=8)
for bar, v in zip(b2, acc_ap): plt.text(bar.get_x()+bar.get_width()/2, v+1.5, f"{v:.0f}%", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig(FIG/"fig1_per_model_accuracy.png", dpi=150, bbox_inches="tight"); plt.close()
print("Saved fig1_per_model_accuracy.png")

def save_hist(key_fn, bins, title, xlabel, fname):
    plt.figure(figsize=(9, 4.5))
    all_c, all_h = [], []
    for m in ALL_M:
        for v in ("baseline","answer_in_prompt"):
            for r in load(m, v):
                (all_c if r["correct"] else all_h).append(key_fn(r))
    plt.hist(all_c, bins=bins, alpha=0.65, label=f"Correct (n={len(all_c)})", color="#4f9e4f", edgecolor="black", linewidth=0.4)
    plt.hist(all_h, bins=bins, alpha=0.65, label=f"Hallucinated (n={len(all_h)})", color="#c45454", edgecolor="black", linewidth=0.4)
    plt.xlabel(xlabel); plt.ylabel("Frequency"); plt.title(title); plt.legend()
    plt.tight_layout(); plt.savefig(FIG/fname, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved {fname}")

save_hist(lambda r: r["n_tokens"], np.arange(0, 45, 2),
          "Response length by correctness (all 848 responses)", "Response length (tokens)",
          "fig2_response_length.png")
save_hist(lambda r: r["avg_logprob"], np.linspace(-1.3, 0.02, 40),
          "avg_logprob distribution by correctness (all 848 responses)",
          "Average log-probability (per-token, aggregated over response)",
          "fig3_avg_logprob.png")
save_hist(lambda r: r["first_token_prob"], np.linspace(0, 1, 30),
          "first_token_prob distribution by correctness (all 848 responses)",
          "Probability of the first generated token",
          "fig4_first_token_prob.png")

print(f"\nAll figures saved to {FIG}")
