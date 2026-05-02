# Is Your LLM High?

**Detecting Hallucinations in Legal AI Through Token-Level Confidence**

A three-feature, single-forward-pass hallucination detector for legal citation generation. Trained on 5 open-weight LLMs, generalizes to 3 unseen ones at AUROC 0.98+.

> Master's thesis · NYU · Ninad Chaudhari · `nac8810@nyu.edu`

---

## TL;DR

Legal LLMs fabricate case names. Existing detectors are expensive (SelfCheckGPT needs 20 forward passes; semantic entropy needs 5–10) or non-transferable (probes need retraining per model). We show that **three numbers computed at zero marginal compute** during greedy decoding — `avg_logprob`, `n_tokens`, `first_token_prob` — fed into a logistic regression, detect hallucinated case-name generations at:

| Setting | n | AUROC | 95% CI | p |
|---|---:|---:|---:|---:|
| Training 5-fold CV (5 seen models) | 530 | 0.938 | [0.916, 0.956] | <0.001 |
| Group-CV by model (leave-one-out) | 530 | 0.935 | [0.913, 0.956] | <0.001 |
| **Qwen2.5-7B (unseen)** | 106 | **0.981** | [0.951, 1.000] | <0.001 |
| **Gemma-4-E4B-it (unseen, Apr 2026)** | 106 | **0.984** | [0.959, 0.999] | <0.001 |
| **OLMo-2-7B (unseen)** | 106 | **0.994** | [0.982, 1.000] | <0.001 |

The detector is intentionally narrow: it works on short factual-recall tasks (the LegalBench `citation_prediction_open` benchmark, 53 items). Its dominant failure mode is *confident substitution of famous SCOTUS cases* (e.g. "Anderson v. Liberty Lobby" for an unrelated circuit-court case) — characterized in the paper.

## Repo layout

```
.
├── paper/                          Self-contained reproducibility package
│   ├── main.tex                    Final LaTeX paper
│   ├── README.md                   How to reproduce inside paper/
│   ├── data/, scripts/, figures/, results/
│   └── 00_intro.tex … 04_discussion.tex, references.bib
│
├── data/                           Full original generations (citation + rule_qa + halluc_heads)
├── model-inference/                Reusable HF model load / generate-with-logprobs module
│
├── (development scripts at root)
├── fetch_data.py                   Download HF datasets
├── generate_all.py                 Generation pipeline on rule_qa + citation
├── generate_answer_in_prompt.py    Generation with answer-in-prompt variant
├── judge_correctness.py            Correctness labeling
├── detector.py                     Detector module
├── citation_detector.py            127-subset feature search
├── citation_detector_strict.py     Group-CV + held-out test
├── end_to_end_test.py              Single-question demo
└── qwen_ood_test.py / gemma4_ood_test.py / olmo_ood_test.py
```

## Quick start (analysis-only, no GPU)

The clean reproducibility package lives in `paper/`:

```bash
cd paper/
python scripts/judge.py
python scripts/feature_analysis.py
python scripts/compute_results.py
python scripts/operating_points.py
python scripts/failure_modes.py
python scripts/make_figures.py
python scripts/make_stats_figures.py
python scripts/token_heatmap.py
```

All scripts read shipped `data/generations/` and write to `figures/` and `results/`.

## Compile the paper

```bash
cd paper/
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Or upload `paper/` as a project to Overleaf and set `main.tex` as the main file.

## Reproduce from scratch (requires GPU)

```bash
cd paper/
bash scripts/generate_all.sh    # ~1h GPU, generates all 848 responses
# then run the analysis scripts above
```

Generation config: greedy decoding, `torch.manual_seed(0)`, `max_new_tokens=40`, single CUDA device, native fp16/bf16 (no quantization).

## Models evaluated

**Seen (used to train and cross-validate the detector):**
- Llama-3.1-8B-Instruct (Meta)
- Mistral-7B-Instruct-v0.3 (Mistral)
- Gemma-2-9B-it (Google)
- Phi-4 (Microsoft)
- Mistral-Small-24B-Instruct-2501 (Mistral)

**Unseen (held out for OOD evaluation):**
- Qwen2.5-7B-Instruct (Alibaba)
- Gemma-4-E4B-it (Google, April 2026)
- OLMo-2-7B-Instruct (AllenAI)

## Detector

```
P(hallucinated | x) = σ(w · z + b)

where z = StandardScaler-normalized [avg_logprob, n_tokens, first_token_prob]
and w = [-2.313, +1.034, -1.404], b = +1.395
```

That's the whole detector. `detector.py` exposes it as a CLI.

## Dependencies

- Python 3.10+
- `torch`, `transformers ≥ 5.5.0` (required for Gemma-4 support)
- `numpy`, `scipy`, `scikit-learn`, `matplotlib`
- HuggingFace login for gated models (Llama, Gemma)

## Citation

```
Chaudhari, N. (2026). Is Your LLM High? Detecting Hallucinations in Legal AI
Through Token-Level Confidence. Master's thesis, New York University.
```

## License

MIT. See [LICENSE](LICENSE).
