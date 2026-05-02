# Unmasking Overconfidence — Paper Package

A three-feature single-forward-pass hallucination detector for legal citation
generation. Self-contained reproducibility package: data, scripts, figures,
metric tables, and LaTeX source.

## Quick compile

```bash
cd paper/
pdflatex main
bibtex main
pdflatex main
pdflatex main   # twice more to resolve cross-references
```

Produces `main.pdf` from `main.tex` + `references.bib` + the included sections.

## Layout

```
paper/
├── main.tex                        preamble + abstract + \input{} for each section
├── references.bib                  BibTeX bibliography (4 entries)
│
├── 00_intro.tex                    §1 Introduction
├── 00b_related.tex                 §2 Related Work
├── 01_data.tex                     §3 Data
├── 02_method.tex                   §4 Method (features, selection, detector, evaluation, stats)
├── 03_results.tex                  §5 Results (headline, operating points, failure modes)
├── 04_discussion.tex               §6 Discussion, Limitations, Conclusion
│
├── data/
│   ├── citation_items.jsonl        53 ground-truth items
│   ├── dataset_manifest.json       provenance
│   ├── generations/                8 models × 2 variants × 53 = 848 responses with per-token probs
│   │   ├── llama_3.1_8b/              (SEEN)
│   │   ├── mistral_7b_v0.3/            (SEEN)
│   │   ├── gemma_2_9b/                 (SEEN)
│   │   ├── phi_4_14b/                  (SEEN)
│   │   ├── mistral_small_24b/          (SEEN)
│   │   ├── qwen2.5_7b/                 (UNSEEN — Alibaba)
│   │   ├── gemma_4_e4b/                (UNSEEN — Google, Apr 2026)
│   │   └── olmo2_7b/                   (UNSEEN — AllenAI)
│   └── judgements/                 per-response correct/hallucinated labels (produced by judge.py)
│
├── scripts/                        13 reproducibility scripts
│   ├── inference_core.py               load HF model, generate with per-token logprobs
│   ├── generate.py                     driver: one model × both variants
│   ├── generate_all.sh                 driver: all 8 models
│   ├── judge.py                        string-match correctness labeling
│   ├── detector.py                     LogReg train/predict/evaluate (standalone CLI)
│   ├── feature_analysis.py             correlations, all-subsets search → figs 5, 6
│   ├── operating_points.py             FPR at recall targets
│   ├── failure_modes.py                top-10 detector misses
│   ├── compute_results.py              main metrics + bootstrap CIs → paper_results.json
│   ├── make_figures.py                 figs 1-4 (feature distributions)
│   ├── make_stats_figures.py           figs 7-9 (bootstrap, permutation, ROC)
│   ├── token_heatmap.py                fig 10 (token-colored examples)
│   └── verify_data.py                  sanity-check counts
│
├── figures/                        10 figures
│   ├── fig1_per_model_accuracy.png           (§3 Data)
│   ├── fig2_response_length.png              (§3 Data)
│   ├── fig3_avg_logprob.png                  (§3 Data)
│   ├── fig4_first_token_prob.png             (§3 Data)
│   ├── fig5_feature_correlation.png          (§4 Method)
│   ├── fig6_subset_auroc.png                 (§4 Method)
│   ├── fig7_bootstrap_auroc.png              (§5 Results)
│   ├── fig8_permutation_null.png             (§5 Results)
│   ├── fig9_roc_curves.png                   (§5 Results)
│   └── fig10_token_heatmap.png               (§5 Results)
│
└── results/                        4 metric tables
    ├── paper_results.json              all headline AUROC + CIs + p-values
    ├── feature_analysis.json           correlations, subset-AUROCs, VIFs
    ├── operating_points.json           FPR at recall targets per evaluation
    └── failure_modes.json              all 57 missed hallucinations
```

## End-to-end reproduce (from scratch, GPU required)

```bash
bash   scripts/generate_all.sh         # ~1h GPU, writes data/generations/*
python scripts/judge.py                # ~1s CPU,  writes data/judgements/*
python scripts/feature_analysis.py     # writes figs 5-6 + feature_analysis.json
python scripts/compute_results.py      # writes paper_results.json
python scripts/operating_points.py     # writes operating_points.json
python scripts/failure_modes.py        # writes failure_modes.json
python scripts/make_figures.py         # writes figs 1-4
python scripts/make_stats_figures.py   # writes figs 7-9
python scripts/token_heatmap.py        # writes fig 10
```

## Analysis-only (data shipped — no GPU needed)

```bash
python scripts/judge.py
python scripts/feature_analysis.py
python scripts/compute_results.py
python scripts/operating_points.py
python scripts/failure_modes.py
python scripts/make_figures.py
python scripts/make_stats_figures.py
python scripts/token_heatmap.py
```

## Headline results (from results/paper_results.json)

| Setting | n | AUROC | 95% CI | perm-p |
|---|---:|---:|---:|---:|
| Training 5-fold CV | 530 | 0.938 | [0.916, 0.956] | <0.001 |
| Group-CV leave-one-model-out | 530 | 0.935 | [0.913, 0.956] | <0.001 |
| Qwen2.5-7B (OOD) | 106 | 0.981 | [0.951, 1.000] | <0.001 |
| Gemma-4-E4B-it (OOD, Apr 2026) | 106 | 0.984 | [0.959, 0.999] | <0.001 |
| OLMo-2-7B (OOD) | 106 | 0.994 | [0.982, 1.000] | <0.001 |

## Detector

3-feature logistic regression (`avg_logprob`, `n_tokens`, `first_token_prob`) with `StandardScaler`.
Coefficients (trained on all 530 seen rows):

| Feature | Coefficient |
|---|---:|
| avg_logprob | −2.313 |
| n_tokens | +1.034 |
| first_token_prob | −1.404 |
| intercept | +1.395 |

Chosen by exhaustive search over all $2^7 - 1 = 127$ non-empty subsets; AUROC peaks at 3 features (0.938) and declines at 7 features (0.918).

## Dependencies

- Python 3.10+
- `torch`, `transformers ≥5.5.0` (required for Gemma-4 support)
- `numpy`, `scipy`, `scikit-learn`, `matplotlib`
- HuggingFace login for gated models (Llama-3.1, Gemma-2)
- For compilation: any TeX Live distribution with `natbib`, `booktabs`, `hyperref`
