# CEMS: An Evidence-Guided Multi-Agent Framework for Multidimensional Scoring of Chinese Figurative Language

Official code, compressed experiment caches, held-out predictions, and camera-ready paper artifacts for **CEMS**, pairing trait-specialized descriptive evidence extraction with anchored dual-mode scoring and evidence-quality-aware adaptive fusion.

## Main Results (`CEMS_main.csv` / Table 2)

| Backbone | Method | COGMED MAE ↓ | COGMED ρ ↑ | Wang MAE ↓ | Wang ρ ↑ |
|---|---|---:|---:|---:|---:|
| Qwen3-14B-AWQ | Rubric Only | 0.3710 | 0.4838 | 0.7557 | 0.5940 |
| Qwen3-14B-AWQ | AutoSCORE (V2) | 0.2676 | 0.7201 | 0.5185 | 0.7667 |
| Qwen3-14B-AWQ | RULERS | 0.2796 | 0.7130 | 0.5754 | 0.7143 |
| Qwen3-14B-AWQ | RULERS + Ridge–Quantile | 0.3114 | 0.6950 | 0.6335 | 0.7407 |
| Qwen3-14B-AWQ | MAJ-EVAL (Independent) | 0.3571 | 0.4883 | 0.5921 | 0.6761 |
| Qwen3-14B-AWQ | MAJ-EVAL (Debate) | 0.3711 | 0.4208 | 0.6273 | 0.6169 |
| **Qwen3-14B-AWQ** | **CEMS (Ours)** | **0.2296** | **0.7959** | **0.4881** | **0.7775** |
| **Llama-3.1-8B** | **CEMS (Ours)** | **0.2392** | **0.7743** | **0.5233** | **0.7387** |
| **Mistral-7B-v0.3** | **CEMS (Ours)** | **0.2446** | **0.7603** | **0.5408** | **0.7170** |

Full 3-backbone results across all 7 methods, ablations, cross-model specialist evidence transfers, and training-budget experiments are in [`results/PAPER_TABLES_V2.md`](results/PAPER_TABLES_V2.md) and [`results/PAPER_TABLES_V2.json`](results/PAPER_TABLES_V2.json).

## Repository Structure

```text
CEMS-2026-12-25/
├── CEMS_main.csv                 # Main Table 2 results (3 backbones × 7 methods; MAE, RMSE, ρ, QWK)
├── CEMS_main.tex                 # LaTeX Table 2 snippet
├── SHA256SUMS                    # Checksums for all repository files
├── requirements.txt              # Python dependencies
├── src/
│   ├── evidence_v2_clean.py      # Final unified Evidence + Scoring Agent pipeline
│   ├── evaluate_v2.py            # 5×4 nested CV fusion, dual-logit gate & bootstrap CIs
│   ├── budget_v2.py              # 25% / 50% / 100% training-budget evaluation
│   ├── build_v2_paper_tables.py  # Master table aggregator (PAPER_TABLES_V2.{md,json})
│   ├── fusion_reference.py       # Single-logit gate & k-NN retrieval helpers
│   ├── score_aes.py              # Task loader & SQLite record cache utilities
│   ├── scorer_reference.py       # Reference scorer utilities
│   ├── pack_probabilities.py     # Digit probability packing helper
│   ├── test_v2_offline.py        # Zero-GPU offline unit tests
│   ├── evidence_v2.py            # Early V2 schema verifier (imported by evaluate_v2.py)
│   └── evidence_v2_iter2.py      # Intermediate iteration kept for provenance
├── scripts/
│   ├── serve_gpu1.sh             # Parameterized vLLM server launcher
│   ├── run_cogmed_rerun.sh       # End-to-end COGMED reproduction script (with GPU cleanup)
│   ├── seed_qwen14_clean.py      # Cache seeding helper for Qwen3-14B-AWQ runs
│   ├── seed_mistral_q14ev.py     # Cache seeding helper for specialist-card ablation
│   ├── draw_framework_v2.py      # Generates Figure 1 (framework.pdf)
│   └── draw_results_figs_v2.py   # Generates Figures 2 & 3
├── assets/
│   ├── input/{cogmed,wang}/      # Group-disjoint fold data, budgets, frozen embeddings
│   └── output/{cogmed,wang}/     # Out-of-fold fine-tuned BGE encoder predictions
├── results/
│   ├── PAPER_TABLES_V2.{md,json} # Complete paper tables & statistical intervals
│   ├── audit_and_samples_v2.json # Card quality audit statistics & example cards
│   ├── qwen14_clean_table3_ablation.json
│   ├── qwen14_clean_budgets/     # Table 13 budget summaries & predictions
│   └── v2_*/                     # Held-out predictions (.npz) & JSON reports for all runs
├── caches/                       # Gzipped raw SQLite caches (each < 5 MB; see caches/README.md)
└── paper/
    ├── CEMS_ACL_Long.pdf         # Compiled 4-metric revised ACL long manuscript (16 pages; 8-page main body)
    ├── CEMS_ACL_4metrics_Source.zip # Overleaf-ready LaTeX source bundle (41 files, incl. tables & figure scripts)
    └── src/                      # Extracted LaTeX source, tables, CSV data & PDF figures
```

## Quick Start (Zero-GPU Verification)

```bash
pip install -r requirements.txt

# 1. Run offline schema & verifier unit tests (note: final legacy step checks V1 output/{task}.sqlite, not included in V2)
python3 src/test_v2_offline.py

# 2. Decompress a cached run and re-evaluate 5×4 nested CV fusion on CPU
mkdir -p output_v2/qwen14_clean
gzip -dc caches/qwen14_clean/cogmed.sqlite.gz > output_v2/qwen14_clean/cogmed.sqlite
gzip -dc caches/qwen14_clean/wang.sqlite.gz   > output_v2/qwen14_clean/wang.sqlite
python3 src/evaluate_v2.py --root . --scorer-tag qwen14_clean cogmed wang
```

## Full LLM Inference Reproduction (vLLM)

Requires a single 24 GB GPU (e.g., RTX 4090) and local model weights for `Qwen3-14B-AWQ`, `Llama-3.1-8B-Instruct`, or `Mistral-7B-Instruct-v0.3`:

```bash
export MODEL_DIR=/path/to/Qwen3-14B-AWQ
export PYTHON_BIN=$(which python3)
export CUDA_VISIBLE_DEVICES=0
bash scripts/run_cogmed_rerun.sh
```

Note: In `qwen14_clean_rerun`, an independent greedy-decoding (`temperature=0`) rerun of `Qwen3-14B-AWQ` on COGMED reproduced the identical `98.7%` audit pass rate (`4,638/4,697`) and all Table 3 MAE rows within `0.0004` (`0.2296` vs. `0.2299` for full CEMS).

## Notes on Data & Licensing

- **Model weights** are not included.
- **COGMED** (Huang et al., 2024) and **Wang** (2022) expressions and aggregate human ratings are derived from published academic norming studies. Please verify original dataset licensing terms before redistributing derived files publicly.
- All code and result files were checked to remove private server addresses, credentials, and personal filesystem paths.
