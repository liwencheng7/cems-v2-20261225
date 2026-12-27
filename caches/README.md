# Compressed Raw SQLite Caches

All raw LLM evidence-card extraction (`ext_v2/*`) and anchored scoring outputs (`rubric_digit/*`, `evidence_digit/*`, `rubric_cont/*`, `evidence_cont/*`) are gzip-compressed (`*.sqlite.gz`) so every file stays under 5 MB for GitHub hosting.

## Inventory

| Directory | Contents |
|---|---|
| `qwen14_clean/` | `Qwen3-14B-AWQ` full 5-fold self-extraction & scoring (`cogmed`, `wang`) |
| `qwen14_clean_rerun/` | Independent greedy-decoding reproduction of `Qwen3-14B-AWQ` on `cogmed` |
| `qwen14_clean_budgets/` | `Qwen3-14B-AWQ` 25% / 50% / 100% training-budget caches (`cogmed`, `wang`) |
| `llama8_clean_self/` | `Llama-3.1-8B-Instruct` full 5-fold self-extraction & scoring (`cogmed`, `wang`) |
| `llama8_clean_q14ev/` | `Llama-3.1-8B-Instruct` scorer with `Qwen3-14B-AWQ` audited evidence cards |
| `mistral7_clean_self/` | `Mistral-7B-Instruct-v0.3` full 5-fold self-extraction & scoring (`cogmed`, `wang`) |
| `mistral7_clean_q14ev/` | `Mistral-7B-Instruct-v0.3` scorer with `Qwen3-14B-AWQ` audited evidence cards |

## Decompressing for Zero-GPU Evaluation

```bash
mkdir -p output_v2/qwen14_clean
gzip -dc caches/qwen14_clean/cogmed.sqlite.gz > output_v2/qwen14_clean/cogmed.sqlite
gzip -dc caches/qwen14_clean/wang.sqlite.gz   > output_v2/qwen14_clean/wang.sqlite
python3 src/evaluate_v2.py --root . --scorer-tag qwen14_clean cogmed wang
```
