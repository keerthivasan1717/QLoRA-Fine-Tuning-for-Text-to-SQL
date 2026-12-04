# QLoRA Fine-Tuning of a Small LLM for Text-to-SQL

End-to-end Text-to-SQL pipeline: deterministic dataset preparation (`b-mc2/sql-create-context`), **4-bit NF4 QLoRA** fine-tuning of `Qwen/Qwen2.5-1.5B-Instruct`, **GGUF `Q4_K_M`** quantization, local CPU serving via **`llama.cpp`**, and automated **SQLite execution + `sqlglot` AST evaluation**.

## Structure
- `src/data_prep.py`: Deduplicates & splits `b-mc2/sql-create-context` into `train` (3,000), `val` (300), and held-out `test` (200) in ChatML format.
- `train/qlora_kaggle.py` & `KAGGLE_INSTRUCTIONS.md`: 4-bit NF4 QLoRA (`r=16, alpha=32`) training + LoRA merge + GGUF `Q4_K_M` export.
- `serving/serve_llamacpp.sh`: Local `llama-server` OpenAI-compatible endpoint on CPU.
- `src/eval_sql.py` & `src/evaluate.py`: Evaluates `Valid SQL %` (in-memory SQLite execution against schema), `Normalized AST Match %` (`sqlglot`), and latency.

## Quick Start

```bash
uv sync
.venv/bin/python -m pytest -v
.venv/bin/python -m src.data_prep
```

