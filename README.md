# QLoRA Fine-Tuning of a Small LLM for Text-to-SQL

End-to-end Text-to-SQL pipeline: deterministic dataset preparation (`b-mc2/sql-create-context`), **4-bit NF4 QLoRA** fine-tuning of `Qwen/Qwen2.5-1.5B-Instruct`, **GGUF `Q4_K_M`** quantization (`941 MB`), local CPU serving via **`llama.cpp`**, and automated **SQLite execution + `sqlglot` AST evaluation**.

## 3-Way Benchmark Results (`n = 50` Held-Out Queries)

| Model | Deployment | Valid SQL % | Execution Match % | Normalized AST Match % | Mean Latency (s) |
|---|---|---:|---:|---:|---:|
| `Qwen2.5-1.5B-Base (Q4_K_M)` | Local CPU (`llama.cpp`) | 98.0% | 66.0% | 8.0% | 4.60 |
| `Qwen3.8-27B (Prompted)` | Cloud API (Groq) | 100.0% | 58.0% | 10.0% | 1.31 |
| **`Qwen2.5-1.5B-QLoRA (Q4_K_M)`** | **Local CPU (`llama.cpp`)** | **98.0%** | **84.0%** | **60.0%** | **2.40** |

**Takeaway:** Fine-tuning `Qwen2.5-1.5B-Instruct` on 3,000 schema-grounded SQL examples lifted SQLite Execution Match by **+18 pts** over the base 1.5B model (and **+26 pts** over a zero-shot 27B model) while cutting CPU inference latency nearly in half (`4.60s → 2.40s`).

## Training Summary
- **Method:** 4-bit NF4 QLoRA (`r=16`, `lora_alpha=32`, `18.46M / 1.56B` trainable params = `1.18%`)
- **Dataset:** `b-mc2/sql-create-context` (`3,000` train / `300` val / `200` held-out test, deduplicated on `(context, question)`)
- **Loss:** Train `0.654 → 0.591`, Val `0.648 → 0.616` (`85.25%` mean token accuracy)
- **Quantization:** Merged FP16 → `Q4_K_M` GGUF (`2,945 MiB → 935 MiB`)

## Quick Start

```bash
uv sync
.venv/bin/python -m pytest -v
.venv/bin/python -m src.data_prep
./serving/serve_llamacpp.sh models/qwen2.5-1.5b-sql-q4_k_m.gguf
```
