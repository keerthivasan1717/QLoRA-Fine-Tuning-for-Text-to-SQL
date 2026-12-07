# Changelog

## v0.1.0
- Deduplicated `b-mc2/sql-create-context` splits (`3,000` train / `300` val / `200` test)
- 4-bit NF4 QLoRA training of `Qwen2.5-1.5B-Instruct` + `Q4_K_M` GGUF export (`941 MB`)
- Local `llama.cpp` server (`serving/serve_llamacpp.sh`) and SQLite-validated CLI (`src/cli.py`)
- 3-way benchmark (`84.0%` SQLite Execution Match vs `66.0%` Base 1.5B vs `58.0%` Prompted 27B)
