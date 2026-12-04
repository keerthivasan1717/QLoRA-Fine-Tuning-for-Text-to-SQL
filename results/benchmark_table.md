# Text-to-SQL 3-Way Benchmark Results (`n = 50` Held-Out Queries)

| Model | Deployment | Valid SQL % | Execution Match % | Normalized AST Match % | Mean Latency (s) |
|---|---|---:|---:|---:|---:|
| `Qwen2.5-1.5B-Base (Q4_K_M)` | Local CPU (`llama.cpp`) | 98.0% | 66.0% | 8.0% | 4.60 |
| `Qwen3.8-27B (Prompted)` | Cloud API (Groq) | 100.0% | 58.0% | 10.0% | 1.31 |
| **`Qwen2.5-1.5B-QLoRA (Q4_K_M)`** | **Local CPU (`llama.cpp`)** | **98.0%** | **84.0%** | **60.0%** | **2.40** |
