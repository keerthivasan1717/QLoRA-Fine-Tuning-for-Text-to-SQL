# Step-by-Step Kaggle QLoRA Training Instructions

Because your local machine is CPU-only (`7.6 GiB` RAM), QLoRA 4-bit training runs on Kaggle's free GPU and exports a single `~1.0 GB` GGUF file that runs fast locally on CPU via `llama.cpp`.

## 1. Prepare Splits Locally
```bash
cd /media/keerthivasan/NewVolume2/portf/03-qlora-small-llm
.venv/bin/python -m src.data_prep
```
This creates `data/train.jsonl` (3,000 rows), `data/val.jsonl` (300 rows), and `data/test.jsonl` (200 held-out rows).

## 2. Upload Splits to Kaggle
1. Go to **kaggle.com → Datasets → New Dataset**.
2. Upload `data/train.jsonl` and `data/val.jsonl`.
3. Name the dataset **`sql-splits`** (so paths match `/kaggle/input/sql-splits/train.jsonl` and `val.jsonl`).

## 3. Run QLoRA Notebook on Kaggle
1. Create a **New Notebook** on Kaggle.
2. In the right sidebar:
   - **Accelerator:** `GPU T4 x2` (or `GPU P100`)
   - **Internet:** `ON`
   - **Add Input:** Attach your `sql-splits` dataset.
3. Cell 1 (install training deps):
   ```bash
   !pip install -q bitsandbytes peft trl accelerate transformers datasets gguf
   ```
4. Cell 2: Paste and run the contents of `train/qlora_kaggle.py`.
   - Training 3,000 rows for 1 epoch takes **~12–15 minutes** on a T4.
   - It automatically merges the LoRA adapter and quantizes to `/kaggle/working/qwen2.5-1.5b-sql-q4_k_m.gguf`.

## 4. Download & Serve Locally
1. Download `qwen2.5-1.5b-sql-q4_k_m.gguf` into `03-qlora-small-llm/models/`.
2. Start `llama.cpp` server locally:
   ```bash
   ./serving/serve_llamacpp.sh models/qwen2.5-1.5b-sql-q4_k_m.gguf
   ```
3. Benchmark all 3 models on `data/test.jsonl`:
   ```bash
   .venv/bin/python -m src.evaluate --base-url http://127.0.0.1:8080/v1 --label "Qwen2.5-1.5B-QLoRA"
   ```

