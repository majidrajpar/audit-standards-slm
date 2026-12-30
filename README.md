# Audit Standards SLM

**A 531 MB local `Qwen2.5-0.5B` LoRA model paired with a zero-dependency BM25 RAG runner for the 2024 Global Internal Audit Standards.**

---

## Why This Architecture

Small language models (`0.5B` parameters) hallucinate exact Standard numbers and thresholds when queried standalone. Pairing a LoRA-tuned `Qwen2.5-0.5B-Instruct` (`Q8_0` GGUF in Ollama) with deterministic BM25 retrieval over the Standards' **Requirements** and **Essential Conditions** keeps total runtime under ~530 MB with zero cloud data egress.

- **Zero-dependency runtime** — `audit_rag_app.py` uses Python 3.10+ stdlib only (no `torch`, `transformers`, or `pip install` needed to run queries)
- **Consumer-GPU training** — fine-tuned in ~25 minutes on a 4 GB GTX 1650 Ti using `PEFT` LoRA (`r=16`, 1.75% trainable params)
- **CLI + Local Web UI** — interactive terminal mode, single-question CLI, and local HTTP UI at `http://127.0.0.1:8080`
- **Data sovereignty** — confidential audit queries stay strictly on-device

---

## Quick Start (End Users)

Requirements: **Ollama** and **Python 3.10+**.

```bash
# 1. Pull the quantized model from Ollama
ollama pull majid1234/audit-standards-slm

# 2. Clone this repository
git clone https://github.com/majidrajpar/audit-standards-slm.git
cd audit-standards-slm

# 3. Build the local Standards KB from your authorized PDF copy (one-time)
pip install pymupdf
python build_kb.py --pdf /path/to/globalinternalauditstandards_2024january9_editable.pdf

# 4. Run grounded Q&A
python audit_rag_app.py
# Or launch the local Web UI at http://127.0.0.1:8080:
python audit_rag_app.py --web
```

---

## Retraining & Exporting From Source

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt  # plus CUDA PyTorch

# Generate KB + 188-example SFT dataset
python build_kb.py --pdf /path/to/globalinternalauditstandards_2024january9_editable.pdf

# Fine-tune LoRA (tuned for 4 GB VRAM)
python train_lora.py

# Merge adapter into standalone safetensors + Modelfile
python merge_adapter.py
```

---

## Repository Layout

| File | Purpose |
|---|---|
| `audit_rag_app.py` | Zero-dependency stdlib BM25 retriever + CLI & Web UI backed by Ollama |
| `build_kb.py` | Parses the 2024 Standards PDF into `standards_kb.jsonl` and `train.jsonl` |
| `train_lora.py` | LoRA fine-tuning script for `Qwen/Qwen2.5-0.5B-Instruct` |
| `merge_adapter.py` | Merges LoRA weights and writes an Ollama `Modelfile` |
| `rag_infer.py` | Hugging Face / Ollama evaluation runner over `data/eval.jsonl` |
| `data/eval.jsonl` | 6 held-out evaluation questions |
| `tests/test_rag.py` | Unit tests for BM25 tokenization, exact Standard ID boosting, and retrieval |

---

## Tests

```bash
python -m unittest discover -s tests
```

---

## License & Attribution

Code in this repository is licensed under the [MIT License](LICENSE) (Copyright (c) 2026 Majid Mumtaz).

This is an independent engineering project and is not affiliated with, sponsored by, or endorsed by The Institute of Internal Auditors (IIA®). No copyrighted IIA Standards text is redistributed in this repository; users must supply their own authorized copy of the Standards PDF to build the local knowledge base.
