# Audit Standards SLM (`audit-standards-slm`)

A lightweight, locally hosted small language model (`Qwen2.5-0.5B-Instruct` + LoRA, quantized to `Q8_0` GGUF) paired with a zero-dependency BM25 retriever over the 2024 Global Internal Audit Standards.

> **Note:** This is an independent educational/engineering project and is not affiliated with or endorsed by The Institute of Internal Auditors (IIA®). Users must supply their own authorized copy of the Standards PDF to generate `data/standards_kb.jsonl`.

## Quick Start for Users (Ollama + Python Stdlib)

Requirements: **Ollama** and **Python 3.10+** (no `torch`, `transformers`, or `pip install` required to run).

1. **Pull or create the Ollama model:**
   ```bash
   ollama pull majid1234/audit-standards-slm
   # OR locally from the exported Modelfile:
   ollama create audit-standards-slm -f outputs/Modelfile
   ```

2. **Build the local Standards KB (one-time, from your PDF copy):**
   ```bash
   python build_kb.py
   ```

3. **Run grounded Q&A (CLI or Web UI):**
   ```bash
   # Interactive CLI
   python audit_rag_app.py

   # Single question
   python audit_rag_app.py --question "How frequently must an External Quality Assessment (EQA) be conducted?"

   # Local Web UI at http://127.0.0.1:8080
   python audit_rag_app.py --web
   ```

## Why RAG + 0.5B SLM?
A `0.5B` model running standalone will hallucinate exact Standard numbers. Pairing it with deterministic BM25 retrieval in `audit_rag_app.py` keeps the runtime under ~530 MB while grounding every answer in the retrieved Standard's Requirements and Essential Conditions.
