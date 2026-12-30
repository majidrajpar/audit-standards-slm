# Current State (updated 2026-12-30)

## Snapshot
`iia-slm` — Published `majid1234/audit-standards-slm` (`531 MB`, `Q8_0` GGUF) on `ollama.com`, paired with zero-dependency BM25 RAG app `audit_rag_app.py`.

## Done
- Built & fine-tuned `Qwen2.5-0.5B-Instruct` LoRA on 188 examples from the 2024 Global Internal Audit Standards
- Exported `Q8_0` GGUF and pushed to `https://ollama.com/majid1234/audit-standards-slm`
- Built and verified `audit_rag_app.py` (Python stdlib-only CLI + Web UI)

## In Progress
- None

## Next Step
- Optionally add a model card/description on `https://ollama.com/majid1234/audit-standards-slm` noting it is intended to be paired with `audit_rag_app.py`
