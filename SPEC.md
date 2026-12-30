# iia-slm Spec

## Goal
Fine-tune `Qwen/Qwen2.5-0.5B-Instruct` with LoRA on the 2024 IIA Global Internal Audit Standards (5 Domains, 15 Principles, core Standards, and applied CAE/IA judgment scenarios).

## Hardware Target
- GPU: NVIDIA GeForce GTX 1650 Ti with Max-Q Design (4 GB VRAM)
- System RAM: 16 GB
- Python: 3.12 (`.venv`) with PyTorch CUDA

## Architecture
- `data/train.jsonl` & `data/eval.jsonl`: Chat-formatted (`messages` list with `system`, `user`, `assistant`) instruction-tuning examples.
- `train_lora.py`: LoRA (`r=16, lora_alpha=32`, attention + MLP projections) using `transformers`, `peft`, `trl` (`SFTTrainer`), `fp16=True`, `gradient_checkpointing=True`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `max_length=512`.
- `infer.py`: Loads base model + LoRA adapter from `outputs/iia-qwen-0.5b-lora` and runs evaluation prompts or interactive chat.
- `merge_adapter.py`: Merges LoRA weights into base model (`outputs/iia-qwen-0.5b-merged`) and writes an Ollama `Modelfile`.
