"""Merge the LoRA adapter into the base model and write an Ollama Modelfile."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", default=str(ROOT / "outputs" / "iia-qwen-0.5b-lora"))
    parser.add_argument("--merged-dir", default=str(ROOT / "outputs" / "iia-qwen-0.5b-merged"))
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float16, use_kernels=False)
    peft_model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    merged = peft_model.merge_and_unload()

    out = Path(args.merged_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)

    modelfile = out / "Modelfile"
    modelfile.write_text(
        f'FROM {out.as_posix()}\n'
        'SYSTEM "You are an expert on the 2024 IIA Global Internal Audit Standards. Provide accurate, concise, board-ready guidance grounded in the Standards."\n'
        'PARAMETER temperature 0.2\n',
        encoding="utf-8",
    )
    print(f"Merged model saved to {out}")
    print(f"Ollama Modelfile written to {modelfile} (import with: ollama create audit-standards-slm -q int4 -f {modelfile})")


if __name__ == "__main__":
    main()
