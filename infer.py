"""Run inference with the fine-tuned IIA Standards LoRA model (or compare against base)."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ROOT = Path(__file__).resolve().parent
SYSTEM_PROMPT = (
    "You are an expert on the 2024 IIA Global Internal Audit Standards. "
    "Provide accurate, concise, board-ready guidance grounded in the Standards."
)

DEFAULT_QUESTIONS = [
    "What is the cooling-off period before an internal auditor can audit an area they previously managed?",
    "If management refuses to remediate a critical control deficiency and accepts the risk, what is the CAE's duty?",
    "How often must an External Quality Assessment (EQA) be conducted under the 2024 Standards?",
]


def generate_reply(model, tokenizer, question: str, max_new_tokens: int = 220) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", default=str(ROOT / "outputs" / "iia-qwen-0.5b-lora"))
    parser.add_argument("--question", default=None, help="Single question to ask")
    parser.add_argument("--interactive", action="store_true", help="Interactive chat loop")
    args = parser.parse_args()

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=dtype,
        device_map="auto" if use_cuda else None,
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    model.eval()

    if args.interactive:
        print("IIA Standards SLM ready. Type 'exit' to quit.")
        while True:
            q = input("\nQuestion: ").strip()
            if not q or q.lower() in {"exit", "quit"}:
                break
            print("\nAnswer:\n" + generate_reply(model, tokenizer, q))
        return

    questions = [args.question] if args.question else DEFAULT_QUESTIONS
    for i, q in enumerate(questions, 1):
        print(f"\n[{i}] Q: {q}")
        print("A:", generate_reply(model, tokenizer, q))


if __name__ == "__main__":
    main()
