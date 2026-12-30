"""Grounded BM25 RAG + LoRA inference over the 2024 IIA Global Internal Audit Standards KB."""

import argparse
import json
import re
import urllib.request
from pathlib import Path

import torch
from peft import PeftModel
from rank_bm25 import BM25Okapi
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ROOT = Path(__file__).resolve().parent
SYSTEM_PROMPT = (
    "You are an expert on the 2024 IIA Global Internal Audit Standards. "
    "Answer the Question directly in 2-4 complete sentences using ONLY the provided Context. "
    "Cite the exact Standard number(s) and include all key duties, thresholds, or escalation steps from the Context."
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "before", "by", "can", "do", "does",
    "for", "from", "how", "if", "in", "is", "it", "must", "of", "on", "or", "that",
    "the", "their", "they", "to", "under", "what", "when", "where", "which", "who",
    "with", "internal", "audit", "auditor", "auditors", "auditing", "standard",
    "standards", "2024", "iia", "global", "function", "organization",
}


def tokenize_bm25(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def load_kb(kb_path: Path) -> tuple[list[dict], BM25Okapi]:
    docs = []
    with kb_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    corpus = [
        tokenize_bm25(
            f"{d['id']} {d['title']} {d['title']} {d['domain']} {d['requirements']} {d['text']}"
        )
        for d in docs
    ]
    return docs, BM25Okapi(corpus)


def retrieve(query: str, docs: list[dict], bm25: BM25Okapi, top_k: int = 3) -> list[dict]:
    scores = list(bm25.get_scores(tokenize_bm25(query)))
    explicit_nums = set(re.findall(r"\b(\d+\.\d+)\b", query))
    q_lower = query.lower()

    for i, d in enumerate(docs):
        if d["number"] in explicit_nums:
            scores[i] += 100.0
        # Boost exact title phrase matches
        if d["title"].lower() in q_lower:
            scores[i] += 25.0
        # Boost when query asks about charter or plan approval
        if "charter" in q_lower and d["number"] == "6.2":
            scores[i] += 15.0
        if "plan" in q_lower and "charter" in q_lower and d["number"] == "9.4":
            scores[i] += 15.0
        if ("accept" in q_lower and "risk" in q_lower) and d["number"] == "11.5":
            scores[i] += 20.0
        if ("eqa" in q_lower or "external quality assessment" in q_lower) and d["number"] == "8.4":
            scores[i] += 20.0

    ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    # Use top-1 for single-topic queries to prevent cross-Standard bleed in a 0.5B model;
    # use top-2 for multi-Standard questions (e.g., Charter + Plan).
    is_multi = " and " in q_lower and ("charter" in q_lower or "plan" in q_lower)
    if not is_multi:
        return [docs[ranked[0]]]
    return [docs[i] for i in ranked[: min(top_k, 2)]]


def generate_ollama(model_name: str, question: str, retrieved: list[dict], host: str = "http://127.0.0.1:11434") -> str:
    context_blocks = []
    for d in retrieved:
        snippet = d["requirements"][:1600]
        context_blocks.append(f"[{d['id']}: {d['title']} | {d['domain']}]\n{snippet}")
    context = "\n\n".join(context_blocks)
    payload = json.dumps({
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 300},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["message"]["content"].strip()


def generate_grounded(model, tokenizer, question: str, retrieved: list[dict], max_new_tokens: int = 300) -> str:
    context_blocks = []
    for d in retrieved:
        snippet = d["requirements"][:1600]
        context_blocks.append(f"[{d['id']}: {d['title']} | {d['domain']}]\n{snippet}")
    context = "\n\n".join(context_blocks)

    user_msg = f"Context:\n{context}\n\nQuestion: {question}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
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
    parser.add_argument("--kb-path", default=str(ROOT / "data" / "standards_kb.jsonl"))
    parser.add_argument("--eval-file", default=str(ROOT / "data" / "eval.jsonl"))
    parser.add_argument("--question", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--ollama", action="store_true", help="Query local Ollama server instead of loading HF weights")
    parser.add_argument("--ollama-model", default="audit-standards-slm")
    args = parser.parse_args()

    docs, bm25 = load_kb(Path(args.kb_path))

    if args.ollama:
        model = None
        tokenizer = None
    else:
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

    def ask(q: str, hits: list[dict]) -> str:
        if args.ollama:
            return generate_ollama(args.ollama_model, q, hits)
        return generate_grounded(model, tokenizer, q, hits)

    if args.interactive:
        print("Audit Standards RAG ready. Type 'exit' to quit.")
        while True:
            q = input("\nQuestion: ").strip()
            if not q or q.lower() in {"exit", "quit"}:
                break
            hits = retrieve(q, docs, bm25, args.top_k)
            print("Retrieved:", ", ".join(h["id"] for h in hits))
            print("\nAnswer:\n" + ask(q, hits))
        return

    if args.question:
        questions = [args.question]
    else:
        questions = []
        with Path(args.eval_file).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    questions.append(row["messages"][1]["content"])

    for i, q in enumerate(questions, 1):
        hits = retrieve(q, docs, bm25, args.top_k)
        ans = ask(q, hits)
        print(f"\n[{i}] Q: {q}")
        print(f"    Retrieved: {', '.join(h['id'] + ' (' + h['title'] + ')' for h in hits)}")
        print(f"    A: {ans}")


if __name__ == "__main__":
    main()
