"""Zero-dependency Audit Standards RAG runner (CLI + Web UI) backed by Ollama.

Requires only Python 3.10+ (stdlib only) and a running Ollama server with `audit-standards-slm`.
"""

import argparse
import html
import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_KB = ROOT / "data" / "standards_kb.jsonl"

SYSTEM_PROMPT = (
    "You are an expert on the 2024 Global Internal Audit Standards. "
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


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


class SimpleBM25:
    """Pure-Python BM25Okapi over Standards KB (zero third-party dependencies)."""

    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.tf: list[Counter[str]] = []
        self.df: Counter[str] = Counter()
        lengths = []
        for d in docs:
            toks = tokenize(
                f"{d['id']} {d['title']} {d['title']} {d['domain']} {d['requirements']} {d['text']}"
            )
            counts = Counter(toks)
            self.tf.append(counts)
            self.df.update(counts.keys())
            lengths.append(len(toks))
        self.avgdl = sum(lengths) / max(len(lengths), 1)
        self.lengths = lengths
        self.n = len(docs)

    def scores(self, query: str) -> list[float]:
        q_tokens = tokenize(query)
        out = [0.0] * self.n
        for term in q_tokens:
            df = self.df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((self.n - df + 0.5) / (df + 0.5) + 1.0)
            for i in range(self.n):
                f = self.tf[i].get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                out[i] += idf * (f * (self.k1 + 1)) / denom
        return out


def load_kb(kb_path: Path) -> tuple[list[dict], SimpleBM25]:
    docs = []
    with kb_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs, SimpleBM25(docs)


def retrieve(query: str, docs: list[dict], bm25: SimpleBM25, top_k: int = 2) -> list[dict]:
    scores = bm25.scores(query)
    explicit_nums = set(re.findall(r"\b(\d+\.\d+)\b", query))
    q_lower = query.lower()

    for i, d in enumerate(docs):
        if d["number"] in explicit_nums:
            scores[i] += 100.0
        if d["title"].lower() in q_lower:
            scores[i] += 25.0
        if "charter" in q_lower and d["number"] == "6.2":
            scores[i] += 15.0
        if "plan" in q_lower and "charter" in q_lower and d["number"] == "9.4":
            scores[i] += 15.0
        if ("accept" in q_lower and "risk" in q_lower) and d["number"] == "11.5":
            scores[i] += 20.0
        if ("eqa" in q_lower or "external quality assessment" in q_lower) and d["number"] == "8.4":
            scores[i] += 20.0

    ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    is_multi = " and " in q_lower and ("charter" in q_lower or "plan" in q_lower)
    if not is_multi:
        return [docs[ranked[0]]]
    return [docs[i] for i in ranked[: min(top_k, 2)]]


def ask_ollama(model_name: str, question: str, retrieved: list[dict], host: str) -> str:
    context_blocks = [
        f"[{d['id']}: {d['title']} | {d['domain']}]\n{d['requirements'][:1600]}"
        for d in retrieved
    ]
    payload = json.dumps({
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{chr(10).join(context_blocks)}\n\nQuestion: {question}"},
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 300},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["message"]["content"].strip()


HTML_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Audit Standards SLM</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;max-width:780px;margin:40px auto;padding:0 16px;background:#f8fafc;color:#0f172a}
h1{font-size:1.35rem;margin-bottom:4px}p.sub{color:#475569;margin-top:0;font-size:.9rem}
form{display:flex;gap:8px;margin:18px 0}input[type=text]{flex:1;padding:10px 12px;border:1px solid #cbd5e1;border-radius:8px;font-size:1rem}
button{padding:10px 18px;background:#0f172a;color:#fff;border:0;border-radius:8px;cursor:pointer;font-weight:600}
.card{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:16px;margin-top:14px;white-space:pre-wrap;line-height:1.5}
.meta{font-size:.82rem;color:#475569;margin-bottom:8px;font-weight:600}
</style></head><body>
<h1>Audit Standards SLM (Grounded RAG + Ollama)</h1>
<p class="sub">Retrieves matching 2024 Global Internal Audit Standards before querying Ollama.</p>
<form method="GET"><input type="text" name="q" placeholder="Ask about a Standard, e.g., cooling-off period or EQA frequency..." value="{q_val}" autofocus><button type="submit">Ask</button></form>
{body}
</body></html>"""


def serve_web(docs: list[dict], bm25: SimpleBM25, model_name: str, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            from urllib.parse import parse_qs, urlparse
            qs = parse_qs(urlparse(self.path).query)
            q = (qs.get("q") or [""])[0].strip()
            body = ""
            if q:
                hits = retrieve(q, docs, bm25)
                try:
                    ans = ask_ollama(model_name, q, hits, host)
                except urllib.error.URLError as exc:
                    ans = f"Error connecting to Ollama at {host}: {exc}"
                citations = ", ".join(f"{h['id']} ({h['title']})" for h in hits)
                body = f'<div class="card"><div class="meta">Retrieved: {html.escape(citations)}</div>{html.escape(ans)}</div>'
            page = HTML_PAGE.format(q_val=html.escape(q), body=body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, format: str, *args) -> None:
            return

    print(f"Serving Audit Standards RAG UI at http://127.0.0.1:{port} (Ollama model: {model_name})")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-dependency Audit Standards RAG + Ollama runner")
    parser.add_argument("--kb", default=str(DEFAULT_KB))
    parser.add_argument("--model", default="majid1234/audit-standards-slm")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--question", default=None, help="Run a single question and exit")
    parser.add_argument("--web", action="store_true", help="Launch local Web UI")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    docs, bm25 = load_kb(Path(args.kb))

    if args.web:
        serve_web(docs, bm25, args.model, args.host, args.port)
        return

    if args.question:
        hits = retrieve(args.question, docs, bm25)
        print("Retrieved:", ", ".join(f"{h['id']} ({h['title']})" for h in hits))
        print(ask_ollama(args.model, args.question, hits, args.host))
        return

    print(f"Audit Standards RAG ready ({len(docs)} Standards, model={args.model}). Type 'exit' to quit.")
    while True:
        q = input("\nQuestion: ").strip()
        if not q or q.lower() in {"exit", "quit"}:
            break
        hits = retrieve(q, docs, bm25)
        print("Retrieved:", ", ".join(f"{h['id']} ({h['title']})" for h in hits))
        print("\nAnswer:\n" + ask_ollama(args.model, q, hits, args.host))


if __name__ == "__main__":
    main()
