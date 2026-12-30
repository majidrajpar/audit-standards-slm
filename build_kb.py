"""Parse the 2024 IIA Global Internal Audit Standards PDF into a structured KB and expanded SFT dataset."""

import argparse
import json
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

SYSTEM_PROMPT = (
    "You are an expert on the 2024 IIA Global Internal Audit Standards. "
    "Provide accurate, concise, board-ready guidance grounded in the Standards."
)

DOMAINS = {
    1: "Domain II: Ethics and Professionalism",
    2: "Domain II: Ethics and Professionalism",
    3: "Domain II: Ethics and Professionalism",
    4: "Domain II: Ethics and Professionalism",
    5: "Domain II: Ethics and Professionalism",
    6: "Domain III: Governing the Internal Audit Function",
    7: "Domain III: Governing the Internal Audit Function",
    8: "Domain III: Governing the Internal Audit Function",
    9: "Domain IV: Managing the Internal Audit Function",
    10: "Domain IV: Managing the Internal Audit Function",
    11: "Domain IV: Managing the Internal Audit Function",
    12: "Domain IV: Managing the Internal Audit Function",
    13: "Domain V: Performing Internal Audit Services",
    14: "Domain V: Performing Internal Audit Services",
    15: "Domain V: Performing Internal Audit Services",
}


def clean_text(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"©2024,\s*The Institute of Internal Auditors\.?\s*All Rights Reserved\.?", "", text)
    text = re.sub(r"For individual personal use only\.?", "", text)
    text = re.sub(r"(?m)^[IVX]+:\s+[A-Z][^\n]+$", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_standards(pdf_path: Path) -> list[dict]:
    doc = pymupdf.open(pdf_path)
    # Body starts around page 10 (0-indexed 9); skip front-matter & TOC pages
    pages_text = []
    for idx in range(9, len(doc)):
        txt = doc[idx].get_text("text")
        # Remove running header/footer page numbers if standalone
        lines = [ln for ln in txt.splitlines() if not re.match(r"^\s*\d{1,3}\s*$", ln)]
        pages_text.append("\n".join(lines))

    full_body = "\n".join(pages_text)

    # Match body headings like "Standard 2.2 Safeguarding Objectivity" (not TOC lines with "....22")
    pattern = re.compile(
        r"(?m)^Standard\s+(\d+\.\d+)\s+([A-Z][^\n.]{3,100})$"
    )
    matches = list(pattern.finditer(full_body))

    standards = []
    seen_ids = set()
    for i, m in enumerate(matches):
        std_num = m.group(1).strip()
        title = m.group(2).strip()
        if std_num in seen_ids:
            continue
        seen_ids.add(std_num)

        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_body)
        body = clean_text(full_body[start:end])

        # Stop if Glossary / Appendix starts at the end of 15.2
        glossary_split = re.split(r"(?m)^Glossary\s*$", body, maxsplit=1)
        body = glossary_split[0].strip()

        # Extract Requirements + Essential Conditions (exclude Considerations / Examples)
        req_match = re.search(
            r"(?s)Requirements\s*\n(.*?)(?:\n(?:Considerations for Implementation|Examples of Evidence of Conformance)|\Z)",
            body,
        )
        requirements = clean_text(req_match.group(1)) if req_match else body[:1500]

        principle_num = int(std_num.split(".")[0])
        standards.append(
            {
                "id": f"Standard {std_num}",
                "number": std_num,
                "title": title,
                "domain": DOMAINS.get(principle_num, "IIA Global Internal Audit Standards"),
                "requirements": requirements[:2500],
                "text": body[:4000],
            }
        )

    return standards


def make_msg(user: str, assistant: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def build_training_examples(standards: list[dict], existing_train_path: Path) -> list[dict]:
    examples = []

    # Keep curated scenario examples from existing train.jsonl
    if existing_train_path.exists():
        with existing_train_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    examples.append(json.loads(line))

    for s in standards:
        std_id = s["id"]
        title = s["title"]
        domain = s["domain"]
        req = s["requirements"]
        # Summarize/trim requirements to concise SFT-friendly length (~900 chars)
        req_short = req[:900].rsplit(".", 1)[0] + "." if len(req) > 900 and "." in req[:900] else req[:900]

        # 1. Direct Standard lookup
        examples.append(
            make_msg(
                f"What does {std_id} ({title}) require under the 2024 IIA Global Internal Audit Standards?",
                f"Under {std_id} ({title}) in {domain}:\n{req_short}",
            )
        )
        # 2. Title-to-Standard mapping
        examples.append(
            make_msg(
                f"Which 2024 IIA Standard covers '{title}' and what is its core requirement?",
                f"'{title}' is covered by {std_id} ({domain}). Core requirements:\n{req_short}",
            )
        )

    # Add grounded RAG-style examples (Context + Question -> Grounded Answer)
    # so the 0.5B model learns to strictly copy Standard numbers and facts from retrieved context!
    for s in standards:
        std_id = s["id"]
        title = s["title"]
        req_short = s["requirements"][:700]
        examples.append(
            make_msg(
                f"Context:\n[{std_id}: {title} | {s['domain']}]\n{req_short}\n\nQuestion: Based on the context above, summarize the requirements of {std_id}.",
                f"Based on {std_id} ({title}), {req_short}",
            )
        )

    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 2024 Global Internal Audit Standards PDF into KB and SFT data")
    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to your local copy of globalinternalauditstandards_2024january9_editable.pdf",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf).expanduser().resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"Standards PDF not found: {pdf_path}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    standards = extract_standards(pdf_path)
    kb_path = DATA_DIR / "standards_kb.jsonl"
    with kb_path.open("w", encoding="utf-8") as f:
        for s in standards:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"Wrote {len(standards)} Standards to {kb_path}")

    # Preserve curated scenarios if we haven't already overwritten train.jsonl with generated ones
    curated_path = DATA_DIR / "curated_scenarios.jsonl"
    train_path = DATA_DIR / "train.jsonl"
    if not curated_path.exists() and train_path.exists():
        curated_path.write_text(train_path.read_text(encoding="utf-8"), encoding="utf-8")

    examples = build_training_examples(standards, curated_path)
    with train_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Wrote {len(examples)} training examples to {train_path}")


if __name__ == "__main__":
    main()
