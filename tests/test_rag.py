"""Unit tests for zero-dependency BM25 retrieval in audit_rag_app.py."""

import unittest

from audit_rag_app import SimpleBM25, retrieve


SAMPLE_DOCS = [
    {
        "id": "Standard 2.2",
        "number": "2.2",
        "title": "Safeguarding Objectivity",
        "domain": "Domain II: Ethics and Professionalism",
        "requirements": "Objectivity is presumed impaired if an auditor assesses an activity managed within the previous 12 months.",
        "text": "Cooling-off period of 12 months.",
    },
    {
        "id": "Standard 6.2",
        "number": "6.2",
        "title": "Internal Audit Charter",
        "domain": "Domain III: Governing the Internal Audit Function",
        "requirements": "The board must approve the internal audit charter.",
        "text": "Board approves internal audit charter.",
    },
    {
        "id": "Standard 8.4",
        "number": "8.4",
        "title": "External Quality Assessment",
        "domain": "Domain III: Governing the Internal Audit Function",
        "requirements": "An external quality assessment must be performed at least once every five years.",
        "text": "EQA every five years.",
    },
    {
        "id": "Standard 9.4",
        "number": "9.4",
        "title": "Internal Audit Plan",
        "domain": "Domain IV: Managing the Internal Audit Function",
        "requirements": "The board approves the risk-based internal audit plan.",
        "text": "Risk-based internal audit plan approval.",
    },
    {
        "id": "Standard 12.1",
        "number": "12.1",
        "title": "Internal Quality Assessment",
        "domain": "Domain IV: Managing the Internal Audit Function",
        "requirements": "Includes ongoing monitoring and periodic self-assessments.",
        "text": "Internal quality assessment.",
    },
]


class TestRetrieval(unittest.TestCase):
    def setUp(self) -> None:
        self.bm25 = SimpleBM25(SAMPLE_DOCS)

    def test_single_topic_returns_top_one(self) -> None:
        hits = retrieve("How often must an EQA be conducted?", SAMPLE_DOCS, self.bm25)
        self.assertEqual([h["number"] for h in hits], ["8.4"])

    def test_explicit_standard_id_boosted(self) -> None:
        hits = retrieve("What are the components under Standard 12.1?", SAMPLE_DOCS, self.bm25)
        self.assertEqual([h["number"] for h in hits], ["12.1"])

    def test_multi_topic_charter_and_plan_returns_two(self) -> None:
        hits = retrieve("Who approves the Internal Audit Charter and Plan?", SAMPLE_DOCS, self.bm25)
        nums = {h["number"] for h in hits}
        self.assertEqual(nums, {"6.2", "9.4"})


if __name__ == "__main__":
    unittest.main()
