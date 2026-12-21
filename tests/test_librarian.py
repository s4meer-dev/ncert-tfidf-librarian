"""Unit tests for the TF-IDF NCERT Biology librarian."""

import unittest
from pathlib import Path
import tempfile

from librarian import Passage, TfIdfLibrarian, load_passages, write_results_jsonl


class TestTfIdfLibrarian(unittest.TestCase):
    def setUp(self) -> None:
        self.passages = [
            Passage(
                passage_id="sample-001",
                document_id="kebo101",
                text="Chloroplasts in leaf cells carry out photosynthesis using chlorophyll.",
                source_page_ids=("ncert-bio-v1-C11-BIO-CH01-kebo101-P0001",),
            ),
            Passage(
                passage_id="sample-002",
                document_id="kebo108",
                text="Mitochondria are the sites of aerobic respiration and produce cellular energy as ATP.",
                source_page_ids=("ncert-bio-v1-C11-BIO-CH08-kebo108-P0009",),
            ),
            Passage(
                passage_id="sample-003",
                document_id="kebo101",
                text="Taxonomy uses morphological characteristics to classify organisms systematically.",
                source_page_ids=("ncert-bio-v1-C11-BIO-CH01-kebo101-P0004",),
            ),
        ]
        self.librarian = TfIdfLibrarian().fit(self.passages)

    def test_ranks_relevant_passage_first(self) -> None:
        hits = self.librarian.search("Which passage mentions leaf cells?", top_k=1)
        self.assertEqual([h.passage_id for h in hits], ["sample-001"])
        self.assertGreater(hits[0].score, 0.0)

    def test_unfamiliar_word_returns_empty_list(self) -> None:
        hits = self.librarian.search("xylophoniq quantumfluff", top_k=3)
        self.assertEqual(hits, [])

    def test_tie_breaking_orders_by_passage_id(self) -> None:
        tied = [
            Passage("p-b", "kebo101", "mitochondria respiration", ("P0002",)),
            Passage("p-a", "kebo101", "mitochondria respiration", ("P0001",)),
        ]
        lib = TfIdfLibrarian().fit(tied)
        hits = lib.search("mitochondria", top_k=2)
        self.assertEqual([h.passage_id for h in hits], ["p-a", "p-b"])
        self.assertEqual(hits[0].score, hits[1].score)

    def test_distinct_passages_and_roundtrip_jsonl(self) -> None:
        hits = self.librarian.search("mitochondria ATP cellular energy", top_k=3)
        ids = [h.passage_id for h in hits]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids[0], "sample-002")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results.jsonl"
            write_results_jsonl(out, [{"question_id": "q-1", "passage_ids": ids}])
            lines = out.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn("sample-002", lines[0])

    def test_load_passages_rejects_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "dup.jsonl"
            p.write_text(
                '{"passage_id":"x","document_id":"kebo101","text":"one","source_page_ids":["P1"]}\n'
                '{"passage_id":"x","document_id":"kebo101","text":"two","source_page_ids":["P2"]}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_passages(p)


if __name__ == "__main__":
    unittest.main()
