"""TF-IDF and Cosine Similarity search engine for NCERT Biology passages."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "in", "into", "is", "it", "its", "may", "might", "no", "not", "of", "on",
    "or", "our", "should", "such", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "to", "was", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "would",
})


@dataclass(frozen=True)
class Passage:
    """Single searchable text unit mapped back to official NCERT page IDs."""

    passage_id: str
    document_id: str
    text: str
    source_page_ids: tuple[str, ...]


@dataclass(frozen=True)
class SearchHit:
    """Ranked search match with cosine similarity score and source trace."""

    rank: int
    passage_id: str
    score: float
    document_id: str
    source_page_ids: tuple[str, ...]
    preview: str


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Lowercase alphanumeric tokenization with optional English stopword filtering."""
    tokens = TOKEN_PATTERN.findall(text.lower())
    if not drop_stopwords:
        return tokens
    filtered = [tok for tok in tokens if tok not in STOPWORDS]
    # Keep original tokens only if every token in a short query was a stopword.
    return filtered if filtered else tokens


def make_preview(text: str, max_chars: int = 140) -> str:
    """Collapse newlines/spaces into a single concise display preview."""
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


class TfIdfLibrarian:
    """In-memory TF-IDF + L2 cosine similarity retriever over passages."""

    def __init__(self, *, drop_stopwords: bool = True) -> None:
        self.drop_stopwords = drop_stopwords
        self._passages: list[Passage] = []
        self._idf: dict[str, float] = {}
        self._postings: dict[str, list[tuple[int, float]]] = {}

    @property
    def num_passages(self) -> int:
        return len(self._passages)

    @property
    def vocab_size(self) -> int:
        return len(self._idf)

    def fit(self, passages: Iterable[Passage]) -> "TfIdfLibrarian":
        """Build vocabulary, smoothed IDF weights, and L2-normalized inverted index."""
        self._passages = list(passages)
        self._idf = {}
        self._postings = defaultdict(list)

        n_docs = len(self._passages)
        if n_docs == 0:
            return self

        doc_term_counts: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for passage in self._passages:
            counts = Counter(tokenize(passage.text, drop_stopwords=self.drop_stopwords))
            doc_term_counts.append(counts)
            for term in counts:
                df[term] += 1

        # Smoothed IDF prevents zero division and gently dampens very common terms.
        for term, doc_freq in df.items():
            self._idf[term] = math.log((1.0 + n_docs) / (1.0 + doc_freq)) + 1.0

        for doc_idx, counts in enumerate(doc_term_counts):
            weights: dict[str, float] = {}
            sq_norm = 0.0
            for term, count in counts.items():
                tf = 1.0 + math.log(count)
                weight = tf * self._idf[term]
                weights[term] = weight
                sq_norm += weight * weight

            if sq_norm == 0.0:
                continue

            inv_norm = 1.0 / math.sqrt(sq_norm)
            for term, weight in weights.items():
                self._postings[term].append((doc_idx, weight * inv_norm))

        return self

    def search(self, question: str, top_k: int = 3) -> list[SearchHit]:
        """Return up to top_k passages ordered by (-cosine_score, passage_id)."""
        if top_k <= 0 or not self._passages:
            return []

        q_counts = Counter(tokenize(question, drop_stopwords=self.drop_stopwords))
        if not q_counts:
            return []

        q_weights: dict[str, float] = {}
        q_sq_norm = 0.0
        for term, count in q_counts.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf = 1.0 + math.log(count)
            weight = tf * idf
            q_weights[term] = weight
            q_sq_norm += weight * weight

        if q_sq_norm == 0.0:
            return []

        q_inv_norm = 1.0 / math.sqrt(q_sq_norm)
        scores: dict[int, float] = defaultdict(float)

        for term, weight in q_weights.items():
            q_unit = weight * q_inv_norm
            for doc_idx, doc_unit in self._postings.get(term, ()):
                scores[doc_idx] += q_unit * doc_unit

        ranked = [
            (score, self._passages[doc_idx])
            for doc_idx, score in scores.items()
            if score > 0.0
        ]
        # Higher cosine score first; ties broken deterministically by passage_id ascending.
        ranked.sort(key=lambda item: (-item[0], item[1].passage_id))

        hits: list[SearchHit] = []
        for rank, (score, passage) in enumerate(ranked[:top_k], start=1):
            hits.append(
                SearchHit(
                    rank=rank,
                    passage_id=passage.passage_id,
                    score=round(score, 6),
                    document_id=passage.document_id,
                    source_page_ids=passage.source_page_ids,
                    preview=make_preview(passage.text),
                )
            )
        return hits


def load_passages(path: Path) -> list[Passage]:
    """Read UTF-8 JSONL passages conforming to RAGUnderPressure retrieval contract."""
    passages: list[Passage] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            pid = row["passage_id"]
            if pid in seen_ids:
                raise ValueError(f"Duplicate passage_id '{pid}' at line {line_num}")
            seen_ids.add(pid)
            passages.append(
                Passage(
                    passage_id=pid,
                    document_id=row["document_id"],
                    text=row["text"],
                    source_page_ids=tuple(row["source_page_ids"]),
                )
            )
    return passages


def load_questions(path: Path) -> list[tuple[str, str]]:
    """Read UTF-8 JSONL questions with fields question_id and question."""
    questions: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            questions.append((row["question_id"], row["question"]))
    return questions


def write_results_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    """Write ranking results in one-JSON-object-per-line UTF-8 JSONL format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_hits(question_id: str, question: str, hits: list[SearchHit]) -> None:
    """Print ranked search results with score, document ID, page IDs, and preview."""
    print(f"\n[{question_id}] {question}")
    if not hits:
        print("  -> No matching passages found (returned []).")
        return
    for hit in hits:
        pages = ", ".join(hit.source_page_ids)
        print(
            f"  #{hit.rank} score={hit.score:.4f} | passage={hit.passage_id} "
            f"| doc={hit.document_id} | pages=[{pages}]"
        )
        print(f"     preview: {hit.preview}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passages", type=Path, required=True, help="Path to passages JSONL file")
    parser.add_argument("--questions", type=Path, help="Path to questions JSONL file")
    parser.add_argument("--query", help="Single ad-hoc question string to search")
    parser.add_argument("-k", "--top-k", type=int, default=3, help="Max passages per query (default: 3)")
    parser.add_argument("--output", type=Path, help="Optional JSONL path to save ranked results")
    parser.add_argument(
        "--keep-stopwords",
        action="store_true",
        help="Disable default English stopword removal during indexing and querying",
    )
    args = parser.parse_args(argv)

    if not args.questions and not args.query:
        parser.error("Provide either --questions <file.jsonl> or --query \"...\"")

    passages = load_passages(args.passages)
    librarian = TfIdfLibrarian(drop_stopwords=not args.keep_stopwords).fit(passages)
    print(f"Indexed {librarian.num_passages} passages ({librarian.vocab_size} unique terms).")

    queries: list[tuple[str, str]] = []
    if args.questions:
        queries.extend(load_questions(args.questions))
    if args.query:
        queries.append(("ad-hoc", args.query))

    output_rows: list[dict[str, object]] = []
    for qid, qtext in queries:
        hits = librarian.search(qtext, top_k=args.top_k)
        print_hits(qid, qtext, hits)
        output_rows.append(
            {
                "question_id": qid,
                "passage_ids": [hit.passage_id for hit in hits],
            }
        )

    if args.output:
        write_results_jsonl(args.output, output_rows)
        print(f"\nSaved {len(output_rows)} ranked results to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
