# NCERT Biology TF-IDF Librarian

A lightweight Python 3.12 search engine implementing TF-IDF and L2-normalized Cosine Similarity over extracted NCERT Class 11 & 12 Biology textbook passages for [RAGUnderPressure](https://github.com/opencodeiiita/RAGUnderPressure) Task 04.

## How It Works

1. **Tokenization:** Extracts lowercase alphanumeric tokens (`[a-z0-9]+`) and filters common English stopwords while retaining biological terms (falling back to all tokens if a short query contains only stopwords).
2. **TF-IDF Weighting:** Computes sublinear term frequency (`1 + log(tf)`) and smoothed inverse document frequency (`log((1 + N) / (1 + df)) + 1`), then stores L2-normalized passage vectors in an inverted index (`postings[term]`).
3. **Cosine Scoring & Tie-Breaking:** Scores candidate passages containing at least one query term via dot product over normalized vectors, excludes zero-score entries, sorts by `(-score, passage_id)` for deterministic tie-breaking, and returns the top `K` passages (`[]` when no term matches).

## Setup

Uses Python 3.12+ standard library only (no extra runtime dependencies).

```sh
python --version
python -m unittest discover -s tests -v
```

## Reproduce Task 04 Results

From the `RAGUnderPressure` root folder (after running `python scripts/extract_pages.py --output generated/task04-passages.jsonl`):

```sh
# 1. Practice check (K = 1)
python ../ncert-tfidf-librarian/librarian.py \
  --passages examples/retrieval/passages-valid.jsonl \
  --questions examples/retrieval/queries.jsonl \
  --top-k 1

# 2. Search NCERT Biology passages (K = 3) and save JSONL rankings
python ../ncert-tfidf-librarian/librarian.py \
  --passages generated/task04-passages.jsonl \
  --questions benchmarks/text/v1/questions.jsonl \
  --top-k 3 \
  --output generated/task04-results.jsonl

# 3. Validate contract compliance
python scripts/validate_retrieval.py \
  --passages generated/task04-passages.jsonl \
  --results generated/task04-results.jsonl

# 4. Evaluate Page Recall@K on text-v1 benchmark
python scripts/evaluate_retrieval.py \
  --questions benchmarks/text/v1/questions.jsonl \
  --qrels benchmarks/text/v1/qrels.jsonl \
  --passages generated/task04-passages.jsonl \
  --results generated/task04-results.jsonl \
  --benchmark-version text-v1

# 5. Ad-hoc query & out-of-vocabulary no-match test
python ../ncert-tfidf-librarian/librarian.py \
  --passages generated/task04-passages.jsonl \
  --query "xylophoniq" \
  --top-k 3
```
