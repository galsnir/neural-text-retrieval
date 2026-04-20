# Neural Text Retrieval

**LLM-Enhanced Query Expansion with Multi-Stage Neural Reranking for ad-hoc text retrieval.**

A three-stage retrieval pipeline that combines LLM-based query expansion (Mistral-7B), multi-configuration RM3 lexical retrieval, and a neural ensemble reranker (CrossEncoders + ColBERTv2). Evaluated on the **TREC ROBUST04** collection (528K newswire docs, 50 queries) using Mean Average Precision (MAP).

| Method | MAP | Δ vs. BM25+RM3 |
|---|---|---|
| BM25 (baseline) | ~0.25 | — |
| BM25 + RM3 (baseline) | ~0.27 | — |
| **This pipeline (CV MAP)** | **0.3435** | **+27%** |

---

## Table of Contents

- [Pipeline Overview](#pipeline-overview)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Data](#data)
- [Usage](#usage)
- [Method Details](#method-details)
- [Results](#results)
- [Output Format](#output-format)
- [Configuration](#configuration)
- [Hardware Notes](#hardware-notes)
- [References](#references)

---

## Pipeline Overview

```
                    ┌──────────────────────────────────────┐
       Query  ───►  │  Stage 1: LLM Multi-Prompt Expansion │   Mistral-7B-Instruct
                    │  (synonyms / technical / broader)    │   → 3 expanded queries
                    └──────────────────────────────────────┘
                                     │
                                     ▼
                    ┌──────────────────────────────────────┐
                    │  Stage 2: Lexical Retrieval (RM3)    │   3 expansions × 7 RM3 cfgs
                    │  Weighted RRF fusion (w = .5/.3/.2)  │   → top-3000 candidates
                    └──────────────────────────────────────┘
                                     │
                                     ▼
                    ┌──────────────────────────────────────┐
                    │  Stage 3: Neural Ensemble Rerank     │   CE-MiniLM-L6 + L12
                    │  α·lex + β·neural + γ·colbert        │   + ColBERTv2 (MaxSim)
                    └──────────────────────────────────────┘
                                     │
                                     ▼
                            Final ranked list (top-1000)
```

Final ensemble weights (5-fold CV optimized): `α_lex = 0.34`, `β_neural = 0.58`, `γ_colbert = 0.08`.

---

## Repository Structure

```
.
├── main.py            # Full 3-stage pipeline (LLM expansion + RM3 + neural ensemble)
├── baseline_bm25.py   # BM25 (+ optional RM3) baseline with grid-search tuning
├── baseline_qld.py    # Query Likelihood (Dirichlet) baseline with μ tuning
├── report.md          # Technical report / write-up
├── .gitignore
└── README.md
```

---

## Requirements

- **Python** 3.9+
- **CUDA-capable GPU** strongly recommended (Mistral-7B + CrossEncoders + ColBERT). Tested on a single A100 / T4 in Google Colab.
- **Java 11+** (required by Pyserini's Lucene backend).

### Python packages

```bash
pip install "pyserini>=0.22.1" "sentence-transformers>=3.0.0" "Pillow>=10.0.0" tqdm
pip install transformers accelerate bitsandbytes
pip install colbert-ai
pip install torch numpy
```

> The scripts also contain `!pip install ...` lines at the top for direct execution in Jupyter / Colab notebooks.

---

## Installation

```bash
git clone https://github.com/galsnir/neural-text-retrieval.git
cd neural-text-retrieval

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -U pip
pip install "pyserini>=0.22.1" "sentence-transformers>=3.0.0" "Pillow>=10.0.0" \
            tqdm transformers accelerate bitsandbytes colbert-ai torch numpy
```

Pyserini will lazily download the prebuilt **`robust04`** Lucene index on first run (~1–2 GB).

---

## Data

The repo expects two TREC-style files in the working directory:

- `queriesROBUST.txt` — TSV of `qid\tquery_text` (one per line).
- `qrels_50_Queries` — TREC qrels: `qid 0 docid relevance`.

Both are part of the standard TREC ROBUST04 distribution and are **not bundled** in this repo. Place them next to the scripts before running.

---

## Usage

### 1. Run the full pipeline

```bash
python main.py
```

This will:

1. Load the prebuilt `robust04` Pyserini index.
2. Load **Mistral-7B-Instruct** and produce 3 expansions per query (synonyms / technical / broader).
3. Free the LLM, then load **MiniLM-L6**, **MiniLM-L12** CrossEncoders and **ColBERTv2**.
4. Build features (lexical RRF / neural ensemble / ColBERT MaxSim) for the top-3000 lexical candidates.
5. Run **5-fold cross-validated grid search** over the `(α, β, γ)` weight simplex.
6. Re-score all queries with the final weights and write a TREC run file:

```
run.txt          # qid Q0 docid rank score neural_rerank
```

### 2. Run baselines

```bash
python baseline_bm25.py     # BM25 (+ optional RM3) with grid search
python baseline_qld.py      # Query Likelihood + Dirichlet smoothing
```

Each baseline writes its own TREC-format `.res` file and prints best parameters.

### 3. Evaluate

Use any TREC tool, e.g. [`trec_eval`](https://github.com/usnistgov/trec_eval) or `pytrec_eval`:

```bash
trec_eval -m map qrels_50_Queries run.txt
```

---

## Method Details

### Stage 1 — LLM Multi-Prompt Query Expansion
Mistral-7B-Instruct is prompted three times per query with complementary prompts:

| Prompt | Purpose | RRF weight |
|---|---|---|
| **A** Synonyms / related terms | Lexical diversity | 0.5 |
| **B** Domain-specific / technical | Terminology coverage | 0.3 |
| **C** Broader concepts / context | Thematic recall | 0.2 |

Each response is parsed into ≤ 8 expansion terms and concatenated to the original query. Results are cached per `(query, prompt)` pair.

### Stage 2 — Lexical Retrieval with Weighted RRF Fusion
Each expanded query is run through **7 RM3 configurations** spanning ultra-light → very-heavy feedback (varying `k1`, `b`, `fb_terms`, `fb_docs`, `original_query_weight`). All 3 × 7 = 21 result lists are fused via weighted Reciprocal Rank Fusion:

```
score(d) = Σᵢ wᵢ · Σ_r 1 / (k + rank_r(d))      with k = 20
```

### Stage 3 — Neural Ensemble Reranking
The top-3000 candidates are rescored using three signals, each min-max normalized:

- **Lexical** — normalized weighted-RRF score from Stage 2.
- **Neural** — average of `MiniLM-L6` and `MiniLM-L12` MS-MARCO CrossEncoders, with `0.6·orig + 0.4·expanded` query blending. Long documents are sliced into 800-char windows (stride 400, max 15) and aggregated via **max-pool with length penalty**.
- **ColBERT** — ColBERTv2 token embeddings + MaxSim sum, run on the expanded query against the first 1500 chars of each doc.

Final score: `s(d) = α·lex + β·neural + γ·colbert`, with weights chosen by 5-fold CV over the unit simplex (granularity 0.04). If the train/CV gap exceeds 0.015 we fall back to CV-averaged weights.

---

## Results

On TREC ROBUST04 (50 queries, evaluated by MAP):

| Stage | Configuration | MAP |
|---|---|---|
| Baseline | BM25 (tuned) | ~0.25 |
| Baseline | BM25 + RM3 (tuned) | ~0.27 |
| Stage 2 only | Multi-expansion + weighted RRF | ~0.31 |
| Stage 3 (full) | + Neural ensemble + ColBERT | **0.3435** (CV) |

Final weights (5-fold CV averaged): **α = 0.34, β = 0.58, γ = 0.08**.

---

## Output Format

`run.txt` follows the standard TREC 6-column format:

```
<qid> Q0 <docid> <rank> <score> neural_rerank
```

Top-1000 documents are written per query, sorted by descending fused score.

---

## Configuration

Key knobs in `main.py`:

| Variable | Default | Meaning |
|---|---|---|
| `INDEX` | `"robust04"` | Pyserini prebuilt index name |
| `TOPK` | 3000 | Stage-2 lexical candidate pool |
| `HEAD` | 3000 | Number rescored by neural stage |
| `OUT_K` | 1000 | Documents written to `run.txt` |
| `RRF_K` | 20 | Reciprocal Rank Fusion constant |
| `EXPANSION_WEIGHTS` | `[0.5, 0.3, 0.2]` | RRF weights for prompts A/B/C |
| `WIN`, `STRIDE`, `MAX_WIN`, `TOP_WIN` | 800/400/15/4 | Sliding-window chunking for long docs |
| `CV_FOLDS` | 5 | Cross-validation folds for weight tuning |
| `EXPAND_ALL` | `True` | Expand all queries (`False` → only the 50 with qrels) |

---

## Hardware Notes

- Mistral-7B-Instruct is loaded in `float16`; needs ≈ 14 GB VRAM. On smaller GPUs you can swap in 4-bit loading via `bitsandbytes` (`load_in_4bit=True`).
- The LLM is **freed before the rerankers are loaded** (`del mistral_model; torch.cuda.empty_cache()`) to keep peak VRAM manageable.
- A full run on a single A100 takes roughly 30–60 minutes end-to-end (dominated by Stage 1 expansion and Stage 3 reranking).

---

## References

1. Nogueira, R., & Cho, K. (2019). *Passage Re-ranking with BERT.* arXiv:1901.04085.
2. Khattab, O., & Zaharia, M. (2020). *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT.* SIGIR 2020.
3. Wang, L., et al. (2023). *Query2Doc: Query Expansion with Large Language Models.* EMNLP 2023.
4. Lavrenko, V., & Croft, W. B. (2001). *Relevance-based Language Models.* SIGIR 2001. (RM3)
5. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* FnTIR.

See [`report.md`](./report.md) for the full technical write-up.

---

## License

No license has been added yet. Until one is included, default copyright applies and the code is **all rights reserved**. If you want others to reuse it, add a `LICENSE` file (e.g. MIT or Apache-2.0).
