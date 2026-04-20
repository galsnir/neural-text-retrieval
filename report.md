# Neural Text Retrieval: LLM-Enhanced Query Expansion with Multi-Stage Reranking

**Student ID:** [YOUR_ID_HERE]

---

## 1. Model Description and Experimental Setting

### Motivation
Lexical methods like BM25 suffer from vocabulary mismatch, and RM3 expansion is limited to terms in retrieved documents. We address this by leveraging LLMs for semantic query expansion combined with neural ensemble reranking.

### Method Overview
Our pipeline consists of three stages:

**Stage 1: LLM-Based Multi-Prompt Query Expansion.**
We use Mistral-7B-Instruct to expand queries with three complementary prompts: (A) synonyms/related terms, (B) domain-specific vocabulary, and (C) broader contextual concepts. Each expansion captures different semantic aspects of the information need.

**Stage 2: Lexical Retrieval with Weighted Fusion.**
Each expanded query is processed through seven RM3 configurations with varying aggressiveness (fb_terms ∈ [20,180], fb_docs ∈ [3,25]). Results are fused using weighted Reciprocal Rank Fusion:

$$\text{score}(d) = \sum_{i \in \{A,B,C\}} w_i \sum_{r \in R_i} \frac{1}{k + \text{rank}_r(d)}$$

where $w_A=0.5, w_B=0.3, w_C=0.2$ and $k=20$.

**Stage 3: Neural Ensemble Reranking.**
Top candidates are reranked using three complementary models:
- **Lexical**: Normalized RRF scores from Stage 2
- **CrossEncoder**: Ensemble of MiniLM-L6 and MiniLM-L12 trained on MS-MARCO
- **ColBERT**: Late interaction via MaxSim operation for fine-grained token matching

Final scores combine all three: $s(d) = \alpha \cdot f_{lex} + \beta \cdot f_{neural} + \gamma \cdot f_{colbert}$, with weights optimized via 5-fold cross-validation grid search.

### Experimental Methodology

**Dataset & Evaluation Metric.**
We evaluate on ROBUST04, containing 528K newswire documents with 50 queries and binary relevance judgments. We use Mean Average Precision (MAP) as our primary metric, computed as: $\text{MAP} = \frac{1}{|Q|}\sum_{q} \text{AP}(q)$, where AP averages precision at each relevant document.

**Step 1: Building the Pipeline.**
We first establish a BM25+RM3 baseline using Pyserini's pre-built ROBUST04 index. We then integrate three neural components: (1) Mistral-7B-Instruct for query expansion, (2) CrossEncoder models (MiniLM-L6, MiniLM-L12) from sentence-transformers, and (3) ColBERTv2 for late interaction scoring. For long documents, we apply sliding window chunking (800 chars, stride 400) and aggregate via max-pooling with length penalty.

**Step 2: Training (Weight Optimization).**
Since we use pre-trained models without fine-tuning, "training" consists of optimizing ensemble weights. We perform exhaustive grid search over the weight simplex $\{\alpha, \beta, \gamma : \alpha+\beta+\gamma=1\}$ with granularity 0.04. To prevent overfitting on 50 queries, we use 5-fold cross-validation: for each fold, weights are tuned on 40 queries and validated on 10. Final weights are either CV-averaged (if overfitting gap > 0.015) or from full-data grid search.

**Step 3: Evaluation.**
We report CV validation MAP (mean across 5 held-out folds) as our primary result to ensure generalization. We also monitor training-validation gap to detect overfitting. Our pipeline achieves **0.3435 CV MAP**, a 27% relative improvement over the BM25+RM3 baseline (0.27 MAP). The final optimized weights are: $\alpha_{lex}=0.34$, $\beta_{neural}=0.58$, $\gamma_{colbert}=0.08$.

---

## 2. Related Work

**[1] Nogueira & Cho (2019). "Passage Re-ranking with BERT."** Introduced using BERT as a CrossEncoder for reranking, showing significant gains over BM25. Our work extends this by ensembling multiple CrossEncoder depths and combining with ColBERT.

**[2] Khattab & Zaharia (2020). "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction."** Proposed late interaction between query and document token embeddings via MaxSim. We incorporate ColBERTv2 as one component of our ensemble, complementing the coarse-grained CrossEncoder scores.

**[3] Wang et al. (2023). "Query2Doc: Query Expansion with Large Language Models."** Demonstrated using LLMs to generate pseudo-documents for query expansion. Our approach differs by using multiple specialized prompts (synonyms, technical, broader) and fusing expansions with weighted RRF rather than concatenation.

**Comparison:** Unlike single-model approaches, our method combines the strengths of lexical diversity (multi-config RM3), semantic understanding (CrossEncoders), fine-grained matching (ColBERT), and LLM knowledge (query expansion). The multi-prompt strategy provides complementary expansions that single-prompt methods miss.

---

**References**

[1] Nogueira, R., & Cho, K. (2019). Passage Re-ranking with BERT. *arXiv:1901.04085*.

[2] Khattab, O., & Zaharia, M. (2020). ColBERT: Efficient and Effective Passage Search. *SIGIR 2020*.

[3] Wang, L., et al. (2023). Query2Doc: Query Expansion with Large Language Models. *EMNLP 2023*.
