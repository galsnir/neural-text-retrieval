# ========= Best Config (0.3322) + Larger Reranker =========
# Target: 0.35 MAP

!pip -q install -U "pyserini>=0.22.1" "sentence-transformers>=3.0.0" "Pillow>=10.0.0" tqdm
!pip -q install colbert-ai transformers accelerate bitsandbytes

import os, json, time, math, random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Any

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from pyserini.search.lucene import LuceneSearcher
from pyserini.analysis import get_lucene_analyzer
from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

device = "cuda" if torch.cuda.is_available() else "cpu"

QUERIES_PATH = "queriesROBUST.txt"
QRELS_PATH = "qrels_50_Queries"

def load_queries_tsv(path):
    return {int(line.split("\t", 1)[0]): line.split("\t", 1)[1].strip() 
            for line in open(path) if line.strip()}

def load_qrels(path):
    qrels = defaultdict(dict)
    for line in open(path):
        p = line.split()
        if len(p) >= 4:
            qrels[int(p[0])][p[2]] = int(p[3])
    return qrels

def average_precision(ranked, rels):
    R = sum(1 for v in rels.values() if v > 0)
    if R == 0: return 0.0
    hit, s = 0, 0.0
    for i, d in enumerate(ranked, 1):
        if rels.get(d, 0) > 0:
            hit += 1
            s += hit / i
    return s / R

def mean_average_precision(run, qrels):
    return sum(average_precision(run.get(q, []), r) for q, r in qrels.items()) / len(qrels)

INDEX = "robust04"
searcher = LuceneSearcher.from_prebuilt_index(INDEX)
searcher.set_analyzer(get_lucene_analyzer(stemmer="porter", stopwords=False))

DOC_CACHE = {}
def get_text(docid):
    if docid not in DOC_CACHE:
        d = searcher.doc(docid)
        if d is None:
            DOC_CACHE[docid] = ""
        else:
            raw = d.raw() or ""
            try:
                DOC_CACHE[docid] = json.loads(raw).get("contents", raw) if raw.startswith("{") else raw
            except:
                DOC_CACHE[docid] = raw
        DOC_CACHE[docid] = " ".join(str(DOC_CACHE[docid]).split())
    return DOC_CACHE[docid]

# Load Mistral-7B for query expansion
print("[loading] Mistral-7B-Instruct for query expansion...")
mistral_name = "mistralai/Mistral-7B-Instruct-v0.2"
mistral_tokenizer = AutoTokenizer.from_pretrained(mistral_name)
mistral_model = AutoModelForCausalLM.from_pretrained(
    mistral_name,
    torch_dtype=torch.float16,
    device_map="auto",
)
mistral_model.eval()

EXPANSION_CACHE = {}

# Three different expansion prompts for diversity
EXPANSION_PROMPTS = [
    # Prompt A: Synonyms and related terms (original)
    """Generate 8-10 related search terms for the following query. Return ONLY a comma-separated list of terms, nothing else.

Query: {query}

Related terms:""",
    
    # Prompt B: Domain-specific and technical terms
    """For the query below, generate 8-10 domain-specific or technical terms that would help find relevant documents. Include jargon, acronyms, and specialized vocabulary. Return ONLY a comma-separated list, nothing else.

Query: {query}

Technical terms:""",
    
    # Prompt C: Broader concepts and context
    """For the query below, generate 8-10 broader concepts, related events, or contextual terms that provide background. Think about what topics or themes are connected. Return ONLY a comma-separated list, nothing else.

Query: {query}

Broader concepts:""",
]

@torch.no_grad()
def expand_query_with_prompt(query, prompt_template, num_terms=8):
    """Expand query using a specific prompt template."""
    cache_key = (query, prompt_template[:30])  # Use first 30 chars as key
    if cache_key in EXPANSION_CACHE:
        return EXPANSION_CACHE[cache_key]
    
    prompt_text = prompt_template.format(query=query)
    messages = [{"role": "user", "content": prompt_text}]
    
    prompt = mistral_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = mistral_tokenizer(prompt, return_tensors="pt").to(mistral_model.device)
    
    outputs = mistral_model.generate(
        inputs.input_ids,
        max_new_tokens=100,
        do_sample=False,
        pad_token_id=mistral_tokenizer.eos_token_id,
    )
    
    response = mistral_tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    response_clean = response.strip()
    for char in ['"', "'", '[', ']', '{', '}']:
        response_clean = response_clean.replace(char, '')
    
    terms = [t.strip().lower() for t in response_clean.split(',') if len(t.strip()) > 2]
    query_words = set(query.lower().split())
    terms = [t for t in terms if not all(w in query_words for w in t.split())]
    expansion_terms = terms[:num_terms]
    
    expanded = query + " " + " ".join(expansion_terms) if expansion_terms else query
    EXPANSION_CACHE[cache_key] = expanded
    return expanded

def expand_query_multi(query):
    """Generate 3 different expansions using different prompts."""
    expansions = []
    for prompt in EXPANSION_PROMPTS:
        exp = expand_query_with_prompt(query, prompt, num_terms=8)
        expansions.append(exp)
    return expansions

# Legacy function for compatibility
def expand_query_llm(query, num_terms=10):
    return expand_query_with_prompt(query, EXPANSION_PROMPTS[0], num_terms)

# ========= Iterative Query Refinement =========
REFINEMENT_CACHE = {}

@torch.no_grad()
def refine_query_with_docs(query, top_docs, num_docs=5):
    """
    Iterative refinement: Use top retrieved docs to refine the query.
    This is like neural pseudo-relevance feedback.
    """
    cache_key = (query, tuple(top_docs[:num_docs]))
    if cache_key in REFINEMENT_CACHE:
        return REFINEMENT_CACHE[cache_key]
    
    # Get snippets from top docs
    doc_snippets = []
    for docid in top_docs[:num_docs]:
        text = get_text(docid)[:500]  # First 500 chars
        doc_snippets.append(f"Doc: {text[:300]}...")
    
    docs_text = "\n".join(doc_snippets)
    
    prompt_text = f"""Given the original search query and these potentially relevant documents, generate 8-10 refined search terms that would help find more relevant documents. Focus on key concepts, names, and specific terminology from the documents.

Original query: {query}

Top retrieved documents:
{docs_text}

Return ONLY a comma-separated list of refined search terms, nothing else.

Refined terms:"""

    messages = [{"role": "user", "content": prompt_text}]
    prompt = mistral_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = mistral_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(mistral_model.device)
    
    outputs = mistral_model.generate(
        inputs.input_ids,
        max_new_tokens=100,
        do_sample=False,
        pad_token_id=mistral_tokenizer.eos_token_id,
    )
    
    response = mistral_tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    response_clean = response.strip()
    for char in ['"', "'", '[', ']', '{', '}']:
        response_clean = response_clean.replace(char, '')
    
    terms = [t.strip().lower() for t in response_clean.split(',') if len(t.strip()) > 2]
    query_words = set(query.lower().split())
    terms = [t for t in terms if not all(w in query_words for w in t.split())]
    refined_terms = terms[:10]
    
    refined_query = query + " " + " ".join(refined_terms) if refined_terms else query
    REFINEMENT_CACHE[cache_key] = refined_query
    return refined_query

def run_rm3_expanded(q_orig, q_expanded, topk, k1, b, fb_terms, fb_docs, oqw):
    searcher.set_bm25(k1=k1, b=b)
    
    # Handle pure BM25 (no RM3) when fb_terms=0
    if fb_terms > 0:
        searcher.set_rm3(fb_terms=fb_terms, fb_docs=fb_docs, original_query_weight=oqw)
    else:
        searcher.unset_rm3()  # Pure BM25
    
    results_orig = [(h.docid, float(h.score)) for h in searcher.search(q_orig, k=topk)]
    results_exp = [(h.docid, float(h.score)) for h in searcher.search(q_expanded, k=topk)]
    
    scores = {}
    for docid, score in results_orig:
        scores[docid] = scores.get(docid, 0) + 0.6 * score
    for docid, score in results_exp:
        scores[docid] = scores.get(docid, 0) + 0.4 * score
    
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:topk]

def rrf_fuse(lists, k=35, topk=1000):
    s = {}
    for lst in lists:
        for r, d in enumerate(lst, 1):
            s[d] = s.get(d, 0.0) + 1.0 / (k + r)
    return [d for d, _ in sorted(s.items(), key=lambda x: x[1], reverse=True)[:topk]]

def rrf_scores(lists, k=35):
    s = {}
    for lst in lists:
        for r, d in enumerate(lst, 1):
            s[d] = s.get(d, 0.0) + 1.0 / (k + r)
    return s

def minmax(vals):
    if not vals: return {}
    lo, hi = min(vals.values()), max(vals.values())
    return {k: 0.5 if hi == lo else (v - lo) / (hi - lo) for k, v in vals.items()}

@dataclass
class RunSpec:
    name: str
    params: Dict[str, Any]

RUNSPECS = [
    RunSpec("rm3_ultra", dict(k1=0.98, b=0.55, fb_terms=20, fb_docs=3, oqw=0.7)),
    RunSpec("rm3_vlight", dict(k1=0.95, b=0.5, fb_terms=30, fb_docs=5, oqw=0.6)),
    RunSpec("rm3_light", dict(k1=0.92, b=0.45, fb_terms=40, fb_docs=8, oqw=0.5)),
    RunSpec("rm3_med1", dict(k1=0.85, b=0.4, fb_terms=100, fb_docs=15, oqw=0.35)),
    RunSpec("rm3_med2", dict(k1=0.85, b=0.4, fb_terms=115, fb_docs=16, oqw=0.31)),
    RunSpec("rm3_heavy", dict(k1=0.82, b=0.35, fb_terms=150, fb_docs=20, oqw=0.25)),
    RunSpec("rm3_vheavy", dict(k1=0.80, b=0.3, fb_terms=180, fb_docs=25, oqw=0.20)),
]

WIN, STRIDE, MAX_WIN, TOP_WIN = 800, 400, 15, 4

def top_windows(q, text):
    if not text: return [""]
    if len(text) <= WIN: return [text]
    terms = [t for t in q.lower().split() if len(t) > 2]
    wins = [text[i:i+WIN] for i in range(0, min(len(text), MAX_WIN * STRIDE), STRIDE)][:MAX_WIN]
    scored = sorted([(sum(w.lower().count(t) for t in terms), w) for w in wins], reverse=True)
    return [w for _, w in scored[:TOP_WIN]] or [text[:WIN]]

# Rerankers will be loaded AFTER LLM is freed (to save memory)
ce6, ce12, colbert_model, colbert_tokenizer = None, None, None, None


CE6_CACHE, CE12_CACHE, COLBERT_CACHE = {}, {}, {}

def ce6_scores(qid, q, docs):
    need = [d for d in docs if (qid, d) not in CE6_CACHE]
    if need:
        pairs, mapping = [], []
        for d in need:
            chunks = top_windows(q, get_text(d))
            mapping.append((d, len(chunks)))
            pairs.extend((q, c) for c in chunks)
        vals = [float(x) for x in ce6.predict(pairs, batch_size=128, show_progress_bar=False)]
        idx = 0
        for d, n in mapping:
            CE6_CACHE[(qid, d)] = max(vals[idx:idx+n]) - 0.05 * math.log1p(n)
            idx += n
    return {d: CE6_CACHE[(qid, d)] for d in docs}

def ce12_scores(qid, q, docs):
    need = [d for d in docs if (qid, d) not in CE12_CACHE]
    if need:
        pairs, mapping = [], []
        for d in need:
            chunks = top_windows(q, get_text(d))
            mapping.append((d, len(chunks)))
            pairs.extend((q, c) for c in chunks)
        vals = [float(x) for x in ce12.predict(pairs, batch_size=64, show_progress_bar=False)]
        idx = 0
        for d, n in mapping:
            CE12_CACHE[(qid, d)] = max(vals[idx:idx+n]) - 0.05 * math.log1p(n)
            idx += n
    return {d: CE12_CACHE[(qid, d)] for d in docs}

def neural_ensemble_scores(qid, q_orig, q_expanded, docs):
    """Score with CE6+CE12 ensemble, blend original and expanded queries"""
    # Score with original query
    s6_orig = ce6_scores(qid, q_orig, docs)
    s12_orig = ce12_scores(qid, q_orig, docs)
    
    # Score with expanded query
    s6_exp = ce6_scores(f"{qid}_exp", q_expanded, docs)
    s12_exp = ce12_scores(f"{qid}_exp", q_expanded, docs)
    
    # Combine: 0.6 * original + 0.4 * expanded, with equal CE6/CE12
    return {d: 0.6 * (s6_orig.get(d, 0) + s12_orig.get(d, 0)) / 2 + 
               0.4 * (s6_exp.get(d, 0) + s12_exp.get(d, 0)) / 2 
            for d in docs}

@torch.no_grad()
def colbert_score_batch(query, docs, batch_size=16):
    q_enc = colbert_tokenizer(query, return_tensors="pt", padding=True, truncation=True, max_length=32).to(device)
    q_emb = colbert_model(**q_enc).last_hidden_state
    q_emb = F.normalize(q_emb, dim=-1)
    
    scores = []
    for i in range(0, len(docs), batch_size):
        batch_docs = docs[i:i+batch_size]
        d_enc = colbert_tokenizer(batch_docs, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        d_emb = colbert_model(**d_enc).last_hidden_state
        d_emb = F.normalize(d_emb, dim=-1)
        sim = torch.einsum("qld,bnd->bqn", q_emb, d_emb)
        max_sim = sim.max(dim=-1).values
        batch_scores = max_sim.sum(dim=-1).cpu().tolist()
        scores.extend(batch_scores)
    return scores

def colbert_scores(qid, q_orig, q_expanded, docs):
    q = q_expanded  # Expanded-only works best for ColBERT
    need = [d for d in docs if (qid, d) not in COLBERT_CACHE]
    if need:
        texts = [get_text(d)[:1500] for d in need]
        scores = colbert_score_batch(q, texts, batch_size=32)
        for d, s in zip(need, scores):
            COLBERT_CACHE[(qid, d)] = s
    return {d: COLBERT_CACHE[(qid, d)] for d in docs}

queries = load_queries_tsv(QUERIES_PATH)
qrels = load_qrels(QRELS_PATH)
train_qids = sorted(qrels.keys())

TOPK, RRF_K, HEAD, OUT_K = 3000, 20, 3000, 1000  # Best config
CV_FOLDS = 5

# Expansion weights: Best found so far
EXPANSION_WEIGHTS = [0.5, 0.3, 0.2]  # A, B, C weights for RRF fusion

def create_folds(qids, n_folds=CV_FOLDS, seed=4242):
    rnd = random.Random(seed)
    shuffled = qids.copy()
    rnd.shuffle(shuffled)
    fold_size = len(shuffled) // n_folds
    folds = []
    for i in range(n_folds):
        start = i * fold_size
        end = (i + 1) * fold_size if i < n_folds - 1 else len(shuffled)
        folds.append(shuffled[start:end])
    return folds

print(f"\n[config] Device: {device}")
print(f"[config] LLM QUERY EXPANSION: Mistral-7B-Instruct")
print(f"[config] 3 weights (lexical, neural, colbert) - ColBERT BACK!")
print(f"[config] lexical = RRF(6 RM3) with expanded queries")
print(f"[config] neural = avg(CE6, CE12) with 0.6*orig + 0.4*expanded")
print(f"[config] colbert = ColBERTv2 with expanded query")
print(f"[config] MULTI-EXPANSION: 3 prompts × 7 RM3 = 21 runs")
print(f"[config] HEAD = 3000, RRF k = 20")
print(f"[config] Expansion weights: A={EXPANSION_WEIGHTS[0]}, B={EXPANSION_WEIGHTS[1]}, C={EXPANSION_WEIGHTS[2]}")
print(f"[config] Previous best: CV MAP = 0.3435")
print(f"[config] Cross-validation: {CV_FOLDS}-fold CV")
print(f"[params] head: {HEAD}, topk: {TOPK}, RRF k={RRF_K}")

# Pre-expand training queries (50) + option to expand all for Stage 3
all_qids = sorted(queries.keys())
EXPAND_ALL = True  # Set to False for faster runs (only 50 queries)
expand_qids = all_qids if EXPAND_ALL else train_qids
print(f"\n[stage 0] Multi-expansion with Mistral-7B (3 prompts) for {len(expand_qids)} queries...")
multi_expansions = {}  # qid -> [exp_A, exp_B, exp_C]
for i, qid in enumerate(tqdm(expand_qids, desc="expand")):
    q = queries[qid]
    multi_expansions[qid] = expand_query_multi(q)
    if i < 2:
        print(f"\n[example {i+1}] Original: {q}")
        print(f"  [A] Synonyms:  {multi_expansions[qid][0][:100]}...")
        print(f"  [B] Technical: {multi_expansions[qid][1][:100]}...")
        print(f"  [C] Broader:   {multi_expansions[qid][2][:100]}...")

# For neural/colbert, use combined expansion (all 3 merged)
expanded_queries = {}
for qid in expand_qids:
    # Merge all expansion terms into one query
    all_terms = set()
    for exp in multi_expansions[qid]:
        all_terms.update(exp.split())
    expanded_queries[qid] = " ".join(all_terms)

# Free LLM memory
print("\n[stage 0b] Freeing LLM memory...")
del mistral_model, mistral_tokenizer
torch.cuda.empty_cache()
import gc
gc.collect()

# NOW load rerankers (after LLM is freed)
print("[loading] CE6...")
ce6 = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device)
print("[loading] CE12...")
ce12 = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2", device=device)

print("[loading] ColBERT...")
colbert_name = "colbert-ir/colbertv2.0"
colbert_tokenizer = AutoTokenizer.from_pretrained(colbert_name)
colbert_model = AutoModel.from_pretrained(colbert_name).to(device).eval()

data = {}
print("\n[stage 1] Building features (3: lexical, neural, colbert)...")
print("[stage 1] Using multi-expansion fusion for lexical retrieval")
t0 = time.time()

for i, qid in enumerate(tqdm(train_qids, desc="train"), 1):
    q = queries[qid]
    expansions = multi_expansions[qid]  # 3 different expansions
    q_expanded = expanded_queries[qid]   # Combined for neural
    
    # Run RM3 with ALL 3 expansions and fuse with weighted RRF
    weighted_scores = {}
    
    for exp_idx, q_exp in enumerate(expansions):
        exp_weight = EXPANSION_WEIGHTS[exp_idx]
        for spec in RUNSPECS:
            results = run_rm3_expanded(q, q_exp, TOPK, **spec.params)
            for rank, (docid, _) in enumerate(results, 1):
                weighted_scores[docid] = weighted_scores.get(docid, 0) + exp_weight / (RRF_K + rank)
    
    # Sort by weighted RRF score
    fused = sorted(weighted_scores.keys(), key=lambda d: weighted_scores[d], reverse=True)[:TOPK]
    lexical_rrf = weighted_scores
    head = fused[:HEAD]
    
    feat = {
        "lexical": minmax({d: lexical_rrf.get(d, 0) for d in head}),
        "neural": minmax(neural_ensemble_scores(qid, q, q_expanded, head)),
        "colbert": minmax(colbert_scores(qid, q, q_expanded, head)),
    }
    
    data[qid] = dict(fused=fused, head=head, feat=feat)
    
    if i == 1:
        print(f"[hb] head={len(head)}, features=3 (lexical, neural, colbert)")

print(f"[stage 1] done in {time.time()-t0:.1f}s")

names = ["lexical", "neural", "colbert"]

def score(d, f, w): return sum(wv * f[n].get(d, 0) for n, wv in w.items())

def evaluate_on_subset(w, eval_qids):
    run = {}
    for qid in eval_qids:
        h, f, fu = data[qid]["head"], data[qid]["feat"], data[qid]["fused"]
        scored = sorted([(d, score(d, f, w)) for d in h], key=lambda x: x[1], reverse=True)
        run[qid] = ([d for d, _ in scored] + fu[len(h):])[:OUT_K]
    subset_qrels = {q: qrels[q] for q in eval_qids if q in qrels}
    return mean_average_precision(run, subset_qrels)

def grid_search_3(eval_qids, granularity=25):
    """Grid search over 3 weights: lexical, neural, colbert"""
    best_w, best_m = None, -1
    for l in range(granularity + 1):
        for n in range(granularity + 1 - l):
            c = granularity - l - n
            w = {"lexical": l/granularity, "neural": n/granularity, "colbert": c/granularity}
            m = evaluate_on_subset(w, eval_qids)
            if m > best_m:
                best_m, best_w = m, w
    return best_w, best_m

folds = create_folds(train_qids, CV_FOLDS)
print(f"\n[CV] Created {CV_FOLDS} folds: {[len(f) for f in folds]} queries per fold")

print("\n[stage 2] Cross-validation with grid search (3 weights)...")
cv_scores, cv_weights, cv_train_scores = [], [], []

for fold_idx in range(CV_FOLDS):
    val_qids = folds[fold_idx]
    train_qids_cv = [qid for i, f in enumerate(folds) if i != fold_idx for qid in f]
    
    print(f"\n[CV fold {fold_idx+1}/{CV_FOLDS}] Train: {len(train_qids_cv)}, Val: {len(val_qids)}")
    
    t0 = time.time()
    best_w_cv, best_map_cv = grid_search_3(train_qids_cv, granularity=25)
    cv_time = time.time() - t0
    
    val_map = evaluate_on_subset(best_w_cv, val_qids)
    cv_scores.append(val_map)
    cv_train_scores.append(best_map_cv)
    cv_weights.append(best_w_cv)
    
    print(f"[CV fold {fold_idx+1}] Train MAP: {best_map_cv:.6f}, Val MAP: {val_map:.6f} ({cv_time:.1f}s)")
    print(f"[CV fold {fold_idx+1}] Weights: lex={best_w_cv['lexical']:.2f}, neural={best_w_cv['neural']:.2f}, colbert={best_w_cv['colbert']:.2f}")

cv_mean = sum(cv_scores) / len(cv_scores)
cv_std = math.sqrt(sum((s - cv_mean)**2 for s in cv_scores) / len(cv_scores))
cv_train_mean = sum(cv_train_scores) / len(cv_train_scores)

print(f"\n[CV SUMMARY]")
print(f"  Training MAP (mean): {cv_train_mean:.6f}")
print(f"  Validation MAP: {cv_mean:.6f} ± {cv_std:.6f}")
print(f"  Generalization gap: {cv_train_mean - cv_mean:.6f}")
print(f"  Fold val scores: {[f'{s:.4f}' for s in cv_scores]}")

avg_weights = {name: sum(w.get(name, 0) for w in cv_weights) / len(cv_weights) for name in names}
total = sum(avg_weights.values())
avg_weights = {k: v/total for k, v in avg_weights.items()}

print(f"\n[CV-AVERAGED WEIGHTS]")
for name in names:
    print(f"  {name}: {avg_weights[name]:.3f}")

cv_map_all = evaluate_on_subset(avg_weights, train_qids)
print(f"\n[CV-averaged] Full training MAP: {cv_map_all:.6f}")

print("\n[stage 2b] Final grid search on all data...")
t0 = time.time()
final_w, final_map = grid_search_3(train_qids, granularity=50)
print(f"[Final] Training MAP: {final_map:.6f} ({time.time()-t0:.1f}s)")
print(f"[Final] Weights: lex={final_w['lexical']:.2f}, neural={final_w['neural']:.2f}, colbert={final_w['colbert']:.2f}")

overfit_gap = final_map - cv_mean
print(f"\n[OVERFITTING CHECK]")
print(f"  Final training MAP: {final_map:.6f}")
print(f"  CV validation MAP:  {cv_mean:.6f}")
print(f"  Gap: {overfit_gap:.6f}")

if overfit_gap > 0.015:
    print(f"  ⚠️ Some overfitting detected. Using CV-averaged weights.")
    best_w, best_map = avg_weights, cv_map_all
else:
    print(f"  ✓ Good generalization. Using final weights.")
    best_w, best_map = final_w, final_map

print(f"\n" + "="*50)
print(f"FINAL RESULTS (50 training queries):")
print(f"  CV Validation MAP: {cv_mean:.6f}")
print(f"  Training MAP: {best_map:.6f}")
print(f"  Weights: lex={best_w['lexical']:.3f}, neural={best_w['neural']:.3f}, colbert={best_w['colbert']:.3f}")
print("="*50)

# ========= Stage 3: Run on expanded queries =========
stage3_qids = expand_qids if EXPAND_ALL else train_qids
print(f"\n[stage 3] Running on {len(stage3_qids)} queries with best weights...")
t0 = time.time()

# Build features for all expanded queries
all_data = {}
for i, qid in enumerate(tqdm(stage3_qids, desc="all queries"), 1):
    if qid in data:
        # Already computed for training queries
        all_data[qid] = data[qid]
        continue
    
    q = queries[qid]
    expansions = multi_expansions[qid]
    q_expanded = expanded_queries[qid]
    
    # Run RM3 with ALL 3 expansions and fuse with weighted RRF
    weighted_scores = {}
    
    for exp_idx, q_exp in enumerate(expansions):
        exp_weight = EXPANSION_WEIGHTS[exp_idx]
        for spec in RUNSPECS:
            results = run_rm3_expanded(q, q_exp, TOPK, **spec.params)
            for rank, (docid, _) in enumerate(results, 1):
                weighted_scores[docid] = weighted_scores.get(docid, 0) + exp_weight / (RRF_K + rank)
    
    fused = sorted(weighted_scores.keys(), key=lambda d: weighted_scores[d], reverse=True)[:TOPK]
    lexical_rrf = weighted_scores
    head = fused[:HEAD]
    
    feat = {
        "lexical": minmax({d: lexical_rrf.get(d, 0) for d in head}),
        "neural": minmax(neural_ensemble_scores(qid, q, q_expanded, head)),
        "colbert": minmax(colbert_scores(qid, q, q_expanded, head)),
    }
    
    all_data[qid] = dict(fused=fused, head=head, feat=feat)

# Generate final run with best weights (keep scores for output)
final_run = {}
final_scores = {}  # Store actual scores for TREC output
for qid in stage3_qids:
    h = all_data[qid]["head"]
    f = all_data[qid]["feat"]
    fu = all_data[qid]["fused"]
    scored = sorted([(d, score(d, f, best_w)) for d in h], key=lambda x: x[1], reverse=True)
    final_run[qid] = ([d for d, _ in scored] + fu[len(h):])[:OUT_K]
    # Store scores (use 0 for docs not in head)
    final_scores[qid] = {d: s for d, s in scored}
    for d in fu[len(h):]:
        if d not in final_scores[qid]:
            final_scores[qid][d] = 0.0

# Evaluate on queries that have qrels
eval_qrels = {q: qrels[q] for q in stage3_qids if q in qrels}
final_map = mean_average_precision(final_run, eval_qrels)

# Write TREC format run file
RUN_NAME = "neural_rerank"
OUTPUT_FILE = "run.txt"

with open(OUTPUT_FILE, "w") as f:
    for qid in sorted(final_run.keys()):
        docs = final_run[qid]
        for rank, docid in enumerate(docs, 1):
            # Use actual model score
            doc_score = final_scores[qid].get(docid, 0.0)
            f.write(f"{qid} Q0 {docid} {rank} {doc_score:.6f} {RUN_NAME}\n")

print(f"[stage 3] done in {time.time()-t0:.1f}s")
print(f"\n" + "="*50)
print(f"STAGE 3 RESULTS ({len(stage3_qids)} queries):")
print(f"  Queries with qrels: {len(eval_qrels)}")
print(f"  MAP on evaluated queries: {final_map:.6f}")
print(f"  Weights: lex={best_w['lexical']:.3f}, neural={best_w['neural']:.3f}, colbert={best_w['colbert']:.3f}")
print(f"  Run file saved: {OUTPUT_FILE}")
print(f"  Format: TREC 6-column (qid Q0 docid rank score {RUN_NAME})")
print("="*50)
print("\n✓ Done!")
