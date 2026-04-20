# ========= Simple BM25 Baseline Model =========
# BM25 with parameter tuning (k1, b)
# For comparison with the neural reranking pipeline

!pip -q install pyserini

import os
from collections import defaultdict
from tqdm import tqdm

from pyserini.search.lucene import LuceneSearcher

# ========= Configuration =========
QUERIES_PATH = "queriesROBUST.txt"
QRELS_PATH = "qrels_50_Queries"
OUTPUT_FILE = "/content/run_bm25.res"
RUN_NAME = "bm25_baseline"
TOP_K = 1000  # Documents per query

# BM25 parameters - will be tuned
# k1: term frequency saturation (typical: 0.6-2.0)
# b: document length normalization (typical: 0.3-0.9)
K1_CANDIDATES = [0.6, 0.9, 1.2, 1.5, 1.8]
B_CANDIDATES = [0.3, 0.5, 0.7, 0.75, 0.8]
TUNE_BM25 = True  # Set to False to skip tuning and use defaults

# RM3 (Pseudo-Relevance Feedback) parameters
# fb_terms: number of expansion terms
# fb_docs: number of feedback documents  
# original_query_weight: weight of original query vs expansion
USE_RM3 = True
FB_TERMS_CANDIDATES = [10, 15, 20]
FB_DOCS_CANDIDATES = [5, 10]
OQ_WEIGHT_CANDIDATES = [0.5, 0.6, 0.7, 0.8]

# ========= Load Data =========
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

# ========= Setup Searcher =========
print("[BM25 Baseline] Loading index...")
INDEX = "robust04"
searcher = LuceneSearcher.from_prebuilt_index(INDEX)

# ========= Load Queries =========
queries = load_queries_tsv(QUERIES_PATH)
qrels = load_qrels(QRELS_PATH)
all_qids = sorted(queries.keys())
train_qids = sorted(qrels.keys())

print(f"[BM25 Baseline] Total queries: {len(all_qids)}")
print(f"[BM25 Baseline] Queries with qrels: {len(train_qids)}")

# ========= 5-Fold Cross-Validation =========
import random
import numpy as np

random.seed(42)
np.random.seed(42)

N_FOLDS = 5
shuffled_qids = train_qids.copy()
random.shuffle(shuffled_qids)
fold_size = len(shuffled_qids) // N_FOLDS
folds = [shuffled_qids[i*fold_size:(i+1)*fold_size] for i in range(N_FOLDS)]
# Handle remainder
for i, qid in enumerate(shuffled_qids[N_FOLDS*fold_size:]):
    folds[i].append(qid)

print(f"\n[CV] Created {N_FOLDS} folds: {[len(f) for f in folds]} queries per fold")

def tune_and_evaluate(train_qids_fold, val_qids_fold, qrels, queries, searcher):
    """Tune BM25+RM3 on train fold, evaluate on val fold"""
    train_qrels = {q: qrels[q] for q in train_qids_fold}
    val_qrels = {q: qrels[q] for q in val_qids_fold}
    
    # Tune BM25 parameters
    best_k1, best_b = 0.9, 0.4
    best_train_map = 0.0
    
    for k1 in K1_CANDIDATES:
        for b in B_CANDIDATES:
            searcher.set_bm25(k1=k1, b=b)
            searcher.unset_rm3()
            
            temp_run = {}
            for qid in train_qids_fold:
                hits = searcher.search(queries[qid], k=TOP_K)
                temp_run[qid] = [hit.docid for hit in hits]
            
            map_score = mean_average_precision(temp_run, train_qrels)
            if map_score > best_train_map:
                best_train_map = map_score
                best_k1, best_b = k1, b
    
    # Set best BM25
    searcher.set_bm25(k1=best_k1, b=best_b)
    
    # Tune RM3 parameters
    best_fb_terms, best_fb_docs, best_oq_weight = 10, 10, 0.5
    use_rm3 = False
    
    if USE_RM3:
        for fb_terms in FB_TERMS_CANDIDATES:
            for fb_docs in FB_DOCS_CANDIDATES:
                for oq_weight in OQ_WEIGHT_CANDIDATES:
                    searcher.set_rm3(fb_terms=fb_terms, fb_docs=fb_docs, original_query_weight=oq_weight)
                    
                    temp_run = {}
                    for qid in train_qids_fold:
                        hits = searcher.search(queries[qid], k=TOP_K)
                        temp_run[qid] = [hit.docid for hit in hits]
                    
                    map_score = mean_average_precision(temp_run, train_qrels)
                    if map_score > best_train_map:
                        best_train_map = map_score
                        best_fb_terms, best_fb_docs, best_oq_weight = fb_terms, fb_docs, oq_weight
                        use_rm3 = True
    
    # Set final parameters for this fold
    searcher.set_bm25(k1=best_k1, b=best_b)
    if use_rm3:
        searcher.set_rm3(fb_terms=best_fb_terms, fb_docs=best_fb_docs, original_query_weight=best_oq_weight)
    else:
        searcher.unset_rm3()
    
    # Evaluate on validation fold
    val_run = {}
    for qid in val_qids_fold:
        hits = searcher.search(queries[qid], k=TOP_K)
        val_run[qid] = [hit.docid for hit in hits]
    
    val_map = mean_average_precision(val_run, val_qrels)
    
    return {
        'k1': best_k1, 'b': best_b,
        'fb_terms': best_fb_terms, 'fb_docs': best_fb_docs, 'oq_weight': best_oq_weight,
        'use_rm3': use_rm3,
        'train_map': best_train_map, 'val_map': val_map
    }

# Run cross-validation
print(f"\n[CV] Running {N_FOLDS}-fold cross-validation...")
cv_results = []

for fold_idx in range(N_FOLDS):
    val_qids = folds[fold_idx]
    train_qids_fold = [q for i, f in enumerate(folds) for q in f if i != fold_idx]
    
    result = tune_and_evaluate(train_qids_fold, val_qids, qrels, queries, searcher)
    cv_results.append(result)
    
    rm3_str = f", RM3({result['fb_terms']},{result['fb_docs']},{result['oq_weight']:.1f})" if result['use_rm3'] else ""
    print(f"  Fold {fold_idx+1}/{N_FOLDS}: Train MAP={result['train_map']:.4f}, Val MAP={result['val_map']:.4f} | k1={result['k1']:.1f}, b={result['b']:.2f}{rm3_str}")

# CV Summary
train_maps = [r['train_map'] for r in cv_results]
val_maps = [r['val_map'] for r in cv_results]
cv_train_map = np.mean(train_maps)
cv_val_map = np.mean(val_maps)
cv_val_std = np.std(val_maps)
gap = cv_train_map - cv_val_map

print(f"\n[CV SUMMARY]")
print(f"  Training MAP (mean): {cv_train_map:.4f}")
print(f"  Validation MAP: {cv_val_map:.4f} ± {cv_val_std:.4f}")
print(f"  Generalization gap: {gap:.4f}")
print(f"  Fold val scores: {[f'{v:.4f}' for v in val_maps]}")

if gap > 0.02:
    print(f"  ⚠️ Warning: gap > 0.02 suggests some overfitting")
else:
    print(f"  ✓ Good generalization")

# Use CV-averaged parameters for final run
avg_k1 = np.mean([r['k1'] for r in cv_results])
avg_b = np.mean([r['b'] for r in cv_results])
# Round to nearest candidate
K1 = min(K1_CANDIDATES, key=lambda x: abs(x - avg_k1))
B = min(B_CANDIDATES, key=lambda x: abs(x - avg_b))

# Check if RM3 helped in majority of folds
rm3_helped = sum(1 for r in cv_results if r['use_rm3']) > N_FOLDS // 2
if rm3_helped and USE_RM3:
    avg_fb_terms = int(np.mean([r['fb_terms'] for r in cv_results if r['use_rm3']]))
    avg_fb_docs = int(np.mean([r['fb_docs'] for r in cv_results if r['use_rm3']]))
    avg_oq_weight = np.mean([r['oq_weight'] for r in cv_results if r['use_rm3']])
    best_fb_terms = min(FB_TERMS_CANDIDATES, key=lambda x: abs(x - avg_fb_terms))
    best_fb_docs = min(FB_DOCS_CANDIDATES, key=lambda x: abs(x - avg_fb_docs))
    best_oq_weight = min(OQ_WEIGHT_CANDIDATES, key=lambda x: abs(x - avg_oq_weight))
    searcher.set_rm3(fb_terms=best_fb_terms, fb_docs=best_fb_docs, original_query_weight=best_oq_weight)
    RUN_NAME = "bm25_rm3_cv"
    print(f"\n[Final] Using BM25 k1={K1:.1f}, b={B:.2f} + RM3({best_fb_terms},{best_fb_docs},{best_oq_weight:.1f})")
else:
    searcher.unset_rm3()
    best_fb_terms, best_fb_docs, best_oq_weight = 0, 0, 0
    print(f"\n[Final] Using BM25 k1={K1:.1f}, b={B:.2f} (no RM3)")

searcher.set_bm25(k1=K1, b=B)
bm25_map = cv_val_map  # For comparison later

# ========= Get all document IDs from the index for padding =========
print(f"\n[BM25 Baseline] Getting all document IDs from index...")

# Use searcher's num_docs property and doc() method
total_docs = searcher.num_docs
print(f"  Total documents in index: {total_docs}")

# Get all document IDs by iterating through internal IDs
all_docids = []
for i in range(total_docs):
    try:
        doc = searcher.doc(i)  # Get document by internal ID
        if doc:
            docid = doc.docid()
            if docid:
                all_docids.append(docid)
    except:
        pass
    
    # Progress every 100k docs
    if (i + 1) % 100000 == 0:
        print(f"  Processed {i+1}/{total_docs} docs...")

print(f"  Document pool size: {len(all_docids)}")

# ========= Run Retrieval =========
print(f"\n[BM25 Baseline] Running retrieval...")
run = {}
run_scores = {}
queries_padded = 0

for qid in tqdm(all_qids, desc="BM25 retrieval"):
    query = queries[qid]
    hits = searcher.search(query, k=TOP_K)
    
    docs = [hit.docid for hit in hits]
    scores = {hit.docid: hit.score for hit in hits}
    
    original_count = len(docs)
    
    # If we don't have enough docs, pad with documents from the pool
    if len(docs) < TOP_K:
        queries_padded += 1
        seen = set(docs)
        
        # Get the lowest score for padding
        min_score = min(scores.values()) if scores else 0.0
        
        # Add documents from the pool that aren't already in results
        for docid in all_docids:
            if docid not in seen:
                docs.append(docid)
                # Assign decreasing scores below the minimum
                scores[docid] = min_score - (len(docs) - original_count) * 1e-6
                seen.add(docid)
                if len(docs) >= TOP_K:
                    break
    
    run[qid] = docs[:TOP_K]
    run_scores[qid] = scores

print(f"\n[BM25 Baseline] Queries that needed padding: {queries_padded}")

# ========= Evaluate on Training Queries =========
train_run = {qid: run[qid] for qid in train_qids}
final_map = mean_average_precision(train_run, qrels)
print(f"[BM25 Baseline] MAP on 50 training queries: {final_map:.4f}")

# ========= Verify Output =========
min_docs = min(len(run[qid]) for qid in all_qids)
max_docs = max(len(run[qid]) for qid in all_qids)
print(f"[BM25 Baseline] Documents per query: min={min_docs}, max={max_docs}")

# ========= Write TREC Run File =========
print(f"\n[BM25 Baseline] Writing run file to {OUTPUT_FILE}...")

with open(OUTPUT_FILE, "w") as f:
    for qid in sorted(run.keys()):
        docs = run[qid]
        for rank, docid in enumerate(docs, 1):
            score = run_scores[qid].get(docid, 0.0)
            f.write(f"{qid} Q0 {docid} {rank} {score:.6f} {RUN_NAME}\n")

# Verify file
line_count = sum(1 for _ in open(OUTPUT_FILE))
print(f"[BM25 Baseline] Written {line_count} lines ({line_count // len(all_qids)} per query)")

rm3_info = ""
if rm3_helped and USE_RM3:
    rm3_info = f"\n  RM3: fb_terms={best_fb_terms}, fb_docs={best_fb_docs}, oq_weight={best_oq_weight:.1f}"

print(f"""
==================================================
BM25 BASELINE RESULTS:
  Parameters: k1={K1:.1f}, b={B:.2f}{rm3_info}
  
  CV Validation MAP: {cv_val_map:.4f} ± {cv_val_std:.4f}
  Training MAP (mean): {cv_train_map:.4f}
  Generalization gap: {gap:.4f}
  
  Final run MAP (all 50): {final_map:.4f}
  Total queries: {len(all_qids)}
  Documents per query: {TOP_K}
  Run file: {OUTPUT_FILE}
==================================================
""")

