# ========= Simple QLD Baseline Model =========
# Query Likelihood with Dirichlet Smoothing
# For comparison with the neural reranking pipeline

!pip -q install pyserini

import os
from collections import defaultdict
from tqdm import tqdm

from pyserini.search.lucene import LuceneSearcher

# ========= Configuration =========
QUERIES_PATH = "queriesROBUST.txt"
QRELS_PATH = "qrels_50_Queries"
OUTPUT_FILE = "/content/run_qld.res"
RUN_NAME = "qld_baseline"
TOP_K = 1000  # Documents per query

# Dirichlet smoothing parameter (mu) - will be tuned
# Typical values: 500-3000 for different collections
MU_CANDIDATES = [500, 1000, 1500, 2000, 2500, 3000]
TUNE_MU = True  # Set to False to skip tuning and use default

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
print("[QLD Baseline] Loading index...")
INDEX = "robust04"
searcher = LuceneSearcher.from_prebuilt_index(INDEX)

# ========= Load Queries =========
queries = load_queries_tsv(QUERIES_PATH)
qrels = load_qrels(QRELS_PATH)
all_qids = sorted(queries.keys())
train_qids = sorted(qrels.keys())

print(f"[QLD Baseline] Total queries: {len(all_qids)}")
print(f"[QLD Baseline] Queries with qrels: {len(train_qids)}")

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

def tune_and_evaluate_qld(train_qids_fold, val_qids_fold, qrels, queries, searcher):
    """Tune QLD mu on train fold, evaluate on val fold"""
    train_qrels = {q: qrels[q] for q in train_qids_fold}
    val_qrels = {q: qrels[q] for q in val_qids_fold}
    
    # Tune mu parameter
    best_mu = MU_CANDIDATES[0]
    best_train_map = 0.0
    
    for mu in MU_CANDIDATES:
        searcher.set_qld(mu=mu)
        
        temp_run = {}
        for qid in train_qids_fold:
            hits = searcher.search(queries[qid], k=TOP_K)
            temp_run[qid] = [hit.docid for hit in hits]
        
        map_score = mean_average_precision(temp_run, train_qrels)
        if map_score > best_train_map:
            best_train_map = map_score
            best_mu = mu
    
    # Set best mu and evaluate on validation fold
    searcher.set_qld(mu=best_mu)
    
    val_run = {}
    for qid in val_qids_fold:
        hits = searcher.search(queries[qid], k=TOP_K)
        val_run[qid] = [hit.docid for hit in hits]
    
    val_map = mean_average_precision(val_run, val_qrels)
    
    return {'mu': best_mu, 'train_map': best_train_map, 'val_map': val_map}

# Run cross-validation
print(f"\n[CV] Running {N_FOLDS}-fold cross-validation...")
cv_results = []

for fold_idx in range(N_FOLDS):
    val_qids = folds[fold_idx]
    train_qids_fold = [q for i, f in enumerate(folds) for q in f if i != fold_idx]
    
    result = tune_and_evaluate_qld(train_qids_fold, val_qids, qrels, queries, searcher)
    cv_results.append(result)
    
    print(f"  Fold {fold_idx+1}/{N_FOLDS}: Train MAP={result['train_map']:.4f}, Val MAP={result['val_map']:.4f} | mu={result['mu']}")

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

# Use CV-averaged mu for final run
avg_mu = np.mean([r['mu'] for r in cv_results])
MU = min(MU_CANDIDATES, key=lambda x: abs(x - avg_mu))

# Set final QLD parameters
searcher.set_qld(mu=MU)
print(f"\n[Final] Using Dirichlet smoothing with mu={MU}")

# ========= Get all document IDs from the index for padding =========
print(f"\n[QLD Baseline] Getting all document IDs from index...")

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
print(f"\n[QLD Baseline] Running retrieval...")
run = {}
run_scores = {}
queries_padded = 0

for qid in tqdm(all_qids, desc="QLD retrieval"):
    query = queries[qid]
    hits = searcher.search(query, k=TOP_K)
    
    docs = [hit.docid for hit in hits]
    scores = {hit.docid: hit.score for hit in hits}
    
    original_count = len(docs)
    
    # If we don't have enough docs, pad with documents from the pool
    if len(docs) < TOP_K:
        queries_padded += 1
        existing = set(docs)
        min_score = min(scores.values()) if scores else 0.0
        
        # Add documents from pool that aren't already in results
        pad_count = 0
        for docid in all_docids:
            if docid not in existing:
                docs.append(docid)
                pad_count += 1
                scores[docid] = min_score - 0.001 * pad_count  # Decreasing scores
                if len(docs) >= TOP_K:
                    break
        
        # If still not enough (shouldn't happen), report it
        if len(docs) < TOP_K:
            print(f"  WARNING: Query {qid} only has {len(docs)} docs (needed {TOP_K})")
    
    run[qid] = docs[:TOP_K]
    run_scores[qid] = scores

# Verify all queries have exactly TOP_K docs
short_queries = [qid for qid, docs in run.items() if len(docs) < TOP_K]
if short_queries:
    print(f"\n[QLD Baseline] WARNING: {len(short_queries)} queries have fewer than {TOP_K} docs!")
else:
    print(f"\n[QLD Baseline] ✓ All queries have exactly {TOP_K} documents")

print(f"  Queries that needed padding: {queries_padded}")

# ========= Evaluate on labeled queries =========
eval_run = {q: run[q] for q in train_qids if q in run}
map_score = mean_average_precision(eval_run, qrels)
print(f"\n[QLD Baseline] MAP on {len(train_qids)} labeled queries: {map_score:.6f}")

# ========= Write TREC Output =========
print(f"\n[QLD Baseline] Writing to {OUTPUT_FILE}...")
with open(OUTPUT_FILE, "w") as f:
    for qid in sorted(run.keys()):
        docs = run[qid]
        for rank, docid in enumerate(docs, 1):
            score = run_scores[qid].get(docid, 0.0)
            f.write(f"{qid} Q0 {docid} {rank} {score:.6f} {RUN_NAME}\n")

# Verify file
if os.path.exists(OUTPUT_FILE):
    file_size = os.path.getsize(OUTPUT_FILE)
    print(f"[QLD Baseline] ✓ File saved: {OUTPUT_FILE} ({file_size:,} bytes)")

print(f"""
==================================================
QLD BASELINE RESULTS
==================================================
  Model: Query Likelihood with Dirichlet (mu={MU})
  
  CV Validation MAP: {cv_val_map:.4f} ± {cv_val_std:.4f}
  Training MAP (mean): {cv_train_map:.4f}
  Generalization gap: {gap:.4f}
  
  Final run MAP (all 50): {map_score:.4f}
  Queries in run file: {len(run)}
  Documents per query: {TOP_K}
  Output file: {OUTPUT_FILE}
==================================================
""")

# Download
try:
    from google.colab import files
    files.download(OUTPUT_FILE)
    print("✓ Download started!")
except:
    print(f"Run manually: files.download('{OUTPUT_FILE}')")

