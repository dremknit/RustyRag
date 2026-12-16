import json
import os

import numpy as np
from datasets import load_dataset

OUT_DIR = "data"
CORPUS_N = 20_000
QUERY_N = 200
TOTAL = CORPUS_N + QUERY_N

DATASET_ID = os.environ.get("HF_DATASET", "dejanai/200k-wiki-data-embeddings-gemma")
DATASET_CONFIG = os.environ.get("HF_CONFIG") or None
EMB_COL = os.environ.get("HF_COL", "embedding")

os.makedirs(OUT_DIR, exist_ok=True)

print(f"Streaming {TOTAL} embeddings from {DATASET_ID}...")
ds = load_dataset(
    DATASET_ID,
    DATASET_CONFIG,
    split="train",
    streaming=True,
)

vecs = []
for i, row in enumerate(ds):
    if i >= TOTAL:
        break
    vecs.append(row[EMB_COL])
    if (i + 1) % 2000 == 0:
        print(f"  fetched {i + 1}/{TOTAL}")

arr = np.asarray(vecs, dtype=np.float32)
norms = np.linalg.norm(arr, axis=1, keepdims=True)
arr = arr / np.maximum(norms, 1e-12)

corpus = np.ascontiguousarray(arr[:CORPUS_N], dtype="<f4")
queries = np.ascontiguousarray(arr[CORPUS_N:], dtype="<f4")

corpus_path = os.path.join(OUT_DIR, "wiki_20k_768d.f32")
queries_path = os.path.join(OUT_DIR, "wiki_20k_768d.queries.f32")
meta_path = os.path.join(OUT_DIR, "wiki_20k_768d.meta.json")

corpus.tofile(corpus_path)
queries.tofile(queries_path)
with open(meta_path, "w") as f:
    json.dump(
        {
            "dataset": DATASET_ID,
            "corpus_n": int(corpus.shape[0]),
            "query_n": int(queries.shape[0]),
            "dims": int(corpus.shape[1]),
        },
        f,
        indent=2,
    )

print(
    f"Saved {corpus_path} ({corpus.nbytes / 1e6:.1f} MB, dims={corpus.shape[1]}) and {queries_path}"
)
