"""Hybrid search over PubMedQA. Run: python hybrid_search.py"""

# --- Step 1 ---
import json
import numpy as np
import pandas as pd
from datasets import load_dataset
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, SparseVector, PointStruct, QueryRequest,
                                  SparseIndexParams, SparseVectorParams, VectorParams, ScoredPoint)


# --- Step 2 ---
dataset = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train")

print("Total instances:", len(dataset))
print("Features:", list(dataset.features))

df = dataset.select(range(100)).to_pandas()
df.head()


# --- Step 3 ---
print("Duplicate pubid values:", df["pubid"].duplicated().sum())

for col in ["question", "long_answer"]:
    print(f"{col}: missing={df[col].isna().sum()}, empty={(df[col].str.strip() == '').sum()}")

print("\nfinal_decision distribution:")
print(df["final_decision"].value_counts())


# --- Step 4 ---
def build_document(row):
    """Labelled context paragraphs + conclusion. The question is deliberately left out."""
    context = row["context"]
    parts = [f"[{label}] {text}" for label, text in zip(context["labels"], context["contexts"])]
    parts.append(f"[CONCLUSION] {row['long_answer']}")
    return "\n".join(parts)

df["combined_text"] = df.apply(build_document, axis=1)
print(df["combined_text"].iloc[0])

print("\n--- Sample questions ---")
for i in range(8):
    print(i, df["question"].iloc[i])


# --- Step 5 ---
sparse_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")
dense_model = TextEmbedding(model_name="BAAI/bge-large-en-v1.5")

def make_sparse_embedding(texts):
    return list(sparse_model.embed(texts))

def make_dense_embedding(texts):
    return list(dense_model.embed(texts))


# --- Step 6 ---
texts = df["combined_text"].tolist()
df["sparse_embedding"] = make_sparse_embedding(texts)
df["dense_embedding"] = make_dense_embedding(texts)

print("Dense vector size:", len(df["dense_embedding"].iloc[0]))
print("Non-zero words in first sparse vector:", len(df["sparse_embedding"].iloc[0].indices))


# --- Step 7 ---
client = QdrantClient(":memory:")
COLLECTION = "pubmedqa"

client.create_collection(
    collection_name=COLLECTION,
    vectors_config={"text-dense": VectorParams(size=1024, distance=Distance.COSINE)},
    sparse_vectors_config={"text-sparse": SparseVectorParams(index=SparseIndexParams(on_disk=False))},
)
print("Collection created")


# --- Step 8 ---
def make_points(df):
    points = []
    for idx, row in df.iterrows():
        sparse = row["sparse_embedding"]
        points.append(PointStruct(
            id=int(idx),
            payload={"text": row["combined_text"], "pubid": int(row["pubid"]),
                     "question": row["question"], "final_decision": row["final_decision"]},
            vector={
                "text-dense": row["dense_embedding"].tolist(),
                "text-sparse": SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
            },
        ))
    return points

client.upsert(collection_name=COLLECTION, points=make_points(df))
print("Points stored:", client.count(COLLECTION).count)


# --- Step 9 ---
def search(query_text, top_k=10):
    """Returns [dense_results, sparse_results]."""
    dense = make_dense_embedding([query_text])[0]
    sparse = make_sparse_embedding([query_text])[0]

    responses = client.query_batch_points(
        collection_name=COLLECTION,
        requests=[
            QueryRequest(query=dense.tolist(), using="text-dense", limit=top_k, with_payload=True),
            QueryRequest(query=SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
                         using="text-sparse", limit=top_k, with_payload=True),
        ],
    )
    return [r.points for r in responses]


# --- Step 10 ---
queries = {
    "exact keyword": "psammaplin A",
    "meaning / paraphrase": "male hormone levels measured in blood and spit",
    "concept": "can chemical tags on a growth gene be linked to heavier newborns",
}

for kind, query in queries.items():
    print(f"\n=== {kind}: {query!r} ===")
    for name, results in zip(["DENSE", "SPARSE"], search(query)):
        print(f"  {name}")
        for r in results[:5]:
            preview = r.payload["text"][:90].replace("\n", " ")
            print(f"    {r.score:7.3f}  id={r.id:<3} {preview}...")


# --- Step 11 ---
def rank_list(search_result):
    """Qdrant ScoredPoints -> [(id, rank)], rank starting at 1."""
    return [(point.id, rank) for rank, point in enumerate(search_result, start=1)]

def rrf(rank_lists, k=60, default_rank=1000):
    """Fuse rank lists: score = sum of 1 / (k + rank). Missing items get default_rank."""
    ranks = [dict(lst) for lst in rank_lists]
    all_ids = set().union(*ranks)
    scores = {i: sum(1 / (k + r.get(i, default_rank)) for r in ranks) for i in all_ids}
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


# --- Step 12 ---
query = queries["meaning / paraphrase"]
dense_res, sparse_res = search(query)
dense_ids = {p.id for p in dense_res}
sparse_ids = {p.id for p in sparse_res}
fused = rrf([rank_list(dense_res), rank_list(sparse_res)])

print(f"Query: {query!r}\n")
for rank, (doc_id, score) in enumerate(fused[:10], start=1):
    source = "BOTH" if doc_id in dense_ids & sparse_ids else "Dense only" if doc_id in dense_ids else "Sparse only"
    preview = df.loc[doc_id, "combined_text"][:90].replace("\n", " ")
    print(f"{rank:2}. [{source:11}] score={score:.4f} id={doc_id:<3} {preview}...")

print(f"\nIn both: {len(dense_ids & sparse_ids)}, dense only: {len(dense_ids - sparse_ids)}, sparse only: {len(sparse_ids - dense_ids)}")

# ---- Extra: score all three methods on all 100 questions ----
# Each question's own abstract is the correct answer (the question is not in the document text).
import matplotlib.pyplot as plt

found = {"Dense": [], "Sparse": [], "Hybrid (RRF)": []}
for correct_id, question in df["question"].items():
    d, s = search(question)
    rankings = {"Dense": [p.id for p in d], "Sparse": [p.id for p in s],
                "Hybrid (RRF)": [i for i, _ in rrf([rank_list(d), rank_list(s)])][:10]}
    for name, ids in rankings.items():
        found[name].append(ids.index(correct_id) + 1 if correct_id in ids else None)

metrics = pd.DataFrame({
    name: {"Hit@1": np.mean([r == 1 for r in ranks]),
           "Hit@3": np.mean([r is not None and r <= 3 for r in ranks]),
           "MRR@10": np.mean([1 / r if r else 0 for r in ranks])}
    for name, ranks in found.items()
}).T.round(3)
print("\n", metrics.to_string())

metrics.plot.bar(rot=0, figsize=(8, 4), ylim=(0, 1.1), title="Retrieval quality on 100 questions")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# ---- Harder test: short searches, only the 3 longest words of each question ----
import re

def shorten(question):
    words = re.findall(r"[A-Za-z0-9-]+", question)
    keep = set(sorted(words, key=len, reverse=True)[:3])
    return " ".join(w for w in words if w in keep)

hard = {"Dense": [], "Sparse": [], "Hybrid (RRF)": []}
for correct_id, question in df["question"].items():
    d, s = search(shorten(question))
    rankings = {"Dense": [p.id for p in d], "Sparse": [p.id for p in s],
                "Hybrid (RRF)": [i for i, _ in rrf([rank_list(d), rank_list(s)])][:10]}
    for name, ids in rankings.items():
        hard[name].append(ids.index(correct_id) + 1 if correct_id in ids else None)

hard_metrics = pd.DataFrame({
    name: {"Hit@1": np.mean([r == 1 for r in ranks]),
           "Hit@3": np.mean([r is not None and r <= 3 for r in ranks]),
           "MRR@10": np.mean([1 / r if r else 0 for r in ranks])}
    for name, ranks in hard.items()
}).T.round(3)
print("\nShort 3-word searches:\n", hard_metrics.to_string())

hard_metrics.plot.bar(rot=0, figsize=(8, 4), ylim=(0, 1.1), title="Short 3-word searches on 100 documents")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
