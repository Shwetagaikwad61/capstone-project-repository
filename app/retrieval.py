import re
from collections import defaultdict

import chromadb
from rank_bm25 import BM25Okapi

import json
from functools import lru_cache
from pathlib import Path



from sentence_transformers import CrossEncoder, SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


def load_policies():
    return json.loads(Path("data/help_center.json").read_text(encoding="utf-8"))


def policy_text(policy):
    return f"{policy['doc_id']}: {policy['text']}"


@lru_cache(maxsize=1)
def load_embedder():
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed_texts(texts):
    return load_embedder().encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )
@lru_cache(maxsize=1)
def open_collection():
    client = chromadb.PersistentClient(path="chroma_store")
    return client.get_collection(name="help_center", embedding_function=None)


def dense_hits(question, top_k=10):
    result = open_collection().query(
        query_embeddings=embed_texts([question]).tolist(),
        n_results=top_k,
        include=["distances"],
    )
    return [
        (doc_id, 1 - distance)
        for doc_id, distance in zip(result["ids"][0], result["distances"][0])
    ]


def dense_search(question, top_k=10):
    return [doc_id for doc_id, _ in dense_hits(question, top_k)]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def load_bm25():
    policies = load_policies()
    doc_ids = [policy["doc_id"] for policy in policies]
    corpus = [tokenize(policy_text(policy)) for policy in policies]
    return doc_ids, BM25Okapi(corpus)


def bm25_search(question, top_k=10):
    doc_ids, index = load_bm25()
    scores = index.get_scores(tokenize(question))
    matches = [(doc_id, score) for doc_id, score in zip(doc_ids, scores) if score > 0]
    ranked = sorted(matches, key=lambda match: (-match[1], match[0]))
    return [doc_id for doc_id, _ in ranked[:top_k]]


def hybrid_search(question, top_k=10):
    fused_scores = defaultdict(float)
    for ranking in (dense_search(question), bm25_search(question)):
        for rank, doc_id in enumerate(ranking, start=1):
            fused_scores[doc_id] += 1 / (60 + rank)

    return sorted(fused_scores, key=lambda doc_id: (-fused_scores[doc_id], doc_id))[:top_k]
@lru_cache(maxsize=1)
def load_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu")


@lru_cache(maxsize=1)
def indexed_policies_by_id():
    return {policy["doc_id"]: policy_text(policy) for policy in load_policies()}


def reranked_search(question, top_k=10):
    candidates = hybrid_search(question, top_k=10)
    policies = indexed_policies_by_id()
    pairs = [(question, policies[doc_id]) for doc_id in candidates]

    scores = load_reranker().predict(pairs, show_progress_bar=False)
    reranked = sorted(zip(candidates, scores), key=lambda pair: -pair[1])

    return [doc_id for doc_id, _ in reranked[:top_k]]