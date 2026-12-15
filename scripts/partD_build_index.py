import re
from pathlib import Path

import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.retrieval import EMBEDDING_DIMENSION, embed_texts, load_policies, policy_text


def main():
    policies = load_policies()
    doc_ids = [policy["doc_id"] for policy in policies]
    raw_texts = [policy["text"] for policy in policies]
    indexed_texts = [policy_text(policy) for policy in policies]

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    for texts in (raw_texts, indexed_texts):
        assert all(splitter.split_text(text) == [text] for text in texts)

    vectors = embed_texts(indexed_texts)
    assert len(policies) == 18
    assert vectors.shape == (len(policies), EMBEDDING_DIMENSION)
    np.testing.assert_allclose(
        np.linalg.norm(vectors, axis=1), 1.0, rtol=0, atol=1e-6
    )

    client = chromadb.PersistentClient(path="chroma_store")
    collection = client.get_or_create_collection(
        name="help_center",
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    collection.upsert(
        ids=doc_ids,
        documents=indexed_texts,
        embeddings=vectors.tolist(),
        metadatas=[{"category": doc_id.split("-")[1]} for doc_id in doc_ids],
    )
    assert collection.count() == len(policies)

    question = "How long does it take to receive a refund?"
    result = collection.query(
        query_embeddings=embed_texts([question]).tolist(),
        n_results=1,
        where={"category": "RF"},
        include=["documents", "distances", "metadatas"],
    )
    assert result["metadatas"][0][0]["category"] == "RF"

    matched_text = result["documents"][0][0]
    similarity = 1 - result["distances"][0][0]
    max_raw_length = max(map(len, raw_texts))
    max_indexed_length = max(map(len, indexed_texts))

    section = "\n".join([
        "## Policy retrieval index",
        "",
        f"- Longest policy text: **{max_raw_length} characters**.",
        f"- Longest indexed text including its policy ID: **{max_indexed_length} characters**.",
        f"- Documents in the persisted cosine collection: **{collection.count()}**.",
        f"- Embedding dimension: **{vectors.shape[1]}**. All vectors passed the unit-length check.",
        "",
        "With a 300-character chunk size, every policy stayed in one chunk, "
        "both with and without its ID. Keeping each policy together preserves "
        "its conditions and timing details.",
        "",
        f"Refund-only search (`category=RF`) for **{question}**",
        "",
        f"> {matched_text}",
        "",
        f"Cosine similarity (`1 - distance`) was **{similarity:.4f}**.",
    ])

    report_path = Path("reports/partD_support_assistant.md")
    report = report_path.read_text(encoding="utf-8")
    pattern = re.compile(r"^## Policy retrieval index\n.*?(?=^## |\Z)", re.M | re.S)

    if pattern.search(report):
        report = pattern.sub(lambda _: section + "\n\n", report)
    else:
        report = report.rstrip() + "\n\n" + section + "\n"

    report_path.write_text(report.rstrip() + "\n", encoding="utf-8")

    print(f"Longest policy text: {max_raw_length} characters")
    print(f"Longest indexed text: {max_indexed_length} characters")
    print(f"Chroma collection size: {collection.count()}")
    print(f"Refund-only result: {matched_text}")
    print(f"Cosine similarity: {similarity:.4f}")


if __name__ == "__main__":
    main()