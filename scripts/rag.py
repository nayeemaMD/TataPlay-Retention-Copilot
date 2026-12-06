from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from llm_client import call_llm
import mock_llm


ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "data" / "policies"
EVAL_FILE = ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_FILE = OUTPUT_DIR / "rag_eval.csv"

POLICY_FILES = [
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_and_refund_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
]

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 3

# Fixed threshold selected after inspecting answerable and
# unanswerable validation-query similarity scores.
SIMILARITY_THRESHOLD = 0.32

FALLBACK = "I don't have enough information to answer that."


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks using character positions."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > overlap >= 0.")

    chunks = []
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap

    return chunks


def load_policy_documents():
    documents = []

    for filename in POLICY_FILES:
        path = POLICY_DIR / filename

        if not path.exists():
            raise FileNotFoundError(f"Missing policy file: {path}")

        text = path.read_text(encoding="utf-8").strip()
        documents.append((filename, text))

    return documents


def build_collection(documents, size=400, overlap=60):
    """Build an in-memory Chroma collection using cosine distance."""
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    client = chromadb.Client()

    collection_name = f"tataplay_policy_{size}_{overlap}"

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function,
    )

    ids = []
    texts = []
    metadatas = []

    for filename, document in documents:
        chunks = chunk_text(document, size, overlap)

        for index, chunk in enumerate(chunks):
            ids.append(f"{filename}__chunk_{index}")
            texts.append(chunk)
            metadatas.append({
                "source": filename,
                "chunk": index,
            })

    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
    )

    print(f"\nCHUNKING: size={size}, overlap={overlap}")
    print("Total policy chunks:", len(texts))

    for filename in POLICY_FILES:
        count = sum(
            metadata["source"] == filename
            for metadata in metadatas
        )
        print(f"  {filename}: {count}")

    return client, collection


def retrieve(collection, query, k=3):
    """Retrieve top-k chunks and convert cosine distance to similarity."""
    result = collection.query(
        query_texts=[query],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    matches = []

    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        matches.append({
            "source": metadata["source"],
            "chunk": metadata["chunk"],
            "similarity": 1.0 - float(distance),
            "text": document,
        })

    return matches


def answer(question, collection):
    """Answer only when retrieval similarity meets the threshold."""
    matches = retrieve(collection, question, TOP_K)

    if not matches:
        return FALLBACK, matches

    if matches[0]["similarity"] < SIMILARITY_THRESHOLD:
        return FALLBACK, matches

    context = "\n\n".join(
        f"[{match['source']}]\n{match['text']}"
        for match in matches
    )

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer the question using only "
                "the supplied context. Do not use outside knowledge. "
                "If the context does not contain enough information, "
                f"reply exactly: {FALLBACK}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION:\n{question}"
            ),
        },
    ]

    return call_llm(messages), matches


def keyword_baseline(question, documents):
    """Rank policies by shared non-stopword vocabulary."""
    question_words = (
        set(re.findall(r"[a-z]+", question.lower()))
        - mock_llm.STOP
    )

    scores = []

    for filename, document in documents:
        document_words = (
            set(re.findall(r"[a-z]+", document.lower()))
            - mock_llm.STOP
        )

        score = len(question_words & document_words)
        scores.append((score, filename))

    # Highest score first; alphabetical filename breaks ties.
    scores.sort(key=lambda item: (-item[0], item[1]))

    return scores[0][1]


def normalize(text):
    return re.sub(r"\s+", " ", str(text).strip().lower())


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"{OUTPUT_FILE} already exists. "
            "Move or back it up before generating a new evaluation."
        )

    documents = load_policy_documents()

    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("Embedding dimension:", model.get_embedding_dimension())

    # Build the required 400/60 collection.
    client, collection = build_collection(
        documents,
        CHUNK_SIZE,
        CHUNK_OVERLAP,
    )

    evaluation = pd.read_csv(EVAL_FILE)
    mock_llm.reset()

    rows = []

    for _, item in evaluation.iterrows():
        question = str(item["question"])
        expected_file = item["expected_file"]

        is_answerable = pd.notna(expected_file)
        expected_file = (
            str(expected_file) if is_answerable else None
        )

        matches = retrieve(collection, question, TOP_K)
        top1 = matches[0]

        hit_at_3 = (
            any(m["source"] == expected_file for m in matches)
            if is_answerable else None
        )

        grounded_answer, _ = answer(question, collection)

        # Deliberately ungrounded comparison: no policy context.
        ungrounded_answer = call_llm([
            {
                "role": "system",
                "content": "You are a general customer support assistant.",
            },
            {
                "role": "user",
                "content": question,
            },
        ])

        expected_fact = item["expected_fact"]

        fact_correct = (
            normalize(expected_fact) in normalize(grounded_answer)
            if is_answerable else None
        )

        rows.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1["source"],
            "top1_similarity": round(top1["similarity"], 6),
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer,
            "expected_fact_correct": fact_correct,
            "keyword_top1": keyword_baseline(question, documents),
        })

    results = pd.DataFrame(rows)

    # Compare smaller chunks using the same embedding model.
    small_client, small_collection = build_collection(
        documents,
        size=200,
        overlap=30,
    )

    small_hits = []
    small_fact_correct = []

    for _, item in evaluation.iterrows():
        expected_file = item["expected_file"]
        question = str(item["question"])

        if pd.isna(expected_file):
            continue

        matches = retrieve(small_collection, question, TOP_K)

        small_hits.append(
            any(m["source"] == expected_file for m in matches)
        )

        context = "\n\n".join(
            f"[{m['source']}]\n{m['text']}"
            for m in matches
        )

        small_answer = call_llm([
            {
                "role": "system",
                "content": (
                    "POLICY ASSISTANT. Answer using only the supplied "
                    f"context. If insufficient, reply exactly: {FALLBACK}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"CONTEXT:\n{context}\n\n"
                    f"QUESTION:\n{question}"
                ),
            },
        ])

        small_fact_correct.append(
            normalize(item["expected_fact"]) in normalize(small_answer)
        )

    results.to_csv(OUTPUT_FILE, index=False)

    answerable = results[results["expected_file"].notna()]
    unanswerable = results[results["expected_file"].isna()]

    semantic_correct = (
        answerable["top1_source"] == answerable["expected_file"]
    ).sum()

    keyword_correct = (
        answerable["keyword_top1"] == answerable["expected_file"]
    ).sum()

    grounded_correct = answerable["expected_fact_correct"].sum()
    fallback_correct = (
        unanswerable["grounded_answer"].apply(normalize)
        == normalize(FALLBACK)
    ).sum()

    print("\n" + "=" * 60)
    print("RAG EVALUATION RESULTS")
    print("=" * 60)

    print("Total questions:", len(results))
    print("Answerable:", len(answerable))
    print("Unanswerable:", len(unanswerable))

    print(
        f"\nSemantic top-1 source accuracy: "
        f"{semantic_correct}/{len(answerable)}"
    )
    print(
        f"Semantic hit@3: "
        f"{answerable['hit_at_3'].sum()}/{len(answerable)}"
    )
    print(
        f"Keyword top-1 accuracy: "
        f"{keyword_correct}/{len(answerable)}"
    )
    print(
        f"Grounded expected facts correct: "
        f"{grounded_correct}/{len(answerable)}"
    )
    print(
        f"Unanswerable fallback correct: "
        f"{fallback_correct}/{len(unanswerable)}"
    )

    print("\nSIMILARITY SCORES")
    print(
        "Answerable min / max / mean:",
        round(answerable["top1_similarity"].min(), 3),
        round(answerable["top1_similarity"].max(), 3),
        round(answerable["top1_similarity"].mean(), 3),
    )
    print(
        "Unanswerable scores:",
        unanswerable["top1_similarity"].round(3).tolist(),
    )
    print("Threshold:", SIMILARITY_THRESHOLD)

    print("\nSMALL CHUNK COMPARISON (200/30)")
    print(f"Hit@3: {sum(small_hits)}/{len(small_hits)}")
    print(
        f"Grounded facts correct: "
        f"{sum(small_fact_correct)}/{len(small_fact_correct)}"
    )

    print("\nOUTPUT")
    print(OUTPUT_FILE)
    print("Rows:", len(results))
    print("Columns:", results.columns.tolist())
    print("Mock API calls including retries:", mock_llm._state["calls"])

    print("\nRAG SCRIPT COMPLETED")


if __name__ == "__main__":
    main()
