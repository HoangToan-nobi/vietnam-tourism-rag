import sys
import json
import pickle
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from config import (
    PROCESSED_CHUNKS_DIR,
    VECTOR_STORE_DIR,
    FAISS_INDEX_PATH,
    CHUNKS_PKL_PATH,
    EMBEDDING_MODEL_NAME,
)


def load_chunks():
    chunks = []

    json_files = list(
        PROCESSED_CHUNKS_DIR.rglob("*.json")
    )

    for file_path in json_files:
        try:
            with open(
                file_path,
                "r",
                encoding="utf-8",
            ) as f:
                chunks.append(
                    json.load(f)
                )

        except Exception as e:
            print(f"[ERROR] {file_path}")
            print(e)

    return chunks


def build_embeddings(model, chunks):
    texts = [
        chunk["content"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embeddings


def build_faiss_index(embeddings):
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(embeddings)

    return index


def save_index(index, chunks):
    VECTOR_STORE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    faiss.write_index(
        index,
        str(FAISS_INDEX_PATH),
    )

    with open(
        CHUNKS_PKL_PATH,
        "wb",
    ) as f:
        pickle.dump(chunks, f)

    print(
        f"[SAVED] {FAISS_INDEX_PATH}"
    )

    print(
        f"[SAVED] {CHUNKS_PKL_PATH}"
    )


def main():
    print("[LOADING CHUNKS]")

    chunks = load_chunks()

    print(
        f"[TOTAL CHUNKS] {len(chunks)}"
    )

    print("[LOADING MODEL]")

    model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    print("[BUILDING EMBEDDINGS]")

    embeddings = build_embeddings(
        model,
        chunks,
    )

    print("[BUILDING FAISS INDEX]")

    index = build_faiss_index(
        embeddings
    )

    save_index(index, chunks)


if __name__ == "__main__":
    main()