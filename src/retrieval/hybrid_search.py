import sys
import json
import pickle
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import (
    SentenceTransformer,
)

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from config import (
    FAISS_INDEX_PATH,
    CHUNKS_PKL_PATH,
    EMBEDDING_MODEL_NAME,
    TOP_K,
)

from src.retrieval.bm25_retriever import (
    BM25Retriever,
)


class HybridSearcher:
    def __init__(self):
        self.embedding_model = None

        self.faiss_index = None

        self.chunks = []

        self.bm25 = None

    def load_embedding_model(self):
        self.embedding_model = (
            SentenceTransformer(
                EMBEDDING_MODEL_NAME
            )
        )

    def load_faiss(self):
        self.faiss_index = (
            faiss.read_index(
                str(FAISS_INDEX_PATH)
            )
        )

        with open(
            CHUNKS_PKL_PATH,
            "rb",
        ) as f:
            self.chunks = pickle.load(f)

    def load_bm25(self):
        self.bm25 = BM25Retriever()

        self.bm25.load_chunks()

        self.bm25.build_index()

    def semantic_search(
        self,
        query,
        top_k=5,
    ):
        query_embedding = (
            self.embedding_model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        )

        scores, indices = (
            self.faiss_index.search(
                query_embedding,
                top_k,
            )
        )

        results = []

        for score, idx in zip(
            scores[0],
            indices[0],
        ):
            if idx == -1:
                continue

            results.append(
                {
                    "chunk": self.chunks[idx],
                    "score": float(score),
                    "source": "faiss",
                }
            )

        return results

    def keyword_search(
        self,
        query,
        top_k=5,
    ):
        bm25_results = (
            self.bm25.search(
                query=query,
                top_k=top_k,
            )
        )

        results = []

        for chunk, score in bm25_results:
            results.append(
                {
                    "chunk": chunk,
                    "score": float(score),
                    "source": "bm25",
                }
            )

        return results

    def hybrid_search(
        self,
        query,
        top_k=TOP_K,
    ):
        semantic_results = (
            self.semantic_search(
                query=query,
                top_k=top_k,
            )
        )

        keyword_results = (
            self.keyword_search(
                query=query,
                top_k=top_k,
            )
        )

        combined = {}

        for item in (
            semantic_results +
            keyword_results
        ):
            chunk_id = (
                item["chunk"]["chunk_id"]
            )

            if chunk_id not in combined:
                combined[chunk_id] = {
                    "chunk": item["chunk"],
                    "score": 0,
                }

            combined[chunk_id][
                "score"
            ] += item["score"]

        final_results = sorted(
            combined.values(),
            key=lambda x: x["score"],
            reverse=True,
        )

        return final_results[:top_k]


def main():
    searcher = HybridSearcher()

    print("[LOADING MODEL]")

    searcher.load_embedding_model()

    print("[LOADING FAISS]")

    searcher.load_faiss()

    print("[LOADING BM25]")

    searcher.load_bm25()

    while True:
        query = input("\nQuestion: ")

        if query.lower() == "exit":
            break

        results = (
            searcher.hybrid_search(
                query=query,
                top_k=5,
            )
        )

        print("\nRESULTS:\n")

        for idx, result in enumerate(
            results,
            start=1,
        ):
            chunk = result["chunk"]

            print(f"[{idx}]")

            print(
                f"Score: "
                f"{result['score']:.4f}"
            )

            print(
                f"Title: "
                f"{chunk['title']}"
            )

            print(
                f"Province: "
                f"{chunk['province']}"
            )

            print(
                f"Category: "
                f"{chunk['category']}"
            )

            print(
                f"Content: "
                f"{chunk['content'][:300]}"
            )

            print("-" * 50)


if __name__ == "__main__":
    main()