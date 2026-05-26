import sys
import json

from pathlib import Path
from rank_bm25 import BM25Okapi

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from config import (
    PROCESSED_CHUNKS_DIR,
)
from src.utils.text import (
    build_search_text,
    tokenize_for_search,
)


class BM25Retriever:
    def __init__(self):
        self.chunks = []

        self.tokenized_corpus = []

        self.bm25 = None

    def load_chunks(self):
        json_files = list(
            PROCESSED_CHUNKS_DIR.rglob(
                "*.json"
            )
        )

        for file_path in json_files:
            try:
                with open(
                    file_path,
                    "r",
                    encoding="utf-8",
                ) as f:
                    self.chunks.append(
                        json.load(f)
                    )

            except Exception as e:
                print(f"[ERROR] {file_path}")
                print(e)

    def build_index(self):
        self.tokenized_corpus = [
            tokenize_for_search(
                build_search_text(
                    title=chunk.get("title", ""),
                    province=chunk.get("province", ""),
                    category=chunk.get("category", ""),
                    content=chunk.get("content", ""),
                )
            )
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_corpus
        )

    def search(
        self,
        query,
        top_k=5,
    ):
        tokenized_query = tokenize_for_search(
            query
        )

        if not tokenized_query or self.bm25 is None:
            return []

        scores = self.bm25.get_scores(
            tokenized_query
        )

        ranked = sorted(
            zip(self.chunks, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        return ranked[:top_k]


def main():
    retriever = BM25Retriever()

    print("[LOADING CHUNKS]")

    retriever.load_chunks()

    print(
        f"[TOTAL CHUNKS] {len(retriever.chunks)}"
    )

    print("[BUILDING BM25 INDEX]")

    retriever.build_index()

    while True:
        query = input("\nQuestion: ")

        if query.lower() == "exit":
            break

        results = retriever.search(
            query=query,
            top_k=5,
        )

        print("\nRESULTS:\n")

        for idx, (
            chunk,
            score,
        ) in enumerate(results, start=1):
            print(f"[{idx}]")

            print(
                f"Score: {score:.4f}"
            )

            print(
                f"Title: {chunk['title']}"
            )

            print(
                f"Province: {chunk['province']}"
            )

            print(
                f"Content: "
                f"{chunk['content'][:300]}"
            )

            print("-" * 50)


if __name__ == "__main__":
    main()
