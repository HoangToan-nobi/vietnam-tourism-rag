import sys
import pickle
import faiss
import argparse
import time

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
    EMBEDDING_LOCAL_FILES_ONLY,
    RETRIEVAL_EMBEDDING_DEVICE,
    TOP_K,
    SEARCH_CANDIDATES,
    RRF_K,
    RETRIEVAL_SNIPPET_MAX_CHARS,
)

from src.retrieval.bm25_retriever import (
    BM25Retriever,
)
from src.utils.text import (
    build_search_text,
    compute_query_match_score,
    extract_relevant_snippet,
)


class HybridSearcher:
    def __init__(self):
        self.embedding_model = None

        self.faiss_index = None

        self.chunks = []

        self.bm25 = None

        self.retrieval_mode = "bm25_only"

    def load_embedding_model(
        self,
        device=None,
        local_files_only=EMBEDDING_LOCAL_FILES_ONLY,
    ):
        try:
            kwargs = {}
            if device:
                kwargs["device"] = device

            self.embedding_model = SentenceTransformer(
                EMBEDDING_MODEL_NAME,
                local_files_only=local_files_only,
                **kwargs,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load the embedding model. "
                "Download/cache the model first or restore network access."
            ) from exc

    def load_faiss(self):
        if not FAISS_INDEX_PATH.exists():
            raise FileNotFoundError(
                f"Missing FAISS index at {FAISS_INDEX_PATH}. "
                "Run `python run_pipeline.py` first."
            )

        if not CHUNKS_PKL_PATH.exists():
            raise FileNotFoundError(
                f"Missing chunk store at {CHUNKS_PKL_PATH}. "
                "Run `python run_pipeline.py` first."
            )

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

        if self.embedding_model is not None:
            self.retrieval_mode = "hybrid"

    def load_bm25(self):
        self.bm25 = BM25Retriever()

        self.bm25.load_chunks()

        self.bm25.build_index()

        if not self.chunks:
            self.chunks = self.bm25.chunks

    def semantic_search(
        self,
        query,
        top_k=5,
    ):
        if (
            self.embedding_model is None
            or self.faiss_index is None
        ):
            return []

        query_text = build_search_text(
            title=query,
            content=query,
        )

        query_embedding = (
            self.embedding_model.encode(
                [query_text],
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
        candidate_k = max(
            top_k,
            SEARCH_CANDIDATES,
        )

        semantic_results = (
            self.semantic_search(
                query=query,
                top_k=candidate_k,
            )
        )

        keyword_results = (
            self.keyword_search(
                query=query,
                top_k=candidate_k,
            )
        )

        combined = {}

        for results in (
            semantic_results,
            keyword_results,
        ):
            for rank, item in enumerate(
                results,
                start=1,
            ):
                chunk_id = (
                    item["chunk"]["chunk_id"]
                )

                if chunk_id not in combined:
                    combined[chunk_id] = {
                        "chunk": item["chunk"],
                        "score": 0.0,
                        "sources": set(),
                    }

                combined[chunk_id][
                    "score"
                ] += 1.0 / (
                    RRF_K + rank
                )

                combined[chunk_id][
                    "sources"
                ].add(item["source"])

        final_results = sorted(
            combined.values(),
            key=lambda x: x["score"],
            reverse=True,
        )

        if not final_results:
            return []

        best_rrf_score = final_results[0]["score"]

        for item in final_results:
            chunk = item["chunk"]
            match_score = compute_query_match_score(
                query=query,
                title=chunk.get("title", ""),
                province=chunk.get("province", ""),
                category=chunk.get("category", ""),
                content=chunk.get("content", ""),
            )

            normalized_rrf = (
                item["score"] / best_rrf_score
                if best_rrf_score > 0
                else 0.0
            )

            item["match_score"] = match_score
            item["rerank_score"] = (
                normalized_rrf * 0.55
            ) + (
                min(match_score, 1.2) / 1.2 * 0.45
            )
            item["snippet"] = (
                extract_relevant_snippet(
                    content=chunk.get(
                        "content",
                        "",
                    ),
                    query=query,
                    max_chars=RETRIEVAL_SNIPPET_MAX_CHARS,
                )
            )

        final_results.sort(
            key=lambda x: (
                x["rerank_score"],
                x["match_score"],
                x["score"],
            ),
            reverse=True,
        )

        selected = []
        selected_chunk_ids = set()
        seen_doc_ids = set()

        for item in final_results:
            chunk = item["chunk"]
            doc_id = chunk.get("doc_id")

            if doc_id in seen_doc_ids:
                continue

            selected.append(
                {
                    "chunk": chunk,
                    "score": item["score"],
                    "match_score": item[
                        "match_score"
                    ],
                    "rerank_score": item[
                        "rerank_score"
                    ],
                    "sources": sorted(
                        item["sources"]
                    ),
                    "snippet": item["snippet"],
                }
            )
            selected_chunk_ids.add(
                chunk["chunk_id"]
            )
            seen_doc_ids.add(doc_id)

            if len(selected) == top_k:
                return selected

        for item in final_results:
            chunk = item["chunk"]
            doc_id = chunk.get("doc_id")

            if (
                chunk["chunk_id"]
                in selected_chunk_ids
            ):
                continue

            if doc_id in seen_doc_ids:
                continue

            selected.append(
                {
                    "chunk": chunk,
                    "score": item["score"],
                    "match_score": item[
                        "match_score"
                    ],
                    "rerank_score": item[
                        "rerank_score"
                    ],
                    "sources": sorted(
                        item["sources"]
                    ),
                    "snippet": item["snippet"],
                }
            )
            seen_doc_ids.add(doc_id)

            if len(selected) == top_k:
                break

        return selected


def main():
    parser = argparse.ArgumentParser(
        description="Interactive retrieval tester."
    )
    parser.add_argument(
        "--mode",
        choices=["bm25", "hybrid"],
        default="bm25",
        help=(
            "bm25 starts instantly and avoids loading the embedding model; "
            "hybrid loads SentenceTransformer and FAISS."
        ),
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=RETRIEVAL_EMBEDDING_DEVICE,
        help=(
            "Device for SentenceTransformer in hybrid mode. "
            "Default is CPU because query-time encoding is small "
            "and CUDA init can hang on some local driver setups."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow HuggingFace network calls when the embedding model is not fully cached.",
    )
    args = parser.parse_args()

    searcher = HybridSearcher()

    start_time = time.perf_counter()
    print("[LOADING BM25]", flush=True)

    searcher.load_bm25()
    print(
        f"[BM25 READY] chunks={len(searcher.chunks)} "
        f"time={time.perf_counter() - start_time:.2f}s",
        flush=True,
    )

    if args.mode == "hybrid":
        try:
            model_start = time.perf_counter()
            print(
                f"[LOADING MODEL] model={EMBEDDING_MODEL_NAME} "
                f"device={args.device}",
                flush=True,
            )
            searcher.load_embedding_model(
                device=args.device,
                local_files_only=not args.allow_download,
            )
            print(
                f"[MODEL READY] "
                f"time={time.perf_counter() - model_start:.2f}s",
                flush=True,
            )

            faiss_start = time.perf_counter()
            print("[LOADING FAISS]", flush=True)
            searcher.load_faiss()
            print(
                f"[FAISS READY] vectors={searcher.faiss_index.ntotal} "
                f"time={time.perf_counter() - faiss_start:.2f}s",
                flush=True,
            )
        except Exception as exc:
            print(
                f"[WARN] Falling back to BM25-only mode: {exc}",
                flush=True,
            )

    print(
        f"[RETRIEVAL MODE] {searcher.retrieval_mode}",
        flush=True,
    )

    while True:
        query = input("\nQuestion: ")

        if query.lower() == "exit":
            break

        results = (
            searcher.hybrid_search(
                query=query,
                top_k=args.top_k,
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
                f"Rerank: "
                f"{result.get('rerank_score', 0):.4f}"
            )

            print(
                f"Match: "
                f"{result.get('match_score', 0):.4f}"
            )

            print(
                f"Sources: "
                f"{', '.join(result.get('sources', []))}"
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
                f"Doc ID: "
                f"{chunk.get('doc_id', '')}"
            )

            print(
                f"Snippet: "
                f"{result.get('snippet') or chunk['content'][:300]}"
            )

            print("-" * 50)


if __name__ == "__main__":
    main()
