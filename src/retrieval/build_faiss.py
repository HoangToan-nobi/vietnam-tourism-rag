import argparse
import sys
import json
import pickle
import time
import faiss
import numpy as np

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from config import (
    PROCESSED_CHUNKS_DIR,
    VECTOR_STORE_DIR,
    FAISS_INDEX_PATH,
    CHUNKS_PKL_PATH,
    EMBEDDING_MODEL_NAME,
)
from src.utils.text import build_search_text


EMBED_BATCH_SIZE = 64


def log(message):
    print(message, flush=True)


def import_torch():
    log("[IMPORTING TORCH]")
    import torch

    log(f"[TORCH VERSION] {torch.__version__}")
    log(f"[TORCH CUDA VERSION] {torch.version.cuda}")
    return torch


def import_sentence_transformer():
    log("[IMPORTING SENTENCE_TRANSFORMERS]")
    from sentence_transformers import SentenceTransformer

    log("[SENTENCE_TRANSFORMERS IMPORTED]")
    return SentenceTransformer


def select_device(torch, requested_device):
    if requested_device in {"cpu", "cuda"}:
        log(f"[REQUESTED DEVICE] {requested_device}")

        if requested_device == "cuda":
            log("[CUDA STATUS] trusting requested cuda device")
            return "cuda"

        return "cpu"

    log("[AUTO DEVICE] using cpu to avoid CUDA init hangs")
    return "cpu"


def load_chunks():
    chunks = []

    json_files = list(
        PROCESSED_CHUNKS_DIR.rglob("*.json")
    )

    log(
        f"[FOUND CHUNK FILES] {len(json_files)}"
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
            log(f"[ERROR] {file_path}")
            log(str(e))

    return chunks


def limit_chunks(
    chunks,
    limit,
):
    if limit is None:
        return chunks

    if limit <= 0:
        raise ValueError(
            "--limit must be a positive integer."
        )

    return chunks[:limit]


def format_seconds(seconds):
    return f"{seconds:.2f}s"


def detect_model_device(model):
    if hasattr(model, "device"):
        return str(model.device)

    if hasattr(model, "_target_device"):
        return str(model._target_device)

    return "unknown"


def build_embeddings(model, chunks):
    texts = [
        build_search_text(
            title=chunk.get("title", ""),
            province=chunk.get("province", ""),
            category=chunk.get("category", ""),
            content=chunk.get("content", ""),
        )
        for chunk in chunks
    ]

    total_texts = len(texts)
    total_batches = (
        total_texts + EMBED_BATCH_SIZE - 1
    ) // EMBED_BATCH_SIZE

    log(
        f"[EMBED CONFIG] batch_size={EMBED_BATCH_SIZE} total_batches={total_batches}"
    )

    embeddings_batches = []
    encode_start = time.perf_counter()

    for batch_index in range(total_batches):
        start = batch_index * EMBED_BATCH_SIZE
        end = min(
            start + EMBED_BATCH_SIZE,
            total_texts,
        )
        batch_texts = texts[start:end]
        batch_start = time.perf_counter()

        log(
            f"[EMBED START {batch_index + 1}/{total_batches}] "
            f"chunks={start + 1}-{end}"
        )

        batch_embeddings = model.encode(
            batch_texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embeddings_batches.append(
            batch_embeddings
        )

        batch_elapsed = (
            time.perf_counter() - batch_start
        )
        total_elapsed = (
            time.perf_counter() - encode_start
        )

        log(
            f"[EMBED {batch_index + 1}/{total_batches}] "
            f"chunks={start + 1}-{end} "
            f"batch_time={format_seconds(batch_elapsed)} "
            f"elapsed={format_seconds(total_elapsed)}"
        )

    return np.vstack(embeddings_batches)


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

    log(
        f"[SAVED] {FAISS_INDEX_PATH}"
    )

    log(
        f"[SAVED] {CHUNKS_PKL_PATH}"
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device for embedding model. Use cuda to fail fast if GPU is unavailable.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=EMBED_BATCH_SIZE,
        help="Embedding batch size.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only embed the first N chunks. Useful for smoke tests.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    total_start = time.perf_counter()

    log("[BUILD FAISS START]")
    log("[LOADING CHUNKS]")
    chunk_start = time.perf_counter()

    chunks = load_chunks()
    chunks = limit_chunks(
        chunks,
        args.limit,
    )

    if not chunks:
        raise ValueError(
            "No chunks found. Run preprocessing first."
        )

    log(
        f"[TOTAL CHUNKS] {len(chunks)}"
    )
    log(
        f"[CHUNK LOAD TIME] {format_seconds(time.perf_counter() - chunk_start)}"
    )

    log("[LOADING MODEL]")
    model_start = time.perf_counter()
    torch = import_torch()
    device = select_device(
        torch,
        args.device,
    )

    log(
        f"[SELECTED DEVICE] {device}"
    )
    log(
        f"[EMBED MODEL] {EMBEDDING_MODEL_NAME}"
    )
    SentenceTransformer = import_sentence_transformer()
    log("[ABOUT TO LOAD SENTENCETRANSFORMER]")

    try:
        model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=device,
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to load the embedding model. "
            "Ensure internet access is available on the first run "
            "or cache the model locally before rebuilding FAISS."
        ) from exc

    log("[SENTENCETRANSFORMER LOADED]")
    if device == "cuda":
        try:
            log(
                f"[GPU NAME] {torch.cuda.get_device_name(0)}"
            )
        except Exception as exc:
            log(
                f"[GPU NAME UNAVAILABLE] {exc}"
            )
    log(
        f"[MODEL DEVICE] {detect_model_device(model)}"
    )
    log(
        f"[MODEL LOAD TIME] {format_seconds(time.perf_counter() - model_start)}"
    )

    log("[BUILDING EMBEDDINGS]")
    embedding_start = time.perf_counter()

    global EMBED_BATCH_SIZE
    EMBED_BATCH_SIZE = args.batch_size

    embeddings = build_embeddings(
        model,
        chunks,
    )

    log(
        f"[EMBED SHAPE] {embeddings.shape}"
    )
    log(
        f"[EMBED TIME] {format_seconds(time.perf_counter() - embedding_start)}"
    )

    log("[BUILDING FAISS INDEX]")
    index_start = time.perf_counter()

    index = build_faiss_index(
        embeddings
    )

    log(
        f"[FAISS BUILD TIME] {format_seconds(time.perf_counter() - index_start)}"
    )

    save_index(index, chunks)

    log(
        f"[TOTAL TIME] {format_seconds(time.perf_counter() - total_start)}"
    )


if __name__ == "__main__":
    main()
