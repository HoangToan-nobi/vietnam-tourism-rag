import sys

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from config import (
    RETRIEVAL_EMBEDDING_DEVICE,
    TOP_K,
)
from src.retrieval.hybrid_search import HybridSearcher
from src.utils.text import normalize_answer


def load_lines(file_path):
    with open(
        file_path,
        "r",
        encoding="utf-8",
    ) as f:
        return [
            line.strip()
            for line in f.readlines()
            if line.strip()
        ]


def build_searcher():
    searcher = HybridSearcher()
    searcher.load_bm25()

    try:
        searcher.load_embedding_model(
            device=RETRIEVAL_EMBEDDING_DEVICE
        )
        searcher.load_faiss()
    except Exception as exc:
        print(
            "[WARN] Retrieval evaluation is running in "
            f"{searcher.retrieval_mode} mode: {exc}"
        )

    return searcher


def validate_parallel_lines(
    questions,
    references,
):
    if len(questions) != len(references):
        raise ValueError(
            "Question/reference line count mismatch: "
            f"{len(questions)} questions vs "
            f"{len(references)} references."
        )

    if not questions:
        raise ValueError(
            "No questions found. Add data/test/questions.txt first."
        )


def _reference_matches_text(
    reference,
    text,
):
    normalized_ref = normalize_answer(
        reference
    )
    normalized_text = normalize_answer(text)

    if not normalized_ref or not normalized_text:
        return False

    if normalized_ref in normalized_text:
        return True

    ref_tokens = set(normalized_ref.split())
    text_tokens = set(normalized_text.split())

    return bool(ref_tokens) and ref_tokens.issubset(
        text_tokens
    )


def expand_reference_options(reference_line):
    options = []

    for reference in reference_line.split(";"):
        reference = reference.strip()

        if not reference:
            continue

        options.append(reference)

        if "," not in reference:
            continue

        for item in reference.split(","):
            item = item.strip()

            if len(item.split()) >= 2:
                options.append(item)

    return options


def find_first_support_rank(
    retrieved_docs,
    references,
):
    for rank, item in enumerate(
        retrieved_docs,
        start=1,
    ):
        chunk = item["chunk"]
        evidence_text = " ".join(
            [
                chunk.get("title", ""),
                chunk.get("province", ""),
                chunk.get("category", ""),
                item.get("snippet", ""),
                chunk.get("content", ""),
            ]
        )

        for reference in references:
            if _reference_matches_text(
                reference,
                evidence_text,
            ):
                return rank

    return None


def evaluate_retrieval(
    questions,
    references,
    top_k=TOP_K,
):
    validate_parallel_lines(
        questions,
        references,
    )

    searcher = build_searcher()

    hits = 0
    reciprocal_ranks = []

    for question, reference_line in zip(
        questions,
        references,
    ):
        retrieved_docs = searcher.hybrid_search(
            question,
            top_k=top_k,
        )
        reference_options = expand_reference_options(
            reference_line
        )

        support_rank = find_first_support_rank(
            retrieved_docs,
            reference_options,
        )

        if support_rank is not None:
            hits += 1
            reciprocal_ranks.append(
                1.0 / support_rank
            )
        else:
            reciprocal_ranks.append(0.0)

    total = len(questions) if questions else 1

    return {
        "questions": len(questions),
        "retrieval_mode": searcher.retrieval_mode,
        f"hit@{top_k}": hits / total,
        f"mrr@{top_k}": (
            sum(reciprocal_ranks) / total
        ),
    }


def main():
    questions = load_lines(
        "data/test/questions.txt"
    )
    references = load_lines(
        "data/test/reference_answers.txt"
    )

    metrics = evaluate_retrieval(
        questions=questions,
        references=references,
    )

    print("\nRETRIEVAL RESULTS\n")
    print(
        f"Questions: {metrics['questions']}"
    )
    print(
        f"Retrieval mode: {metrics['retrieval_mode']}"
    )
    print(
        f"Hit@{TOP_K}: {metrics[f'hit@{TOP_K}']:.4f}"
    )
    print(
        f"MRR@{TOP_K}: {metrics[f'mrr@{TOP_K}']:.4f}"
    )


if __name__ == "__main__":
    main()
