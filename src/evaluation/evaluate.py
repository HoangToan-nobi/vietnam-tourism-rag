import sys

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from src.evaluation.metrics import (
    exact_match_score,
    f1_score,
    recall_score,
)


def load_lines(file_path, keep_empty=True):
    with open(
        file_path,
        "r",
        encoding="utf-8",
    ) as f:
        if keep_empty:
            lines = [
                line.rstrip("\n")
                for line in f.readlines()
            ]
        else:
            lines = [
                line.strip()
                for line in f.readlines()
                if line.strip()
            ]

    return lines


def validate_parallel_lines(
    predictions,
    references,
):
    if len(predictions) != len(references):
        raise ValueError(
            "Prediction/reference line count mismatch: "
            f"{len(predictions)} predictions vs "
            f"{len(references)} references."
        )

    if not predictions:
        raise ValueError(
            "No predictions found. Generate system output first."
        )


def evaluate(
    predictions,
    references,
):
    validate_parallel_lines(
        predictions,
        references,
    )

    total = len(predictions)

    em_scores = []

    f1_scores = []

    recall_scores = []

    for pred, ref in zip(
        predictions,
        references,
    ):
        references_list = [
            r.strip()
            for r in ref.split(";")
            if r.strip()
        ]

        if not references_list:
            raise ValueError(
                "Empty reference answer encountered."
            )

        em = max(
            exact_match_score(pred, r)
            for r in references_list
        )

        f1 = max(
            f1_score(pred, r)
            for r in references_list
        )

        recall = max(
            recall_score(pred, r)
            for r in references_list
        )

        em_scores.append(em)

        f1_scores.append(f1)

        recall_scores.append(recall)

    avg_em = (
        sum(em_scores) / total
    )

    avg_f1 = (
        sum(f1_scores) / total
    )

    avg_recall = (
        sum(recall_scores) / total
    )

    return {
        "exact_match": avg_em,
        "f1": avg_f1,
        "recall": avg_recall,
    }


def main():
    predictions = load_lines(
        "system_outputs/system_output_1.txt"
    )

    references = load_lines(
        "data/test/reference_answers.txt"
    )

    metrics = evaluate(
        predictions,
        references,
    )

    print("\nRESULTS\n")

    print(
        f"Exact Match: "
        f"{metrics['exact_match']:.4f}"
    )

    print(
        f"F1 Score: "
        f"{metrics['f1']:.4f}"
    )

    print(
        f"Recall: "
        f"{metrics['recall']:.4f}"
    )


if __name__ == "__main__":
    main()
