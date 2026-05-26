import argparse
import sys

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from src.evaluation.metrics import exact_match_score, f1_score


def load_lines(file_path):
    with open(
        file_path,
        "r",
        encoding="utf-8",
    ) as f:
        return [
            line.strip()
            for line in f.readlines()
        ]


def validate_lines(
    annotator_a,
    annotator_b,
):
    if len(annotator_a) != len(annotator_b):
        raise ValueError(
            "Annotation line count mismatch: "
            f"{len(annotator_a)} vs {len(annotator_b)}."
        )

    if not annotator_a:
        raise ValueError(
            "No annotation lines found."
        )


def score_pair(
    answer_a,
    answer_b,
):
    refs_a = [
        item.strip()
        for item in answer_a.split(";")
        if item.strip()
    ]
    refs_b = [
        item.strip()
        for item in answer_b.split(";")
        if item.strip()
    ]

    if not refs_a or not refs_b:
        return {
            "exact_match": 0,
            "f1": 0.0,
        }

    return {
        "exact_match": max(
            exact_match_score(a, b)
            for a in refs_a
            for b in refs_b
        ),
        "f1": max(
            f1_score(a, b)
            for a in refs_a
            for b in refs_b
        ),
    }


def compute_agreement(
    annotator_a,
    annotator_b,
):
    validate_lines(
        annotator_a,
        annotator_b,
    )

    pair_scores = [
        score_pair(a, b)
        for a, b in zip(
            annotator_a,
            annotator_b,
        )
    ]

    total = len(pair_scores)

    return {
        "items": total,
        "exact_match_agreement": sum(
            item["exact_match"]
            for item in pair_scores
        )
        / total,
        "average_f1_agreement": sum(
            item["f1"]
            for item in pair_scores
        )
        / total,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute agreement between two annotation files."
    )
    parser.add_argument(
        "annotator_a_file",
    )
    parser.add_argument(
        "annotator_b_file",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    annotator_a = load_lines(
        args.annotator_a_file
    )
    annotator_b = load_lines(
        args.annotator_b_file
    )

    metrics = compute_agreement(
        annotator_a,
        annotator_b,
    )

    print("\nANNOTATION AGREEMENT\n")
    print(f"Items: {metrics['items']}")
    print(
        "Exact-match agreement: "
        f"{metrics['exact_match_agreement']:.4f}"
    )
    print(
        "Average F1 agreement: "
        f"{metrics['average_f1_agreement']:.4f}"
    )


if __name__ == "__main__":
    main()
