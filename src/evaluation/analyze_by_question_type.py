import argparse
import json
import sys

from collections import defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from src.evaluation.evaluate import load_lines
from src.evaluation.metrics import (
    exact_match_score,
    f1_score,
    recall_score,
)
from src.utils.text import normalize_text


DEFAULT_QUESTIONS_FILE = "data/test/questions.txt"
DEFAULT_REFERENCES_FILE = "data/test/reference_answers.txt"
DEFAULT_PREDICTIONS_FILE = "system_outputs/system_output_1.txt"
DEFAULT_OUTPUT_FILE = "reports/question_type_analysis.json"


def classify_question(question):
    normalized = normalize_text(
        question,
        strip_diacritics=True,
    )

    if "thuoc tinh nao" in normalized:
        return "province_lookup"

    if "thuoc thanh pho nao" in normalized:
        return "city_lookup"

    if "nam nao" in normalized:
        return "date_lookup"

    if "cao bao nhieu" in normalized:
        return "numeric_lookup"

    if "goi la gi" in normalized or "menh danh la gi" in normalized:
        return "alias_or_nickname"

    if "song nao" in normalized:
        return "river_lookup"

    if any(
        marker in normalized
        for marker in (
            "nguyen lieu",
            "thanh phan",
            "lam tu gi",
            "gom nhung gi",
        )
    ):
        return "ingredient_lookup"

    if any(
        marker in normalized
        for marker in (
            "dac san",
            "mon an",
            "am thuc",
        )
    ):
        return "cuisine_list"

    if any(
        marker in normalized
        for marker in (
            "dia diem du lich",
            "diem du lich",
            "diem tham quan",
            "tham quan",
            "danh thang",
        )
    ):
        return "attraction_list"

    if any(
        marker in normalized
        for marker in (
            "di tich lich su",
            "di tich",
            "di san",
            "den chua",
        )
    ):
        return "historical_site_list"

    if any(
        marker in normalized
        for marker in (
            "le hoi",
            "su kien van hoa",
        )
    ):
        return "festival_list"

    if any(
        marker in normalized
        for marker in (
            "khach san",
            "resort",
            "homestay",
            "luu tru",
            "nghi duong",
        )
    ):
        return "accommodation_list"

    if any(
        marker in normalized
        for marker in (
            "lich trinh",
            "cam nang",
            "goi y",
            "ke hoach",
            "tour",
        )
    ):
        return "travel_guide_list"

    if "o dau" in normalized or "nam o dau" in normalized:
        return "location_lookup"

    return "other"


def score_against_references(
    prediction,
    reference_line,
):
    references = [
        item.strip()
        for item in reference_line.split(";")
        if item.strip()
    ]

    return {
        "exact_match": max(
            exact_match_score(prediction, reference)
            for reference in references
        ),
        "f1": max(
            f1_score(prediction, reference)
            for reference in references
        ),
        "recall": max(
            recall_score(prediction, reference)
            for reference in references
        ),
    }


def analyze(
    questions,
    references,
    predictions,
):
    if not (
        len(questions)
        == len(references)
        == len(predictions)
    ):
        raise ValueError(
            "Question/reference/prediction line count mismatch."
        )

    grouped_scores = defaultdict(list)

    for question, reference, prediction in zip(
        questions,
        references,
        predictions,
    ):
        question_type = classify_question(question)
        grouped_scores[question_type].append(
            score_against_references(
                prediction,
                reference,
            )
        )

    summary = {}

    for question_type, scores in sorted(
        grouped_scores.items()
    ):
        count = len(scores)
        summary[question_type] = {
            "count": count,
            "exact_match": sum(
                item["exact_match"]
                for item in scores
            )
            / count,
            "f1": sum(
                item["f1"]
                for item in scores
            )
            / count,
            "recall": sum(
                item["recall"]
                for item in scores
            )
            / count,
        }

    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze answer quality by question type."
    )
    parser.add_argument(
        "--questions-file",
        default=DEFAULT_QUESTIONS_FILE,
    )
    parser.add_argument(
        "--references-file",
        default=DEFAULT_REFERENCES_FILE,
    )
    parser.add_argument(
        "--predictions-file",
        default=DEFAULT_PREDICTIONS_FILE,
    )
    parser.add_argument(
        "--output-file",
        default=DEFAULT_OUTPUT_FILE,
    )
    return parser.parse_args()


def main():
    args = parse_args()

    questions = load_lines(
        args.questions_file,
        keep_empty=False,
    )
    references = load_lines(
        args.references_file,
    )
    predictions = load_lines(
        args.predictions_file,
    )

    summary = analyze(
        questions,
        references,
        predictions,
    )

    output_path = Path(args.output_file)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    output_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nQUESTION TYPE ANALYSIS\n")

    for question_type, metrics in summary.items():
        print(
            f"{question_type}: "
            f"n={metrics['count']} "
            f"EM={metrics['exact_match']:.4f} "
            f"F1={metrics['f1']:.4f} "
            f"Recall={metrics['recall']:.4f}"
        )

    print(f"\n[SAVED] {output_path}")


if __name__ == "__main__":
    main()
