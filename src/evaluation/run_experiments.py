import argparse
import json
import sys

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from src.evaluation.evaluate import evaluate, load_lines
from src.generation.generate_answer import AnswerGenerator


class ClosedBookBaseline:
    def __init__(self):
        self.searcher = type(
            "SearchMetadata",
            (),
            {
                "retrieval_mode": "closed_book",
            },
        )()
        self.generation_mode = "no_retrieval"

    def generate_answer(self, question):
        return {
            "question": question,
            "answer": "Không tìm thấy thông tin.",
            "retrieved_docs": [],
            "retrieval_mode": self.searcher.retrieval_mode,
            "generation_mode": self.generation_mode,
        }


DEFAULT_QUESTIONS_FILE = "data/test/questions.txt"
DEFAULT_REFERENCES_FILE = "data/test/reference_answers.txt"
DEFAULT_OUTPUT_DIR = "system_outputs"
DEFAULT_RESULTS_FILE = "reports/experiment_results.json"


def read_questions(file_path):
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


def write_lines(lines, file_path):
    file_path = Path(file_path)
    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        file_path,
        "w",
        encoding="utf-8",
    ) as f:
        for line in lines:
            f.write(line + "\n")


def build_bm25_extractive_system():
    qa = AnswerGenerator(enable_llm=False)
    qa.searcher.load_bm25()
    qa.generation_mode = "extractive_only"
    return qa


def build_hybrid_extractive_system():
    qa = AnswerGenerator(enable_llm=False)
    qa.load()
    return qa


def build_closed_book_baseline():
    return ClosedBookBaseline()


def generate_predictions(
    qa,
    questions,
):
    predictions = []

    for index, question in enumerate(
        questions,
        start=1,
    ):
        print(
            f"[{index}/{len(questions)}] {question}",
            flush=True,
        )
        result = qa.generate_answer(question)
        answer = result["answer"]
        print(f"A: {answer}", flush=True)
        predictions.append(answer)

    return predictions


def run_variant(
    name,
    builder,
    questions,
    references,
    output_path,
):
    print("\n" + "=" * 60)
    print(f"[VARIANT] {name}")
    print("=" * 60)

    qa = builder()
    predictions = generate_predictions(
        qa,
        questions,
    )
    write_lines(
        predictions,
        output_path,
    )

    metrics = evaluate(
        predictions,
        references,
    )

    result = {
        "variant": name,
        "output_path": str(output_path),
        "retrieval_mode": qa.searcher.retrieval_mode,
        "generation_mode": qa.generation_mode,
        **metrics,
    }

    print(
        "[METRICS] "
        f"EM={metrics['exact_match']:.4f} "
        f"F1={metrics['f1']:.4f} "
        f"Recall={metrics['recall']:.4f}"
    )

    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run local RAG experiment variants."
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
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--results-file",
        default=DEFAULT_RESULTS_FILE,
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=[
            "bm25_extractive",
            "hybrid_extractive",
            "closed_book_no_retrieval",
        ],
        default=[
            "bm25_extractive",
            "hybrid_extractive",
            "closed_book_no_retrieval",
        ],
        help=(
            "Experiment variants to run. Use bm25_extractive only "
            "for the fastest final output regeneration."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    questions = read_questions(
        args.questions_file
    )
    references = load_lines(
        args.references_file
    )

    output_dir = Path(args.output_dir)

    all_variants = {
        "bm25_extractive": (
            "bm25_extractive",
            build_bm25_extractive_system,
            output_dir / "system_output_1.txt",
        ),
        "hybrid_extractive": (
            "hybrid_extractive",
            build_hybrid_extractive_system,
            output_dir / "system_output_2.txt",
        ),
        "closed_book_no_retrieval": (
            "closed_book_no_retrieval",
            build_closed_book_baseline,
            output_dir / "system_output_3.txt",
        ),
    }

    variants = [
        all_variants[name]
        for name in args.variants
    ]

    results = [
        run_variant(
            name=name,
            builder=builder,
            questions=questions,
            references=references,
            output_path=output_path,
        )
        for name, builder, output_path in variants
    ]

    results_path = Path(args.results_file)
    results_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    results_path.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n[SAVED] {results_path}")


if __name__ == "__main__":
    main()
