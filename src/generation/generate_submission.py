import sys

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from src.generation.generate_answer import (
    AnswerGenerator,
)


QUESTIONS_FILE = (
    "data/test/questions.txt"
)

OUTPUT_FILE = (
    "system_outputs/system_output_1.txt"
)


def load_questions(file_path):
    with open(
        file_path,
        "r",
        encoding="utf-8",
    ) as f:
        questions = [
            line.strip()
            for line in f.readlines()
            if line.strip()
        ]

    return questions


def save_answers(
    answers,
    output_path,
):
    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        for answer in answers:
            f.write(answer + "\n")


def main():
    questions = load_questions(
        QUESTIONS_FILE
    )

    print(
        f"[TOTAL QUESTIONS] "
        f"{len(questions)}"
    )

    qa = AnswerGenerator()

    qa.load()

    answers = []

    for idx, question in enumerate(
        questions,
        start=1,
    ):
        print(
            f"\n[{idx}/{len(questions)}]"
        )

        print(f"Q: {question}")

        result = qa.generate_answer(
            question
        )

        answer = result["answer"]

        print(f"A: {answer}")

        answers.append(answer)

    save_answers(
        answers,
        OUTPUT_FILE,
    )

    print(
        f"\n[SAVED] {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
