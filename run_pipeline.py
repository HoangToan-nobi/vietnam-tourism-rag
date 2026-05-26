import argparse
import subprocess
import sys


PREPROCESS_COMMANDS = [
    [
        sys.executable,
        "src/crawler/crawl_seed.py",
    ],
    [
        sys.executable,
        "src/preprocessing/build_documents.py",
    ],
    [
        sys.executable,
        "src/preprocessing/chunking.py",
    ],
    [
        sys.executable,
        "src/preprocessing/build_metadata.py",
    ],
]

FAISS_COMMAND = [
    [
        sys.executable,
        "src/retrieval/build_faiss.py",
    ],
][0]


def run_command(command):
    print("\n" + "=" * 60)
    print(" ".join(command))
    print("=" * 60)

    subprocess.run(
        command,
        check=True,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the data pipeline."
    )
    parser.add_argument(
        "--skip-faiss",
        action="store_true",
        help="Skip FAISS embedding/index build and use BM25-only retrieval.",
    )
    parser.add_argument(
        "--faiss-device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device passed to build_faiss.py when FAISS is enabled.",
    )
    parser.add_argument(
        "--faiss-batch-size",
        type=int,
        default=64,
        help="Embedding batch size passed to build_faiss.py.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    commands = list(PREPROCESS_COMMANDS)

    if args.skip_faiss:
        print(
            "[SKIP FAISS] Retrieval will run in BM25-only mode "
            "unless an existing FAISS index is available."
        )
    else:
        commands.append(
            FAISS_COMMAND
            + [
                "--device",
                args.faiss_device,
                "--batch-size",
                str(args.faiss_batch_size),
            ]
        )

    for command in commands:
        run_command(command)


if __name__ == "__main__":
    main()
