import subprocess


COMMANDS = [
    "python src/crawler/crawl_seed.py",
    "python src/preprocessing/build_documents.py",
    "python src/preprocessing/chunking.py",
    "python src/preprocessing/build_metadata.py",
    "python src/retrieval/build_faiss.py",
]


def run_command(command):
    print("\n" + "=" * 60)
    print(command)
    print("=" * 60)

    subprocess.run(
        command,
        shell=True,
        check=True,
    )


def main():
    for command in COMMANDS:
        run_command(command)


if __name__ == "__main__":
    main()
