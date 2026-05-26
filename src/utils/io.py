import json
import shutil
from pathlib import Path


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def reset_dir(path):
    path = Path(path)

    if path.exists():
        shutil.rmtree(path)

    path.mkdir(parents=True, exist_ok=True)


def read_jsonl(file_path):
    data = []

    file_path = Path(file_path)

    if not file_path.exists():
        return data

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            data.append(json.loads(line))

    return data


def write_jsonl(data, file_path):
    file_path = Path(file_path)

    ensure_dir(file_path.parent)

    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(
                json.dumps(item, ensure_ascii=False) + "\n"
            )


def append_jsonl(item, file_path):
    file_path = Path(file_path)

    ensure_dir(file_path.parent)

    with open(file_path, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(item, ensure_ascii=False) + "\n"
        )


def read_lines(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        return []

    with open(file_path, "r", encoding="utf-8") as f:
        return [
            line.strip()
            for line in f
            if line.strip()
        ]


def write_lines(lines, file_path):
    file_path = Path(file_path)

    ensure_dir(file_path.parent)

    with open(file_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(str(line) + "\n")
