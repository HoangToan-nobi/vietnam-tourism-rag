import sys
import json

from pathlib import Path
from collections import Counter

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from config import (
    PROCESSED_DOCUMENTS_DIR,
    PROCESSED_METADATA_DIR,
)


def load_documents():
    documents = []

    json_files = list(
        PROCESSED_DOCUMENTS_DIR.rglob(
            "*.json"
        )
    )

    for file_path in json_files:
        try:
            with open(
                file_path,
                "r",
                encoding="utf-8",
            ) as f:
                documents.append(
                    json.load(f)
                )

        except Exception as e:
            print(f"[ERROR] {file_path}")
            print(e)

    return documents


def build_metadata(documents):
    province_counter = Counter()

    category_counter = Counter()

    for document in documents:
        province = document.get(
            "province",
            "unknown",
        )

        category = document.get(
            "category",
            "unknown",
        )

        province_counter[province] += 1

        category_counter[category] += 1

    metadata = {
        "total_documents": len(documents),
        "documents_by_province": dict(
            province_counter
        ),
        "documents_by_category": dict(
            category_counter
        ),
    }

    return metadata


def save_metadata(metadata):
    PROCESSED_METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        PROCESSED_METADATA_DIR /
        "metadata.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[UPDATED] {output_path}")


def main():
    documents = load_documents()

    metadata = build_metadata(
        documents
    )

    save_metadata(metadata)

    print(
        f"[TOTAL DOCUMENTS] "
        f"{metadata['total_documents']}"
    )


if __name__ == "__main__":
    main()