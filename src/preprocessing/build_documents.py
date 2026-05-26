import sys
import json

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from config import (
    RAW_DIR,
    PROCESSED_DOCUMENTS_DIR,
)

from src.utils.text import clean_text, slugify
from src.utils.io import reset_dir


CATEGORY_TO_FOLDER = {
    "province": "provinces",
    "attraction": "attractions",
    "cuisine": "cuisine",
    "historical_site": "historical_sites",
    "culture_festival": "culture_festivals",
    "accommodation": "accommodations",
    "travel_guide": "travel_guides",
}


def load_raw_file(file_path):
    with open(
        file_path,
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def build_document(data):
    province = clean_text(data.get("province", ""))

    title = clean_text(data.get("title", ""))

    category = clean_text(data.get("category", ""))

    url = clean_text(data.get("url", ""))

    content = clean_text(
        data.get("content", ""),
        keep_newlines=True,
    )

    if not url or len(content) < 200:
        return None

    doc_id = slugify(
        f"{province}_{category}_{title}"
    )

    return {
        "doc_id": doc_id,
        "province": province,
        "category": category,
        "title": title,
        "url": url,
        "content": content,
    }


def save_document(document):
    category = document["category"]

    folder_name = CATEGORY_TO_FOLDER.get(
        category,
        "others",
    )

    output_dir = (
        PROCESSED_DOCUMENTS_DIR /
        folder_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir /
        f"{document['doc_id']}.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            document,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[UPDATED] {output_path}")

    return True


def main():
    reset_dir(PROCESSED_DOCUMENTS_DIR)

    raw_files = list(
        RAW_DIR.rglob("*.json")
    )

    created = 0

    skipped = 0

    for file_path in raw_files:
        try:
            raw_data = load_raw_file(file_path)

            document = build_document(raw_data)

            if document is None:
                skipped += 1
                continue

            ok = save_document(document)

            if ok:
                created += 1
            else:
                skipped += 1

        except Exception as e:
            print(f"[ERROR] {file_path}")
            print(e)
            skipped += 1

    print(f"[CREATED DOCUMENTS] {created}")

    print(f"[SKIPPED DOCUMENTS] {skipped}")


if __name__ == "__main__":
    main()
