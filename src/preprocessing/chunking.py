import sys
import json

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from config import (
    PROCESSED_DOCUMENTS_DIR,
    PROCESSED_CHUNKS_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

from src.utils.text import split_chunks
from src.utils.io import reset_dir


CATEGORY_FOLDER_MAP = {
    "province": "provinces",
    "attraction": "attractions",
    "cuisine": "cuisine",
    "historical_site": "historical_sites",
    "culture_festival": "culture_festivals",
    "accommodation": "accommodations",
    "travel_guide": "travel_guides",
}


def load_documents():
    documents = []

    json_files = list(
        PROCESSED_DOCUMENTS_DIR.rglob("*.json")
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


def save_chunk(chunk):
    category = chunk["category"]

    folder_name = CATEGORY_FOLDER_MAP.get(
        category,
        "others",
    )

    output_dir = (
        PROCESSED_CHUNKS_DIR /
        folder_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_path = (
        output_dir /
        f"{chunk['chunk_id']}.json"
    )

    with open(
        file_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            chunk,
            f,
            ensure_ascii=False,
            indent=2,
        )

    return True

def build_chunks(documents):
    total_chunks = 0

    for document in documents:
        doc_id = document["doc_id"]

        province = document["province"]

        category = document["category"]

        title = document["title"]

        url = document["url"]

        content = document["content"]

        chunks = split_chunks(
            content,
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP,
        )

        for idx, chunk_text in enumerate(chunks):
            chunk = {
                "chunk_id": f"{doc_id}_{idx}",
                "doc_id": doc_id,
                "province": province,
                "category": category,
                "title": title,
                "url": url,
                "content": chunk_text,
            }

            created = save_chunk(chunk)

            if created:
                total_chunks += 1

    return total_chunks


def main():
    reset_dir(PROCESSED_CHUNKS_DIR)

    documents = load_documents()

    total_chunks = build_chunks(
        documents
    )

   
    print(
        f"[CREATED CHUNKS] {total_chunks}"
    )

    print(
        f"[SAVED] {PROCESSED_CHUNKS_DIR}"
    )


if __name__ == "__main__":
    main()
