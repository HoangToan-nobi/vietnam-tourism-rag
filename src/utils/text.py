import re
import unicodedata


def clean_text(text):
    if not text:
        return ""

    text = str(text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def slugify(text):
    text = str(text)

    text = unicodedata.normalize("NFKD", text)

    text = text.encode("ascii", "ignore").decode("ascii")

    text = text.lower()

    text = re.sub(r"[^a-z0-9]+", "_", text)

    text = re.sub(r"_+", "_", text)

    return text.strip("_")


def split_chunks(text, chunk_size=500, overlap=100):
    text = clean_text(text)

    if not text:
        return []

    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def normalize_answer(text):
    text = text.lower()

    text = unicodedata.normalize("NFKD", text)

    text = text.encode("ascii", "ignore").decode("ascii")

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()