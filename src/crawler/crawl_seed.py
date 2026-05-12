import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))
import time
import pandas as pd
import requests

from bs4 import BeautifulSoup
from pathlib import Path

from config import (
    SEED_DIR,
    SEED_FILE_MAPPING,
    HEADERS,
    TIMEOUT,
    SLEEP_TIME,
)

from src.utils.io import ensure_dir
from src.utils.text import clean_text, slugify


def fetch_html(url):
    try:
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=TIMEOUT,
        )

        response.raise_for_status()

        return response.text

    except Exception as e:
        print(f"[ERROR] {url}")
        print(e)

        return None


def extract_main_content(html):
    soup = BeautifulSoup(html, "lxml")

    for tag in soup([
        "script",
        "style",
        "header",
        "footer",
        "nav",
        "noscript",
    ]):
        tag.decompose()

    selectors = [
        "article",
        "main",
        ".main-content",
        ".post-content",
        ".entry-content",
        ".content",
        "#content",
    ]

    text = ""

    for selector in selectors:
        content = soup.select_one(selector)

        if content:
            text = content.get_text(" ", strip=True)

            if len(text) > 300:
                break

    if not text:
        text = soup.get_text(" ", strip=True)

    return clean_text(text)


def save_raw_content(
    output_dir,
    province,
    title,
    url,
    category,
    content,
):
    ensure_dir(output_dir)

    filename = slugify(title)

    file_path = Path(output_dir) / f"{filename}.json"

    if file_path.exists():
        print(f"[SKIP EXISTS] {file_path}")
        return

    data = {
        "province": province,
        "title": title,
        "url": url,
        "category": category,
        "content": content,
    }

    import json

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[SAVED] {file_path}")


def process_seed_file(seed_file_name):
    config = SEED_FILE_MAPPING[seed_file_name]

    category = config["category"]

    output_dir = config["output_dir"]

    seed_path = SEED_DIR / seed_file_name

    if not seed_path.exists():
        print(f"[MISSING] {seed_path}")
        return

    try:
        df = pd.read_csv(seed_path)

    except Exception:
        print(f"[SKIP EMPTY FILE] {seed_file_name}")
        return

    required_columns = [
        "province",
        "title",
        "url",
    ]

    for col in required_columns:
        if col not in df.columns:
            print(f"[ERROR] Missing column: {col}")
            return

    for _, row in df.iterrows():
        province = str(row["province"]).strip()

        title = str(row["title"]).strip()

        url = str(row["url"]).strip()
        output_file = Path(output_dir) / f"{slugify(title)}.json"

        if output_file.exists():
            print(f"[SKIP EXISTS] {title}")
            continue

        print(f"\n[CRAWLING] {title}")

        html = fetch_html(url)

        if not html:
            continue

        content = extract_main_content(html)

        if len(content) < 200:
            print(f"[SKIP] Content too short")
            continue

        save_raw_content(
            output_dir=output_dir,
            province=province,
            title=title,
            url=url,
            category=category,
            content=content,
        )

        time.sleep(SLEEP_TIME)


def main():
    for seed_file_name in SEED_FILE_MAPPING:
        print(f"\n==========")
        print(f"PROCESSING: {seed_file_name}")
        print(f"==========")

        process_seed_file(seed_file_name)


if __name__ == "__main__":
    main()