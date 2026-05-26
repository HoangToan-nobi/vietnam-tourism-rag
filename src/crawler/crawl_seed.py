import argparse
import csv
import sys
import json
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
    RAW_DIR,
    HEADERS,
    TIMEOUT,
    SLEEP_TIME,
)

from src.utils.io import ensure_dir
from src.utils.text import clean_text, slugify


CRAWL_REPORT_PATH = RAW_DIR / "crawl_report.json"
FAILED_URLS_PATH = RAW_DIR / "failed_urls.csv"


def classify_request_error(error):
    error_name = error.__class__.__name__
    error_text = str(error)

    if "NameResolutionError" in repr(error):
        return "dns_error"

    if isinstance(error, requests.HTTPError):
        status_code = None

        if getattr(error, "response", None) is not None:
            status_code = error.response.status_code

        if status_code is not None:
            return f"http_{status_code}"

        return "http_error"

    if isinstance(error, requests.Timeout):
        return "timeout"

    if isinstance(error, requests.ConnectionError):
        return "connection_error"

    if isinstance(error, requests.RequestException):
        return error_name.lower()

    return "unknown_error"


def fetch_html(url):
    try:
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=TIMEOUT,
        )

        response.raise_for_status()

        return response.text, None

    except Exception as e:
        return None, {
            "type": classify_request_error(e),
            "message": str(e),
            "url": url,
        }


def build_seed_summary(seed_file_name, category):
    return {
        "seed_file": seed_file_name,
        "category": category,
        "saved": 0,
        "skipped_exists": 0,
        "skipped_short_content": 0,
        "failed": 0,
        "failures": [],
    }


def load_previous_failures():
    if not CRAWL_REPORT_PATH.exists():
        return {}

    try:
        report_items = json.loads(
            CRAWL_REPORT_PATH.read_text(encoding="utf-8")
        )
    except Exception:
        return {}

    failed_by_seed = {}

    for item in report_items:
        seed_file = item.get("seed_file")
        failures = item.get("failures", [])

        if not seed_file or not failures:
            continue

        failed_by_seed[seed_file] = {
            failure["url"]
            for failure in failures
            if failure.get("url")
        }

    return failed_by_seed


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
            text = content.get_text(
                "\n",
                strip=True,
            )

            if len(text) > 300:
                break

    if not text:
        text = soup.get_text(
            "\n",
            strip=True,
        )

    return clean_text(
        text,
        keep_newlines=True,
    )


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

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[SAVED] {file_path}")


def process_seed_file(
    seed_file_name,
    only_urls=None,
):
    config = SEED_FILE_MAPPING[seed_file_name]

    category = config["category"]

    output_dir = config["output_dir"]

    seed_path = SEED_DIR / seed_file_name

    if not seed_path.exists():
        print(f"[MISSING] {seed_path}")
        return build_seed_summary(seed_file_name, category)

    try:
        df = pd.read_csv(seed_path)

    except Exception:
        print(f"[SKIP EMPTY FILE] {seed_file_name}")
        return build_seed_summary(seed_file_name, category)

    summary = build_seed_summary(seed_file_name, category)

    required_columns = [
        "province",
        "title",
        "url",
    ]

    for col in required_columns:
        if col not in df.columns:
            print(f"[ERROR] Missing column: {col}")
            summary["failed"] += 1
            summary["failures"].append(
                {
                    "title": seed_file_name,
                    "url": str(seed_path),
                    "type": "missing_column",
                    "message": f"Missing column: {col}",
                }
            )
            return summary

    if only_urls is not None:
        df = df[
            df["url"].astype(str).str.strip().isin(only_urls)
        ].copy()

        if df.empty:
            print("[SKIP] No matching failed URLs")
            return summary

    for _, row in df.iterrows():
        province = str(row["province"]).strip()

        title = str(row["title"]).strip()

        url = str(row["url"]).strip()
        output_file = Path(output_dir) / f"{slugify(title)}.json"

        if output_file.exists():
            print(f"[SKIP EXISTS] {title}")
            summary["skipped_exists"] += 1
            continue

        print(f"\n[CRAWLING] {title}")

        html, error = fetch_html(url)

        if not html:
            summary["failed"] += 1
            summary["failures"].append(
                {
                    "title": title,
                    "province": province,
                    "url": url,
                    "type": error["type"],
                    "message": error["message"],
                }
            )
            print(f"[FAILED {error['type']}] {title}")
            continue

        content = extract_main_content(html)

        if len(content) < 200:
            print(f"[SKIP] Content too short")
            summary["skipped_short_content"] += 1
            summary["failures"].append(
                {
                    "title": title,
                    "province": province,
                    "url": url,
                    "type": "short_content",
                    "message": f"Content length: {len(content)}",
                }
            )
            continue

        save_raw_content(
            output_dir=output_dir,
            province=province,
            title=title,
            url=url,
            category=category,
            content=content,
        )
        summary["saved"] += 1

        time.sleep(SLEEP_TIME)

    print(
        "[SUMMARY] "
        f"saved={summary['saved']} "
        f"skipped_exists={summary['skipped_exists']} "
        f"skipped_short_content={summary['skipped_short_content']} "
        f"failed={summary['failed']}"
    )

    return summary


def save_crawl_report(report_items):
    ensure_dir(CRAWL_REPORT_PATH.parent)

    with open(CRAWL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            report_items,
            f,
            ensure_ascii=False,
            indent=2,
        )


def save_failed_urls_csv(report_items):
    ensure_dir(FAILED_URLS_PATH.parent)

    rows = []

    for item in report_items:
        seed_file = item.get("seed_file", "")
        category = item.get("category", "")

        for failure in item.get("failures", []):
            rows.append(
                {
                    "seed_file": seed_file,
                    "category": category,
                    "province": failure.get("province", ""),
                    "title": failure.get("title", ""),
                    "url": failure.get("url", ""),
                    "type": failure.get("type", ""),
                    "message": failure.get("message", ""),
                }
            )

    with open(
        FAILED_URLS_PATH,
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "seed_file",
                "category",
                "province",
                "title",
                "url",
                "type",
                "message",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only-failed",
        action="store_true",
        help="Only recrawl URLs that failed in the previous crawl_report.json",
    )
    parser.add_argument(
        "--seed-file",
        choices=sorted(SEED_FILE_MAPPING.keys()),
        help="Run a single seed file only",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    report_items = []
    previous_failures = {}

    if args.only_failed:
        previous_failures = load_previous_failures()

        if not previous_failures:
            print("[SKIP] No previous failures found in crawl_report.json")
            return

    seed_files = (
        [args.seed_file]
        if args.seed_file
        else list(SEED_FILE_MAPPING.keys())
    )

    for seed_file_name in seed_files:
        print(f"\n==========")
        print(f"PROCESSING: {seed_file_name}")
        print(f"==========")

        report_items.append(
            process_seed_file(
                seed_file_name,
                only_urls=(
                    previous_failures.get(seed_file_name)
                    if args.only_failed
                    else None
                ),
            )
        )

    save_crawl_report(report_items)
    save_failed_urls_csv(report_items)

    total_saved = sum(
        item["saved"] for item in report_items
    )
    total_skipped_exists = sum(
        item["skipped_exists"] for item in report_items
    )
    total_skipped_short = sum(
        item["skipped_short_content"]
        for item in report_items
    )
    total_failed = sum(
        item["failed"] for item in report_items
    )

    print(f"\n==========")
    print("CRAWL COMPLETE")
    print(
        f"saved={total_saved} "
        f"skipped_exists={total_skipped_exists} "
        f"skipped_short_content={total_skipped_short} "
        f"failed={total_failed}"
    )
    print(f"report={CRAWL_REPORT_PATH}")
    print(f"failed_csv={FAILED_URLS_PATH}")
    print("==========")


if __name__ == "__main__":
    main()
