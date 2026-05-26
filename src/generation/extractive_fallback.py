import re

from src.utils.text import (
    clean_text,
    normalize_text,
)


LOCATION_PATTERNS = [
    r"(nằm ở [^.;:]+)",
    r"(thuộc [^.;:]+)",
    r"(tọa lạc tại [^.;:]+)",
    r"(ở [^.;:]+)",
]


def _normalized_question(question):
    return normalize_text(
        question,
        strip_diacritics=True,
    )


def _split_sentences(text):
    text = clean_text(text)

    if not text:
        return []

    return [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[\.\!\?\;\:])\s+",
            text,
        )
        if sentence.strip()
    ]


def _is_location_question(question):
    normalized = _normalized_question(question)

    patterns = (
        "o dau",
        "nam o dau",
        "thuoc tinh nao",
        "thuoc thanh pho nao",
        "dia chi",
    )

    return any(
        pattern in normalized
        for pattern in patterns
    )


def _first_match(patterns, text):
    cleaned = clean_text(text)

    for pattern in patterns:
        match = re.search(
            pattern,
            cleaned,
            flags=re.IGNORECASE,
        )

        if match:
            return clean_text(match.group(1)).strip(" ,.;:")

    return ""


def _direct_answer_from_text(
    question,
    text,
    province,
):
    normalized = _normalized_question(question)

    if "thuoc tinh nao" in normalized and province:
        return province

    if (
        "nam o dau" in normalized
        or normalized.endswith(" o dau")
        or " dia chi" in normalized
    ):
        location = _first_match(
            [
                r"nằm ở ([^.;:]+)",
                r"tọa lạc tại ([^.;:]+)",
                r"địa chỉ[^.;:]* tại ([^.;:]+)",
            ],
            text,
        )
        if location:
            return location

    if "nuoc nao" in normalized:
        if "Việt Nam" in text:
            return "Việt Nam"

        country = _first_match(
            [
                r"Xuất xứ ([^,.;:]+)",
                r"truyền thống của ([^,.;:]+)",
                r"món ăn [^.;:]* của ([^,.;:]+)",
            ],
            text,
        )
        if country:
            return country

    if "con duoc goi la gi" in normalized or "goi la gi" in normalized:
        alias = _first_match(
            [
                r"còn được gọi là ([^,.;:]+)",
                r"còn được viết là ([^,.;:]+)",
            ],
            text,
        )
        if alias:
            if " là " in alias:
                alias = alias.split(" là ", 1)[0]
            return alias

    if "menh danh la gi" in normalized:
        nickname = _first_match(
            [
                r"mệnh danh là [\"“]([^\"”]+)[\"”]",
                r"mệnh danh là ([^,.;:]+)",
            ],
            text,
        )
        if nickname:
            return nickname

    if "cao bao nhieu" in normalized:
        height = _first_match(
            [
                r"cao ([0-9][0-9\.,]*\s*m)",
                r"độ cao[^0-9]*([0-9][0-9\.,]*\s*m)",
            ],
            text,
        )
        if height:
            return height

    if "nam nao" in normalized or "tu nam nao" in normalized:
        year = _first_match(
            [
                r"xây dựng từ năm ([0-9]{3,4})",
                r"được xây dựng từ năm ([0-9]{3,4})",
                r"công nhận[^.;:]* năm ([0-9]{3,4})",
                r"năm ([0-9]{3,4})[^.;:]*công nhận",
            ],
            text,
        )
        if year:
            return year

        years = re.findall(
            r"\b(1[0-9]{3}|20[0-9]{2})\b",
            text,
        )
        if years:
            return years[0]

    if "song nao" in normalized:
        river = _first_match(
            [
                r"nằm trên (sông [^,.;:]+)",
                r"trên (sông [^,.;:]+)",
            ],
            text,
        )
        if river:
            if " tại " in river:
                river = river.split(" tại ", 1)[0]
            return river

    if "duoc coi la gi" in normalized:
        phrase = _first_match(
            [
                r"coi đây là ([^.;:]+)",
                r"là (trường đại học đầu tiên của Việt Nam)",
                r"Quốc tử giám[^.;:]+(trường đại học đầu tiên[^.;:]+)",
            ],
            text,
        )
        if phrase:
            return phrase

    return ""


def _extract_location_phrase(text):
    cleaned = clean_text(text)

    for pattern in LOCATION_PATTERNS:
        match = re.search(
            pattern,
            cleaned,
            flags=re.IGNORECASE,
        )

        if match:
            phrase = clean_text(match.group(1))
            phrase = phrase.rstrip(",")
            return phrase

    return ""


def _sentence_from_snippet(
    snippet,
    title,
    question,
):
    sentences = _split_sentences(snippet)

    if not sentences:
        return ""

    if _is_location_question(question):
        for sentence in sentences:
            location_phrase = _extract_location_phrase(
                sentence
            )

            if location_phrase:
                subject = clean_text(title)

                if subject and subject.lower() not in sentence.lower():
                    return (
                        f"{subject} {location_phrase}."
                    )

                sentence = sentence.rstrip(".")
                return sentence + "."

    first_sentence = sentences[0].rstrip(".")
    return first_sentence + "."


def build_extractive_answer(
    question,
    retrieved_docs,
):
    if not retrieved_docs:
        return "Không tìm thấy thông tin."

    top_item = retrieved_docs[0]
    chunk = top_item["chunk"]
    title = clean_text(chunk.get("title", ""))
    province = clean_text(chunk.get("province", ""))

    snippet = top_item.get(
        "snippet",
        chunk.get("content", ""),
    )

    direct_answer = _direct_answer_from_text(
        question=question,
        text=" ".join(
            [
                snippet,
                chunk.get("content", ""),
            ]
        ),
        province=province,
    )

    if direct_answer:
        return direct_answer

    answer = _sentence_from_snippet(
        snippet=snippet,
        title=title,
        question=question,
    )

    if answer:
        return answer

    if _is_location_question(question) and title and province:
        return f"{title} ở {province}."

    fallback = clean_text(snippet)[:220].strip()

    if not fallback:
        return "Không tìm thấy thông tin."

    fallback = fallback.rstrip(".")

    return fallback + "."
