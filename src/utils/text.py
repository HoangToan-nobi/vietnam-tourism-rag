import re
import unicodedata


def clean_text(text, keep_newlines=False):
    if not text:
        return ""

    text = str(text)

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    if keep_newlines:
        lines = [
            re.sub(r"[^\S\n]+", " ", line).strip()
            for line in text.split("\n")
        ]

        lines = [line for line in lines if line]

        return "\n".join(lines)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def slugify(text):
    text = str(text)

    text = text.replace("đ", "d").replace("Đ", "D")

    text = unicodedata.normalize("NFKD", text)

    text = text.encode("ascii", "ignore").decode("ascii")

    text = text.lower()

    text = re.sub(r"[^a-z0-9]+", "_", text)

    text = re.sub(r"_+", "_", text)

    return text.strip("_")


def strip_accents(text):
    text = str(text)

    text = text.replace("đ", "d").replace("Đ", "D")

    text = unicodedata.normalize("NFKD", text)

    return text.encode("ascii", "ignore").decode("ascii")


def normalize_text(
    text,
    lowercase=True,
    strip_diacritics=False,
    keep_newlines=False,
):
    text = clean_text(
        text,
        keep_newlines=keep_newlines,
    )

    if lowercase:
        text = text.lower()

    if strip_diacritics:
        text = strip_accents(text)

    if keep_newlines:
        text = re.sub(r"[^\w\s\n]", " ", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{2,}", "\n", text)
        return text.strip()

    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize_for_search(text):
    normalized = normalize_text(
        text,
        strip_diacritics=True,
    )

    return [
        token
        for token in normalized.split()
        if token
    ]


def token_overlap_ratio(query_text, candidate_text):
    query_tokens = set(
        tokenize_for_search(query_text)
    )
    candidate_tokens = set(
        tokenize_for_search(candidate_text)
    )

    if not query_tokens or not candidate_tokens:
        return 0.0

    overlap = query_tokens & candidate_tokens

    return len(overlap) / len(query_tokens)


def _get_query_hint_terms(query):
    normalized_query = normalize_text(
        query,
        strip_diacritics=True,
    )

    if any(
        pattern in normalized_query
        for pattern in (
            "o dau",
            "nam o dau",
            "thuoc tinh nao",
            "thuoc thanh pho nao",
            "dia chi",
        )
    ):
        return [
            "nam o",
            "thuoc",
            "tinh",
            "thanh pho",
            "phuong",
            "quan",
            "huyen",
            "xa",
        ]

    if any(
        pattern in normalized_query
        for pattern in (
            "con duoc goi la gi",
            "con goi la gi",
            "goi la gi",
        )
    ):
        return [
            "con duoc goi la",
            "con goi la",
            "ten goi",
        ]

    if any(
        pattern in normalized_query
        for pattern in (
            "nam nao",
            "tu nam nao",
            "nam bao nhieu",
        )
    ):
        return [
            "nam",
            "duoc cong nhan",
            "xay dung",
            "xay dung tu",
        ]

    if "cao bao nhieu" in normalized_query:
        return [
            "do cao",
            "chieu cao",
            "cao",
            "m",
        ]

    if "menh danh la gi" in normalized_query:
        return [
            "menh danh la",
            "duoc menh danh",
        ]

    if "duoc coi la gi" in normalized_query:
        return [
            "duoc coi la",
            "truong dai hoc dau tien",
            "dau tien cua viet nam",
        ]

    if "song nao" in normalized_query:
        return [
            "song",
            "nam tren song",
            "tren dong chay",
        ]

    return []


def build_search_text(
    title="",
    province="",
    category="",
    content="",
):
    parts = [
        clean_text(title),
        clean_text(province),
        clean_text(category),
        clean_text(content, keep_newlines=True),
    ]

    return "\n".join(
        part for part in parts if part
    )


def _split_sentences(text):
    text = clean_text(text)

    if not text:
        return []

    sentences = re.split(
        r"(?<=[\.\!\?\;\:])\s+",
        text,
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def compute_query_match_score(
    query,
    title="",
    province="",
    category="",
    content="",
):
    normalized_query = normalize_text(
        query,
        strip_diacritics=True,
    )

    if not normalized_query:
        return 0.0

    title_score = token_overlap_ratio(
        normalized_query,
        title,
    )
    province_score = token_overlap_ratio(
        normalized_query,
        province,
    )
    category_score = token_overlap_ratio(
        normalized_query,
        category,
    )
    content_score = token_overlap_ratio(
        normalized_query,
        content,
    )

    query_compact = normalized_query.replace(
        " ",
        "",
    )
    title_compact = normalize_text(
        title,
        strip_diacritics=True,
    ).replace(" ", "")
    content_normalized = normalize_text(
        content,
        strip_diacritics=True,
    )
    hint_terms = _get_query_hint_terms(query)

    phrase_bonus = 0.0
    intent_bonus = 0.0

    if query_compact and query_compact in title_compact:
        phrase_bonus += 0.1

    if (
        normalized_query
        and normalized_query in content_normalized
    ):
        phrase_bonus += 0.15

    title_tokens = set(
        tokenize_for_search(title)
    )
    query_tokens = set(
        tokenize_for_search(query)
    )

    if title_tokens and query_tokens:
        title_overlap = (
            len(title_tokens & query_tokens)
            / len(title_tokens)
        )

        if title_overlap >= 0.5:
            phrase_bonus += 0.25

    if hint_terms:
        searchable_text = " ".join(
            [
                title_compact,
                normalize_text(
                    province,
                    strip_diacritics=True,
                ),
                normalize_text(
                    category,
                    strip_diacritics=True,
                ),
                content_normalized,
            ]
        )

        if any(
            hint_term in searchable_text
            for hint_term in hint_terms
        ):
            intent_bonus += 0.15

    return (
        (title_score * 0.25)
        + (content_score * 0.55)
        + (province_score * 0.10)
        + (category_score * 0.10)
        + phrase_bonus
        + intent_bonus
    )


def extract_relevant_snippet(
    content,
    query,
    max_chars=320,
):
    content = clean_text(content)

    if not content:
        return ""

    sentences = _split_sentences(content)

    if not sentences:
        return content[:max_chars].strip()

    scored_sentences = [
        (
            compute_query_match_score(
                query=query,
                content=sentence,
            ),
            idx,
            sentence,
        )
        for idx, sentence in enumerate(sentences)
    ]

    scored_sentences.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    best_score, best_idx, best_sentence = (
        scored_sentences[0]
    )

    if best_score <= 0:
        snippet = content[:max_chars].strip()
        return snippet

    selected = [best_sentence]
    total_len = len(best_sentence)

    left = best_idx - 1
    right = best_idx + 1

    while total_len < max_chars and (
        left >= 0 or right < len(sentences)
    ):
        expanded = False

        if right < len(sentences):
            candidate = sentences[right]
            extra = len(candidate) + 1

            if total_len + extra <= max_chars:
                selected.append(candidate)
                total_len += extra
                right += 1
                expanded = True

        if left >= 0 and total_len < max_chars:
            candidate = sentences[left]
            extra = len(candidate) + 1

            if total_len + extra <= max_chars:
                selected.insert(0, candidate)
                total_len += extra
                left -= 1
                expanded = True

        if not expanded:
            break

    return " ".join(selected).strip()


def _split_long_unit(text, chunk_size):
    words = text.split()

    if not words:
        return []

    units = []
    current_words = []
    current_len = 0

    for word in words:
        extra = len(word) + (1 if current_words else 0)

        if current_words and current_len + extra > chunk_size:
            units.append(" ".join(current_words))
            current_words = [word]
            current_len = len(word)
            continue

        current_words.append(word)
        current_len += extra

    if current_words:
        units.append(" ".join(current_words))

    return units


def _trim_overlap(units, overlap):
    if overlap <= 0:
        return []

    kept_units = []
    total_len = 0

    for unit in reversed(units):
        extra = len(unit) + (1 if kept_units else 0)

        if kept_units and total_len + extra > overlap:
            break

        kept_units.insert(0, unit)
        total_len += extra

    return kept_units


def split_chunks(text, chunk_size=500, overlap=100):
    text = clean_text(
        text,
        keep_newlines=True,
    )

    if not text:
        return []

    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n")
        if paragraph.strip()
    ]

    units = []

    for paragraph in paragraphs:
        sentences = _split_sentences(paragraph)

        if not sentences:
            continue

        for sentence in sentences:
            if len(sentence) <= chunk_size:
                units.append(sentence)
                continue

            units.extend(
                _split_long_unit(
                    sentence,
                    chunk_size=chunk_size,
                )
            )

    if not units:
        return []

    chunks = []
    current_units = []
    current_len = 0

    for unit in units:
        extra = len(unit) + (1 if current_units else 0)

        if current_units and current_len + extra > chunk_size:
            chunks.append(" ".join(current_units))
            current_units = _trim_overlap(
                current_units,
                overlap=overlap,
            )
            current_len = len(" ".join(current_units))

            if current_units:
                extra = len(unit) + 1
            else:
                extra = len(unit)

        if current_units and current_len + extra > chunk_size:
            chunks.append(" ".join(current_units))
            current_units = []
            current_len = 0
            extra = len(unit)

        if current_units:
            current_units.append(unit)
            current_len += extra
        else:
            current_units = [unit]
            current_len = len(unit)

    if current_units:
        chunks.append(" ".join(current_units))

    return chunks


def normalize_answer(text):
    return normalize_text(
        text,
        strip_diacritics=True,
    )
