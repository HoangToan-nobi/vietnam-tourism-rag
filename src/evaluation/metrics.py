import re
import string

from collections import Counter


def normalize_text(text):
    text = text.lower()

    text = text.strip()

    text = re.sub(
        f"[{re.escape(string.punctuation)}]",
        "",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text


def exact_match_score(
    prediction,
    reference,
):
    prediction = normalize_text(
        prediction
    )

    reference = normalize_text(
        reference
    )

    return int(
        prediction == reference
    )


def f1_score(
    prediction,
    reference,
):
    prediction_tokens = normalize_text(
        prediction
    ).split()

    reference_tokens = normalize_text(
        reference
    ).split()

    common = (
        Counter(prediction_tokens)
        &
        Counter(reference_tokens)
    )

    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = (
        num_same /
        len(prediction_tokens)
    )

    recall = (
        num_same /
        len(reference_tokens)
    )

    f1 = (
        2 * precision * recall
    ) / (
        precision + recall
    )

    return f1


def recall_score(
    prediction,
    reference,
):
    prediction_tokens = set(
        normalize_text(
            prediction
        ).split()
    )

    reference_tokens = set(
        normalize_text(
            reference
        ).split()
    )

    if len(reference_tokens) == 0:
        return 0.0

    overlap = (
        prediction_tokens
        &
        reference_tokens
    )

    return (
        len(overlap) /
        len(reference_tokens)
    )