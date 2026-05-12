def build_context(retrieved_docs):
    contexts = []

    for idx, item in enumerate(
        retrieved_docs[:3],
        start=1,
    ):
        chunk = item["chunk"]

        short_content = (
            chunk["content"][:500]
        )

        text = (
            f"[Tài liệu {idx}]\n"
            f"{short_content}\n"
        )

        contexts.append(text)

    return "\n".join(contexts)


def build_prompt(question, retrieved_docs):
    context = build_context(
        retrieved_docs
    )

    prompt = f"""
Bạn là hệ thống hỏi đáp du lịch Việt Nam.

Trả lời NGẮN GỌN bằng tiếng Việt.

Chỉ sử dụng thông tin trong tài liệu.

Nếu không có thông tin:
"Không tìm thấy thông tin."

Tài liệu:
{context}

Câu hỏi:
{question}

Trả lời ngắn:
"""

    return prompt.strip()