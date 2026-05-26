from config import (
    CONTEXT_MAX_CHARS,
    CONTEXT_TOP_K,
)


def select_context_docs(
    retrieved_docs,
    top_k=CONTEXT_TOP_K,
):
    selected = []
    seen_doc_ids = set()

    for item in retrieved_docs:
        chunk = item["chunk"]
        doc_id = chunk.get("doc_id")

        if doc_id in seen_doc_ids:
            continue

        selected.append(item)
        seen_doc_ids.add(doc_id)

        if len(selected) == top_k:
            break

    return selected


def build_context(retrieved_docs):
    contexts = []

    selected_docs = select_context_docs(
        retrieved_docs
    )

    for idx, item in enumerate(
        selected_docs,
        start=1,
    ):
        chunk = item["chunk"]
        snippet = item.get(
            "snippet",
            chunk["content"],
        )

        short_content = (
            snippet[
                :CONTEXT_MAX_CHARS
            ]
        )

        text = (
            f"[Tài liệu {idx}]\n"
            f"Tiêu đề: {chunk['title']}\n"
            f"Tỉnh/thành: {chunk['province']}\n"
            f"Loại: {chunk['category']}\n"
            f"Nội dung: {short_content}\n"
        )

        contexts.append(text)

    return "\n".join(contexts)


def build_messages(question, retrieved_docs):
    context = build_context(
        retrieved_docs
    )

    system_message = """
Bạn là hệ thống hỏi đáp du lịch Việt Nam.

Nhiệm vụ:
- Trả lời bằng tiếng Việt tự nhiên, ngắn gọn và đúng trọng tâm.
- Chỉ dùng thông tin có trong tài liệu được cung cấp.
- Nếu tài liệu không đủ để trả lời trực tiếp, phải nói đúng câu: "Không tìm thấy thông tin."
- Không suy đoán, không thêm kiến thức ngoài tài liệu.
""".strip()

    user_message = f"""
Tài liệu tham khảo:
{context if context else "Không có tài liệu phù hợp."}

Câu hỏi:
{question}

Yêu cầu trả lời:
- Tối đa 3 câu.
- Nếu có thể, nêu rõ tên địa danh hoặc tỉnh/thành.
- Nếu không đủ dữ kiện, trả lời đúng câu: "Không tìm thấy thông tin."
""".strip()

    return [
        {
            "role": "system",
            "content": system_message,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]


def build_prompt(question, retrieved_docs):
    messages = build_messages(
        question,
        retrieved_docs,
    )

    prompt = "\n\n".join(
        f"{message['role'].upper()}:\n{message['content']}"
        for message in messages
    )

    return prompt.strip()
