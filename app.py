import streamlit as st

from src.generation.generate_answer import AnswerGenerator


@st.cache_resource
def load_qa_system():
    qa = AnswerGenerator()
    qa.load()
    return qa


def main():
    st.set_page_config(
        page_title="Vietnam Tourism RAG",
        page_icon="🌏",
        layout="wide",
    )

    st.title("Vietnam Tourism RAG Chatbot")

    st.write(
        "Hệ thống hỏi đáp du lịch Việt Nam sử dụng RAG."
    )

    try:
        qa = load_qa_system()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    question = st.text_input(
        "Nhập câu hỏi:",
        placeholder="Ví dụ: Hồ Hoàn Kiếm ở đâu?",
    )

    if st.button("Trả lời"):
        if not question.strip():
            st.warning("Vui lòng nhập câu hỏi.")
            return

        with st.spinner("Đang truy xuất tài liệu và sinh câu trả lời..."):
            result = qa.generate_answer(question)

        st.subheader("Câu trả lời")
        st.write(result["answer"])

        st.caption(
            "Retrieval mode: "
            f"{result.get('retrieval_mode', 'unknown')} | "
            "Generation mode: "
            f"{result.get('generation_mode', 'unknown')}"
        )

        st.subheader("Tài liệu nguồn")

        for idx, item in enumerate(
            result["retrieved_docs"],
            start=1,
        ):
            chunk = item["chunk"]
            snippet = item.get(
                "snippet",
                chunk["content"][:400],
            )

            with st.expander(
                f"{idx}. {chunk['title']} - {chunk['province']}"
            ):
                st.write(f"**Category:** {chunk['category']}")
                st.write(f"**URL:** {chunk['url']}")
                st.write(
                    f"**Fusion score:** {item.get('score', 0):.4f}"
                )
                st.write(
                    f"**Match score:** {item.get('match_score', 0):.4f}"
                )
                st.write(
                    f"**Sources:** {', '.join(item.get('sources', [])) or 'n/a'}"
                )
                st.write("**Relevant snippet:**")
                st.write(snippet)
                st.write("**Chunk content:**")
                st.write(chunk["content"][:1000])


if __name__ == "__main__":
    main()
