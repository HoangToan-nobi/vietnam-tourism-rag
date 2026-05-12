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

    qa = load_qa_system()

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

        st.subheader("Tài liệu nguồn")

        for idx, item in enumerate(
            result["retrieved_docs"],
            start=1,
        ):
            chunk = item["chunk"]

            with st.expander(
                f"{idx}. {chunk['title']} - {chunk['province']}"
            ):
                st.write(f"**Category:** {chunk['category']}")
                st.write(f"**URL:** {chunk['url']}")
                st.write(chunk["content"][:1000])


if __name__ == "__main__":
    main()