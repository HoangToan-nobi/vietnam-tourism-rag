import unittest

from src.utils.text import (
    extract_relevant_snippet,
    split_chunks,
)


class TestTextUtils(unittest.TestCase):
    def test_split_chunks_keeps_sentence_boundaries(self):
        text = (
            "Hồ Hoàn Kiếm nằm ở trung tâm Hà Nội. "
            "Nơi đây là điểm tham quan nổi tiếng. "
            "Du khách thường ghé thăm vào buổi tối."
        )

        chunks = split_chunks(
            text,
            chunk_size=70,
            overlap=20,
        )

        self.assertGreaterEqual(
            len(chunks),
            2,
        )
        self.assertIn(
            "Hồ Hoàn Kiếm nằm ở trung tâm Hà Nội.",
            chunks[0],
        )

    def test_extract_relevant_snippet_prefers_matching_sentence(self):
        text = (
            "Hà Nội có nhiều địa điểm nổi tiếng. "
            "Hồ Hoàn Kiếm nằm ở phường Hoàn Kiếm, thành phố Hà Nội. "
            "Nơi đây thu hút rất nhiều khách du lịch."
        )

        snippet = extract_relevant_snippet(
            content=text,
            query="Hồ Hoàn Kiếm ở đâu?",
            max_chars=120,
        )

        self.assertIn(
            "Hồ Hoàn Kiếm nằm ở phường Hoàn Kiếm",
            snippet,
        )


if __name__ == "__main__":
    unittest.main()
