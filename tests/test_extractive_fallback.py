import unittest

from src.generation.extractive_fallback import (
    build_extractive_answer,
)
from src.generation.generate_answer import AnswerGenerator


class TestExtractiveFallback(unittest.TestCase):
    def test_corpus_direct_location_uses_question_subject(self):
        qa = AnswerGenerator(enable_llm=False)
        qa.searcher.chunks = [
            {
                "title": "Hồ Hoàn Kiếm",
                "content": (
                    "Lầu Ngũ Long nằm ở bờ Đông hồ Hoàn Kiếm. "
                    "Hồ Hoàn Kiếm là một hồ nước ngọt tự nhiên nằm ở "
                    "phường Hoàn Kiếm, trung tâm thành phố Hà Nội."
                ),
            }
        ]

        answer = qa._corpus_direct_answer(
            "Hồ Hoàn Kiếm nằm ở đâu?"
        )

        self.assertEqual(
            answer,
            "phường Hoàn Kiếm, trung tâm thành phố Hà Nội",
        )

    def test_build_extractive_answer_for_location_question(self):
        retrieved_docs = [
            {
                "chunk": {
                    "title": "Hồ Hoàn Kiếm",
                    "province": "Hà Nội",
                    "category": "attraction",
                    "content": (
                        "Hồ Hoàn Kiếm là điểm đến nổi tiếng. "
                        "Hồ Hoàn Kiếm nằm ở phường Hoàn Kiếm, thành phố Hà Nội."
                    ),
                    "doc_id": "ho_hoan_kiem",
                },
                "snippet": (
                    "Hồ Hoàn Kiếm nằm ở phường Hoàn Kiếm, thành phố Hà Nội."
                ),
            }
        ]

        answer = build_extractive_answer(
            "Hồ Hoàn Kiếm ở đâu?",
            retrieved_docs,
        )

        self.assertEqual(
            answer,
            "phường Hoàn Kiếm, thành phố Hà Nội",
        )

    def test_cuisine_list_answer_uses_province_metadata(self):
        qa = AnswerGenerator(enable_llm=False)
        qa.searcher.chunks = [
            {
                "title": "Chả mực Hạ Long",
                "province": "Quảng Ninh",
                "category": "cuisine",
                "content": "",
            },
            {
                "title": "Sá sùng Vân Đồn",
                "province": "Quảng Ninh",
                "category": "cuisine",
                "content": "",
            },
            {
                "title": "Vịnh Hạ Long",
                "province": "Quảng Ninh",
                "category": "attraction",
                "content": "",
            },
        ]

        answer = qa._cuisine_list_answer(
            "Liệt kê các đặc sản của tỉnh Quảng Ninh."
        )

        self.assertEqual(
            answer,
            "Chả mực Hạ Long, Sá sùng Vân Đồn",
        )

    def test_attraction_list_answer_uses_province_metadata(self):
        qa = AnswerGenerator(enable_llm=False)
        qa.searcher.chunks = [
            {
                "title": "Vịnh Hạ Long",
                "province": "Quảng Ninh",
                "category": "attraction",
                "content": "",
            },
            {
                "title": "Yên Tử",
                "province": "Quảng Ninh",
                "category": "attraction",
                "content": "",
            },
            {
                "title": "Chả mực Hạ Long",
                "province": "Quảng Ninh",
                "category": "cuisine",
                "content": "",
            },
        ]

        answer = qa._attraction_list_answer(
            "Liệt kê các điểm du lịch ở tỉnh Quảng Ninh."
        )

        self.assertEqual(
            answer,
            "Vịnh Hạ Long, Yên Tử",
        )

    def test_festival_list_answer_uses_province_metadata(self):
        qa = AnswerGenerator(enable_llm=False)
        qa.searcher.chunks = [
            {
                "title": "Lễ hội Chùa Hương",
                "province": "Hà Nội",
                "category": "culture_festival",
                "content": "",
            },
            {
                "title": "Lễ hội Gò Đống Đa",
                "province": "Hà Nội",
                "category": "culture_festival",
                "content": "",
            },
        ]

        answer = qa._festival_list_answer(
            "Hà Nội có những lễ hội nào?"
        )

        self.assertEqual(
            answer,
            "Lễ hội Chùa Hương, Lễ hội Gò Đống Đa",
        )

    def test_accommodation_list_answer_uses_province_metadata(self):
        qa = AnswerGenerator(enable_llm=False)
        qa.searcher.chunks = [
            {
                "title": "InterContinental Hanoi Westlake",
                "province": "Hà Nội",
                "category": "accommodation",
                "content": "",
            },
            {
                "title": "Sofitel Legend Metropole Hà Nội",
                "province": "Hà Nội",
                "category": "accommodation",
                "content": "",
            },
        ]

        answer = qa._accommodation_list_answer(
            "Gợi ý khách sạn lưu trú ở Hà Nội."
        )

        self.assertEqual(
            answer,
            "InterContinental Hanoi Westlake, Sofitel Legend Metropole Hà Nội",
        )

    def test_corpus_direct_answer_extracts_ingredients(self):
        qa = AnswerGenerator(enable_llm=False)
        qa.searcher.chunks = [
            {
                "title": "Chả mực Hạ Long",
                "content": (
                    "Chả mực Hạ Long thành phẩm. "
                    "Nguyên liệu chính của chả mực bao gồm: "
                    "Mực, trứng gà, thìa là, mỡ gáy, tỏi băm, gia vị, tiêu."
                ),
            }
        ]

        answer = qa._corpus_direct_answer(
            "Chả mực Hạ Long có nguyên liệu chính gồm những gì?"
        )

        self.assertEqual(
            answer,
            "Mực, trứng gà, thìa là, mỡ gáy, tỏi băm, gia vị, tiêu",
        )

    def test_build_extractive_answer_handles_empty_results(self):
        answer = build_extractive_answer(
            "Hồ Hoàn Kiếm ở đâu?",
            [],
        )

        self.assertEqual(
            answer,
            "Không tìm thấy thông tin.",
        )


if __name__ == "__main__":
    unittest.main()
