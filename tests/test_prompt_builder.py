import unittest

from src.generation.prompt_builder import (
    build_context,
    select_context_docs,
)


class TestPromptBuilder(unittest.TestCase):
    def test_select_context_docs_deduplicates_doc_ids(self):
        docs = [
            {
                "chunk": {
                    "doc_id": "doc_1",
                    "title": "Hồ Hoàn Kiếm",
                    "province": "Hà Nội",
                    "category": "attraction",
                    "content": "A",
                },
                "snippet": "A",
            },
            {
                "chunk": {
                    "doc_id": "doc_1",
                    "title": "Hồ Hoàn Kiếm",
                    "province": "Hà Nội",
                    "category": "attraction",
                    "content": "B",
                },
                "snippet": "B",
            },
            {
                "chunk": {
                    "doc_id": "doc_2",
                    "title": "Hà Nội",
                    "province": "Hà Nội",
                    "category": "province",
                    "content": "C",
                },
                "snippet": "C",
            },
        ]

        selected = select_context_docs(
            docs,
            top_k=3,
        )

        self.assertEqual(
            [item["chunk"]["doc_id"] for item in selected],
            ["doc_1", "doc_2"],
        )

    def test_build_context_uses_snippet(self):
        docs = [
            {
                "chunk": {
                    "doc_id": "doc_1",
                    "title": "Hồ Hoàn Kiếm",
                    "province": "Hà Nội",
                    "category": "attraction",
                    "content": "RAW CONTENT",
                },
                "snippet": "SNIPPET CONTENT",
            }
        ]

        context = build_context(docs)

        self.assertIn(
            "SNIPPET CONTENT",
            context,
        )
        self.assertNotIn(
            "RAW CONTENT",
            context,
        )


if __name__ == "__main__":
    unittest.main()
