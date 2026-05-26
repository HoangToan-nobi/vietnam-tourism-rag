import sys
import re
import argparse

from pathlib import Path

import torch

from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
)

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT_DIR))

from config import (
    GENERATION_MODEL_NAME,
    TOP_K,
    GENERATION_MAX_INPUT_TOKENS,
    GENERATION_MAX_NEW_TOKENS,
    ENABLE_EXTRACTIVE_FALLBACK,
    ENABLE_LLM_GENERATION,
    GENERATION_DEVICE,
    RETRIEVAL_EMBEDDING_DEVICE,
)

from src.retrieval.hybrid_search import HybridSearcher
from src.generation.extractive_fallback import (
    build_extractive_answer,
)
from src.generation.prompt_builder import (
    build_messages,
    build_prompt,
)
from src.utils.text import clean_text, normalize_text


class AnswerGenerator:
    def __init__(self, enable_llm=ENABLE_LLM_GENERATION):
        self.searcher = HybridSearcher()

        self.tokenizer = None

        self.model = None

        self.model_type = None

        self.enable_llm = enable_llm

        self.device = torch.device(GENERATION_DEVICE)

        self.generation_mode = "uninitialized"

    def load(self):
        print("[LOADING RETRIEVER]")

        self.searcher.load_bm25()

        try:
            self.searcher.load_embedding_model(
                device=RETRIEVAL_EMBEDDING_DEVICE
            )
            self.searcher.load_faiss()
        except Exception as exc:
            print(
                "[WARN] Semantic retrieval unavailable. "
                f"Using BM25-only mode: {exc}"
            )

        if not self.enable_llm:
            print("[GENERATION MODE] extractive_only")
            self.generation_mode = "extractive_only"
            return

        print("[LOADING GENERATION MODEL]")

        try:
            config = AutoConfig.from_pretrained(
                GENERATION_MODEL_NAME
            )

            self.tokenizer = AutoTokenizer.from_pretrained(
                GENERATION_MODEL_NAME
            )
        except Exception as exc:
            if ENABLE_EXTRACTIVE_FALLBACK:
                print(
                    "[WARN] Generation model unavailable. "
                    f"Using extractive fallback: {exc}"
                )
                self.generation_mode = (
                    "extractive_only"
                )
                return

            raise RuntimeError(
                "Failed to load the generation model/tokenizer. "
                "Ensure the model is cached locally or network access is available."
            ) from exc

        model_kwargs = {
            "low_cpu_mem_usage": True,
        }

        if self.device.type == "cuda":
            if torch.cuda.is_bf16_supported():
                model_kwargs["torch_dtype"] = (
                    torch.bfloat16
                )
            else:
                model_kwargs["torch_dtype"] = (
                    torch.float16
                )

        if getattr(config, "is_encoder_decoder", False):
            self.model_type = "seq2seq"

            try:
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    GENERATION_MODEL_NAME,
                    **model_kwargs,
                )
            except Exception as exc:
                if ENABLE_EXTRACTIVE_FALLBACK:
                    print(
                        "[WARN] Seq2seq model unavailable. "
                        f"Using extractive fallback: {exc}"
                    )
                    self.generation_mode = (
                        "extractive_only"
                    )
                    self.model = None
                    return

                raise RuntimeError(
                    "Failed to load the seq2seq generation model."
                ) from exc

        else:
            self.model_type = "causal"

            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    GENERATION_MODEL_NAME,
                    **model_kwargs,
                )
            except Exception as exc:
                if ENABLE_EXTRACTIVE_FALLBACK:
                    print(
                        "[WARN] Causal model unavailable. "
                        f"Using extractive fallback: {exc}"
                    )
                    self.generation_mode = (
                        "extractive_only"
                    )
                    self.model = None
                    return

                raise RuntimeError(
                    "Failed to load the causal generation model."
                ) from exc

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.to(self.device)
        self.model.eval()
        self.generation_mode = "llm"

        print(f"[MODEL TYPE] {self.model_type}")

    def _build_inputs(
        self,
        question,
        retrieved_docs,
    ):
        if (
            self.model_type == "causal"
            and hasattr(
                self.tokenizer,
                "apply_chat_template",
            )
        ):
            messages = build_messages(
                question=question,
                retrieved_docs=retrieved_docs,
            )

            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = build_prompt(
                question=question,
                retrieved_docs=retrieved_docs,
            )

        return self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=GENERATION_MAX_INPUT_TOKENS,
        )

    def _post_process_answer(self, answer):
        answer = answer.strip()

        answer = re.sub(
            r"^trả lời(?: ngắn)?:\s*",
            "",
            answer,
            flags=re.IGNORECASE,
        ).strip()

        answer = re.sub(
            r"\n{2,}",
            "\n",
            answer,
        )

        lines = [
            line.strip()
            for line in answer.splitlines()
            if line.strip()
        ]

        if not lines:
            return "Không tìm thấy thông tin."

        answer = " ".join(lines[:3]).strip()

        if "không tìm thấy thông tin" in answer.lower():
            return "Không tìm thấy thông tin."

        return answer

    def _metadata_answer(self, question):
        normalized_question = normalize_text(
            question,
            strip_diacritics=True,
        )

        if not any(
            marker in normalized_question
            for marker in (
                "thuoc tinh nao",
                "thuoc thanh pho nao",
                "nam o dau",
                "o dau",
            )
        ):
            return ""

        chunks = self.searcher.chunks or getattr(
            self.searcher.bm25,
            "chunks",
            [],
        )

        candidates = []

        for chunk in chunks:
            title = chunk.get("title", "")
            province = chunk.get("province", "")

            if not title or not province:
                continue

            normalized_title = normalize_text(
                title,
                strip_diacritics=True,
            )

            if (
                normalized_title
                and normalized_title in normalized_question
            ):
                candidates.append(
                    (
                        len(normalized_title),
                        province,
                    )
                )

        if not candidates:
            return ""

        candidates.sort(
            reverse=True,
        )

        return candidates[0][1]

    def _matching_title_chunks(self, question):
        normalized_question = normalize_text(
            question,
            strip_diacritics=True,
        )

        chunks = self.searcher.chunks or getattr(
            self.searcher.bm25,
            "chunks",
            [],
        )

        matches = []

        for chunk in chunks:
            title = chunk.get("title", "")

            if not title:
                continue

            normalized_title = normalize_text(
                title,
                strip_diacritics=True,
            )

            if (
                normalized_title
                and normalized_title in normalized_question
            ):
                matches.append(
                    (
                        len(normalized_title),
                        chunk,
                    )
                )

            if (
                "quoc tu giam" in normalized_question
                and "quoc tu giam" in normalized_title
            ):
                matches.append(
                    (
                        len("quoc tu giam"),
                        chunk,
                    )
                )

        matches.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        if not matches:
            return []

        best_score = matches[0][0]

        return [
            chunk
            for score, chunk in matches
            if score == best_score
        ]

    def _corpus_direct_answer(self, question):
        normalized_question = normalize_text(
            question,
            strip_diacritics=True,
        )

        matching_chunks = self._matching_title_chunks(
            question
        )

        if not matching_chunks:
            return ""

        combined_text = " ".join(
            chunk.get("content", "")
            for chunk in matching_chunks
        )

        if any(
            marker in normalized_question
            for marker in (
                "nguyen lieu",
                "thanh phan",
                "lam tu gi",
                "gom nhung gi",
            )
        ):
            patterns = [
                r"Thành phần chính ([^.;:]+?)(?: Biến thể| Nấu ăn| Media|$)",
                r"Nguyên liệu chính[^:]*: (.+?)(?: Đầu tiên| Sau đó| Cách làm|$)",
                r"được làm từ nguyên liệu chính là ([^.;]+)",
            ]

            for pattern in patterns:
                match = re.search(
                    pattern,
                    combined_text,
                    flags=re.IGNORECASE,
                )

                if match:
                    return clean_text(
                        match.group(1)
                    ).strip(" ,.;:")

        if (
            "xay dung tu nam nao" in normalized_question
            or "duoc xay dung tu nam nao" in normalized_question
        ):
            patterns = [
                r"Văn miếu được xây dựng từ năm ([0-9]{3,4})",
                r"được xây dựng từ năm ([0-9]{3,4})",
                r"xây dựng từ năm ([0-9]{3,4})",
            ]

            for pattern in patterns:
                match = re.search(
                    pattern,
                    combined_text,
                    flags=re.IGNORECASE,
                )

                if match:
                    return match.group(1)

        if (
            "nam o dau" in normalized_question
            or "o dau" in normalized_question
        ):
            for chunk in matching_chunks:
                title = chunk.get("title", "")
                content = chunk.get("content", "")

                if not title or not content:
                    continue

                title_location_match = re.search(
                    rf"{re.escape(title)}[^.;:]{{0,260}}"
                    r"là một [^.;:]{0,260}nằm ở ([^.;:]+)",
                    content,
                    flags=re.IGNORECASE | re.DOTALL,
                )

                if title_location_match:
                    location = title_location_match.group(1).strip()
                    normalized_location = normalize_text(
                        location,
                        strip_diacritics=True,
                    )
                    normalized_title = normalize_text(
                        title,
                        strip_diacritics=True,
                    )

                    if (
                        normalized_title not in normalized_location
                        and "ben canh" not in normalized_location
                    ):
                        return location

                sentences = re.split(
                    r"(?<=[\.\!\?\;\:])\s+",
                    content,
                )

                for sentence in sentences:
                    normalized_title = normalize_text(
                        title,
                        strip_diacritics=True,
                    )
                    normalized_sentence = normalize_text(
                        sentence,
                        strip_diacritics=True,
                    )

                    title_pos = normalized_sentence.find(
                        normalized_title
                    )
                    location_pos = normalized_sentence.find(
                        "nam o"
                    )

                    if (
                        title_pos == -1
                        or location_pos == -1
                        or title_pos > location_pos
                        or location_pos - title_pos > 220
                    ):
                        continue

                    match = re.search(
                        r"nằm ở ([^.;:]+)",
                        sentence,
                        flags=re.IGNORECASE,
                    )

                    if match:
                        location = match.group(1).strip()
                        normalized_location = normalize_text(
                            location,
                            strip_diacritics=True,
                        )

                        if (
                            normalized_title in normalized_location
                            or "ben canh" in normalized_location
                        ):
                            continue

                        return location

        if (
            "con duoc goi la gi" in normalized_question
            or "goi la gi" in normalized_question
        ):
            patterns = [
                r"còn được gọi là ([^,.;:]+)",
                r"còn được viết là ([^,.;:]+)",
            ]

            for pattern in patterns:
                match = re.search(
                    pattern,
                    combined_text,
                    flags=re.IGNORECASE,
                )

                if match:
                    alias = match.group(1).strip()

                    if " là " in alias:
                        alias = alias.split(
                            " là ",
                            1,
                        )[0].strip()

                    return alias

        if "duoc coi la gi" in normalized_question:
            patterns = [
                r"(trường đại học đầu tiên của Việt Nam)",
                r"coi đây là ([^.;:]+)",
            ]

            for pattern in patterns:
                match = re.search(
                    pattern,
                    combined_text,
                    flags=re.IGNORECASE,
                )

                if match:
                    return match.group(1).strip()

        return ""

    def _category_list_answer(
        self,
        question,
        category,
        intent_markers,
    ):
        normalized_question = normalize_text(
            question,
            strip_diacritics=True,
        )

        if not any(
            marker in normalized_question
            for marker in intent_markers
        ):
            return ""

        chunks = self.searcher.chunks or getattr(
            self.searcher.bm25,
            "chunks",
            [],
        )

        province_candidates = []

        for chunk in chunks:
            province = chunk.get("province", "")

            if not province:
                continue

            normalized_province = normalize_text(
                province,
                strip_diacritics=True,
            )

            if normalized_province in normalized_question:
                province_candidates.append(
                    (
                        len(normalized_province),
                        province,
                    )
                )

        if not province_candidates:
            return ""

        province_candidates.sort(
            reverse=True,
        )
        target_province = province_candidates[0][1]

        seen_titles = set()
        titles = []

        for chunk in chunks:
            if (
                chunk.get("category") != category
                or chunk.get("province") != target_province
            ):
                continue

            title = clean_text(
                chunk.get("title", "")
            )

            if not title or title in seen_titles:
                continue

            seen_titles.add(title)
            titles.append(title)

        if not titles:
            return ""

        return ", ".join(titles[:8])

    def _cuisine_list_answer(self, question):
        return self._category_list_answer(
            question=question,
            category="cuisine",
            intent_markers=(
                "dac san",
                "mon an",
                "am thuc",
            ),
        )

    def _attraction_list_answer(self, question):
        return self._category_list_answer(
            question=question,
            category="attraction",
            intent_markers=(
                "dia diem du lich",
                "diem du lich",
                "diem tham quan",
                "tham quan",
                "danh thang",
            ),
        )

    def _historical_site_list_answer(self, question):
        return self._category_list_answer(
            question=question,
            category="historical_site",
            intent_markers=(
                "di tich lich su",
                "di tich",
                "di san",
                "den chua",
                "chua",
                "den",
            ),
        )

    def _festival_list_answer(self, question):
        return self._category_list_answer(
            question=question,
            category="culture_festival",
            intent_markers=(
                "le hoi",
                "hoi",
                "su kien van hoa",
                "van hoa",
            ),
        )

    def _accommodation_list_answer(self, question):
        return self._category_list_answer(
            question=question,
            category="accommodation",
            intent_markers=(
                "khach san",
                "resort",
                "homestay",
                "luu tru",
                "nghi duong",
            ),
        )

    def _travel_guide_list_answer(self, question):
        return self._category_list_answer(
            question=question,
            category="travel_guide",
            intent_markers=(
                "lich trinh",
                "cam nang",
                "goi y",
                "ke hoach",
                "tour",
            ),
        )

    def generate_answer(self, question):
        metadata_answer = self._metadata_answer(
            question
        )

        if metadata_answer:
            return {
                "question": question,
                "answer": metadata_answer,
                "retrieved_docs": [],
                "retrieval_mode": self.searcher.retrieval_mode,
                "generation_mode": "metadata_lookup",
            }

        corpus_answer = self._corpus_direct_answer(
            question
        )

        if corpus_answer:
            return {
                "question": question,
                "answer": corpus_answer,
                "retrieved_docs": [],
                "retrieval_mode": self.searcher.retrieval_mode,
                "generation_mode": "corpus_lookup",
            }

        cuisine_list_answer = self._cuisine_list_answer(
            question
        )

        if cuisine_list_answer:
            return {
                "question": question,
                "answer": cuisine_list_answer,
                "retrieved_docs": [],
                "retrieval_mode": self.searcher.retrieval_mode,
                "generation_mode": "metadata_lookup",
            }

        attraction_list_answer = self._attraction_list_answer(
            question
        )

        if attraction_list_answer:
            return {
                "question": question,
                "answer": attraction_list_answer,
                "retrieved_docs": [],
                "retrieval_mode": self.searcher.retrieval_mode,
                "generation_mode": "metadata_lookup",
            }

        for list_answer in (
            self._historical_site_list_answer(question),
            self._festival_list_answer(question),
            self._accommodation_list_answer(question),
            self._travel_guide_list_answer(question),
        ):
            if list_answer:
                return {
                    "question": question,
                    "answer": list_answer,
                    "retrieved_docs": [],
                    "retrieval_mode": self.searcher.retrieval_mode,
                    "generation_mode": "metadata_lookup",
                }

        retrieved_docs = self.searcher.hybrid_search(
            query=question,
            top_k=TOP_K,
        )

        if not retrieved_docs:
            return {
                "question": question,
                "answer": "Không tìm thấy thông tin.",
                "retrieved_docs": [],
                "retrieval_mode": self.searcher.retrieval_mode,
                "generation_mode": self.generation_mode,
            }

        if self.model is None:
            answer = build_extractive_answer(
                question=question,
                retrieved_docs=retrieved_docs,
            )

            return {
                "question": question,
                "answer": answer,
                "retrieved_docs": retrieved_docs,
                "retrieval_mode": self.searcher.retrieval_mode,
                "generation_mode": self.generation_mode,
            }

        inputs = self._build_inputs(
            question=question,
            retrieved_docs=retrieved_docs,
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=GENERATION_MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        if self.model_type == "causal":
            input_length = inputs["input_ids"].shape[1]

            generated_tokens = outputs[0][input_length:]

            answer = self.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True,
            )

        else:
            answer = self.tokenizer.decode(
                outputs[0],
                skip_special_tokens=True,
            )

        answer = self._post_process_answer(
            answer
        )

        return {
            "question": question,
            "answer": answer,
            "retrieved_docs": retrieved_docs,
            "retrieval_mode": self.searcher.retrieval_mode,
            "generation_mode": self.generation_mode,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Interactive question answering."
    )
    parser.add_argument(
        "--mode",
        choices=["extractive", "llm"],
        default="extractive",
        help="extractive answers fast from retrieved text; llm loads the generation model.",
    )
    parser.add_argument(
        "--question",
        default="",
        help="Run one question and exit instead of opening interactive mode.",
    )
    args = parser.parse_args()

    qa = AnswerGenerator(
        enable_llm=args.mode == "llm"
    )

    qa.load()

    if args.question.strip():
        result = qa.generate_answer(args.question)

        print("\nQuestion:")
        print(args.question)

        print("\nAnswer:")
        print(result["answer"])

        print("\nSources:")
        for idx, item in enumerate(
            result["retrieved_docs"],
            start=1,
        ):
            chunk = item["chunk"]

            print(
                f"{idx}. {chunk['title']} - {chunk['url']}"
            )

        return

    while True:
        question = input("\nQuestion: ")

        if question.lower() == "exit":
            break

        result = qa.generate_answer(question)

        print("\nAnswer:")
        print(result["answer"])

        print("\nSources:")

        for idx, item in enumerate(
            result["retrieved_docs"],
            start=1,
        ):
            chunk = item["chunk"]

            print(
                f"{idx}. {chunk['title']} - {chunk['url']}"
            )


if __name__ == "__main__":
    main()
