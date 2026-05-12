import sys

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
)

from src.retrieval.hybrid_search import HybridSearcher
from src.generation.prompt_builder import build_prompt


class AnswerGenerator:
    def __init__(self):
        self.searcher = HybridSearcher()

        self.tokenizer = None

        self.model = None

        self.model_type = None

    def load(self):
        print("[LOADING RETRIEVER]")

        self.searcher.load_embedding_model()
        self.searcher.load_faiss()
        self.searcher.load_bm25()

        print("[LOADING GENERATION MODEL]")

        config = AutoConfig.from_pretrained(
            GENERATION_MODEL_NAME
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            GENERATION_MODEL_NAME
        )

        if getattr(config, "is_encoder_decoder", False):
            self.model_type = "seq2seq"

            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                GENERATION_MODEL_NAME
            )

        else:
            self.model_type = "causal"

            self.model = AutoModelForCausalLM.from_pretrained(
                GENERATION_MODEL_NAME
            )

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()

        print(f"[MODEL TYPE] {self.model_type}")

    def generate_answer(self, question):
        retrieved_docs = self.searcher.hybrid_search(
            query=question,
            top_k=TOP_K,
        )

        prompt = build_prompt(
            question=question,
            retrieved_docs=retrieved_docs,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        if self.model_type == "causal":
            input_length = inputs["input_ids"].shape[1]

            generated_tokens = outputs[0][input_length:]

            answer = self.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True,
            ).strip()

        else:
            answer = self.tokenizer.decode(
                outputs[0],
                skip_special_tokens=True,
            ).strip()

        return {
            "question": question,
            "answer": answer,
            "retrieved_docs": retrieved_docs,
        }


def main():
    qa = AnswerGenerator()

    qa.load()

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