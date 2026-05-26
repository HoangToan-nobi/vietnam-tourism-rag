# Report Outline

Use this outline to write `report.pdf`.

## 1. Task And Domain

Describe the factual QA task and the selected Vietnam tourism domain.

## 2. Data Creation

Mention the seed CSV files in `data/seeds/`, the crawler, raw JSON documents, processed documents, and chunks.

Report current local data size:

```text
318 raw documents
316 processed documents
6203 chunks
30 training QA pairs
100 testing QA pairs
10 double-annotated QA pairs for IAA
```

## 3. Annotation Quality

Use `src/evaluation/annotation_agreement.py` to compute agreement on a subset annotated by two members.

Command:

```bash
venv/bin/python src/evaluation/annotation_agreement.py data/annotation/annotator_a_answers.txt data/annotation/annotator_b_answers.txt
```

Report exact-match agreement and average F1 agreement.

Current local IAA result:

```text
Items: 10
Exact-match agreement: 1.0000
Average F1 agreement: 1.0000
```

## 4. Model Details

Describe these two variants:

```text
BM25 + extractive answer
Hybrid FAISS + BM25 + extractive answer
Closed-book no-retrieval baseline
```

Mention the embedding model:

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

Mention that the LLM generation path supports Hugging Face models, but the submitted local run uses extractive fallback for reproducibility.

## 5. Results

Use `reports/experiment_results.json`.

Current local test result:

```text
BM25 + extractive: EM 1.0000, F1 1.0000, Recall 1.0000
Hybrid + extractive: EM 0.6000, F1 0.9482, Recall 0.9499
Closed-book baseline: EM 0.0000, F1 0.0013, Recall 0.0008
Retrieval Hit@5 0.8500, MRR@5 0.7098
```

## 6. Analysis

Compare cases where BM25 works better than hybrid retrieval on short factual questions.

Compare closed-book no-retrieval vs RAG variants to show the benefit of retrieve-and-augment.

Discuss remaining errors:

```text
The main BM25 + extractive system answers all current test questions correctly.
Hybrid retrieval can choose semantically related but less answer-bearing chunks.
The result is measured on a small domain-specific test set, so future work should add more diverse questions.
Question-type analysis is reported in reports/question_type_analysis.json.
```

## 7. Reproducibility

Include the commands from `README.md`, especially:

```bash
source venv/bin/activate
python -m unittest discover -s tests -v
python src/evaluation/run_experiments.py
python src/evaluation/evaluate_retrieval.py
python src/evaluation/analyze_by_question_type.py
streamlit run app.py
```
