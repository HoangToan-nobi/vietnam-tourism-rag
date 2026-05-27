# Vietnam Tourism RAG

Hệ thống hỏi đáp du lịch Việt Nam dùng Retrieval Augmented Generation.

Pipeline hiện tại:

```text
Seed CSV
→ Crawl raw data
→ Build documents
→ Chunking theo câu
→ Metadata
→ Embedding
→ FAISS + BM25
→ Hybrid Retrieval + Rerank
→ Generate Answer
→ Streamlit App
```

## 1. Yêu cầu môi trường

```bash
python3 --version
pip --version
git --version
```

Khuyến nghị: dùng Python 3.10+ và luôn chạy bằng interpreter trong `venv`.

## 2. Cài đặt

```bash
git clone https://github.com/HoangToan-nobi/Vietnam-tourism-rag
cd Vietnam-tourism-rag
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 3. Cấu trúc chính

```text
vietnam-tourism-rag/
├── app.py
├── config.py
├── run_pipeline.py
├── reset_pipeline.sh
├── data/
│   ├── seeds/
│   ├── raw/
│   ├── processed/
│   ├── train/
│   └── test/
├── vector_store/
├── src/
│   ├── crawler/
│   ├── preprocessing/
│   ├── retrieval/
│   ├── generation/
│   ├── evaluation/
│   └── utils/
└── system_outputs/
```

## 4. Seed data

Seed CSV nằm trong `data/seeds/`.

Ví dụ:

```text
data/seeds/provinces_north.csv
data/seeds/attractions_north.csv
data/seeds/cuisine_north.csv
data/seeds/historical_sites_north.csv
data/seeds/culture_festivals_north.csv
data/seeds/accommodations_north.csv
data/seeds/travel_guides_north.csv
```

Format:

```csv
province,title,url
Hà Nội,Hồ Hoàn Kiếm,https://vi.wikipedia.org/wiki/H%E1%BB%93_Ho%C3%A0n_Ki%E1%BA%BFm
```

## 5. Chạy toàn bộ pipeline

```bash
venv/bin/python run_pipeline.py
```

Nếu máy không build nổi FAISS/GPU không hoạt động, chạy pipeline không tạo FAISS:

```bash
venv/bin/python run_pipeline.py --skip-faiss
```

Khi đó hệ thống vẫn chạy bằng BM25-only.

Pipeline sẽ chạy:

```text
1. Crawl seed CSV
2. Build documents
3. Chunking
4. Build metadata
5. Build FAISS index, trừ khi dùng --skip-faiss
```

Output chính:

```text
data/raw/
data/processed/documents/
data/processed/chunks/
data/processed/metadata/
vector_store/faiss.index
vector_store/chunks.pkl
```

Lưu ý:

```text
- build_documents và chunking sẽ rebuild sạch output cũ trước khi tạo lại.
- Lần chạy đầu cần tải model embedding từ Hugging Face.
- Nếu đang offline, hãy cache model trước rồi mới rebuild FAISS.
- Nếu FAISS hoặc embedding model chưa sẵn sàng, retrieval sẽ fallback về BM25-only.
```

## 6. Chạy từng bước

Crawl:

```bash
venv/bin/python src/crawler/crawl_seed.py
```

Build documents:

```bash
venv/bin/python src/preprocessing/build_documents.py
```

Chunking:

```bash
venv/bin/python src/preprocessing/chunking.py
```

Build metadata:

```bash
venv/bin/python src/preprocessing/build_metadata.py
```

Build FAISS:

```bash
venv/bin/python src/retrieval/build_faiss.py
```

## 7. Test retrieval và generation

Test retrieval:

```bash
venv/bin/python src/retrieval/hybrid_search.py
```

Test generation:

```bash
venv/bin/python src/generation/generate_answer.py
```

Ví dụ câu hỏi:

```text
Hồ Hoàn Kiếm ở đâu?
```

Thoát:

```text
exit
```

## 8. Chạy app

Linux/macOS:

```bash
venv/bin/python -m streamlit run app.py --server.fileWatcherType none
```

Windows PowerShell:

```powershell
python -m streamlit run app.py --server.fileWatcherType none
```

Sau khi chạy, mở:

```text
http://localhost:8501
```

App hiển thị câu trả lời cho câu hỏi nhập vào. Nếu có evidence trực tiếp từ retrieval, app cũng hiển thị thêm tài liệu nguồn và snippet liên quan.

```text
- câu trả lời
- retrieval mode: hybrid hoặc bm25_only
- generation mode: llm hoặc extractive_only
- tài liệu nguồn/snippet nếu có
```

## 9. Test set và evaluation

Chạy unit tests:

```bash
venv/bin/python -m unittest discover -s tests -v
```

Questions:

```text
data/test/questions.txt
```

Reference answers:

```text
data/test/reference_answers.txt
```

Sinh system output:

```bash
venv/bin/python src/generation/generate_submission.py
```

Lệnh này đọc `data/test/questions.txt` và ghi kết quả vào:

```text
system_outputs/system_output_1.txt
```

Evaluate:

```bash
venv/bin/python src/evaluation/evaluate.py
```

Evaluate retrieval:

```bash
venv/bin/python src/evaluation/evaluate_retrieval.py
```

Phân tích theo loại câu hỏi:

```bash
venv/bin/python src/evaluation/analyze_by_question_type.py
```

Chạy các biến thể hệ thống và tự đánh giá:

```bash
venv/bin/python src/evaluation/run_experiments.py
```

Lưu ý: lệnh trên chạy cả `hybrid_extractive`, có thể chậm trên máy không có GPU vì phải encode query bằng SentenceTransformer. Nếu chỉ cần sinh output chính để nộp hoặc kiểm tra nhanh, dùng:

```bash
venv/bin/python src/evaluation/run_experiments.py --variants bm25_extractive
```

Lệnh đầy đủ `run_experiments.py` sẽ sinh:

```text
system_outputs/system_output_1.txt  # bm25 + extractive
system_outputs/system_output_2.txt  # hybrid + extractive
system_outputs/system_output_3.txt  # closed-book no retrieval
reports/experiment_results.json
```

Lệnh `--variants bm25_extractive` chỉ sinh/cập nhật `system_outputs/system_output_1.txt` và kết quả tương ứng cho variant BM25.

Tính IAA cho hai file annotation song song:

```bash
venv/bin/python src/evaluation/annotation_agreement.py path/to/annotator_a.txt path/to/annotator_b.txt
```

Nếu chỉ muốn sinh một file output chính:

```bash
venv/bin/python src/generation/generate_submission.py
```

Trong cấu hình hiện tại, `ENABLE_LLM_GENERATION = False`, nên lệnh này dùng extractive fallback và không tải generation model lớn.

Sau đó đánh giá:

```bash
venv/bin/python src/evaluation/evaluate.py
```

## 10. Quy trình chạy khuyến nghị

Chạy từ đầu khi đã có internet hoặc model embedding đã được cache:

```bash
source venv/bin/activate
python run_pipeline.py --skip-faiss
python -m unittest discover -s tests -v
python src/evaluation/run_experiments.py --variants bm25_extractive
python src/evaluation/evaluate_retrieval.py
python src/evaluation/analyze_by_question_type.py
python -m streamlit run app.py --server.fileWatcherType none
```

Nếu đang offline và FAISS/model embedding không load được, hệ thống vẫn fallback sang BM25-only cho phần hỏi đáp.

Metric hiện có:

```text
Exact Match
F1
Recall
Hit@K cho retrieval weak supervision
MRR@K cho retrieval weak supervision
```

Kết quả local hiện tại trên bộ test 105 câu do nhóm tự xây dựng:

```text
BM25 + extractive: EM 0.9524, F1 0.9643, Recall 0.9767
Hybrid + extractive: EM 0.5714, F1 0.9159, Recall 0.9305
Closed-book baseline: EM 0.0000, F1 0.0012, Recall 0.0007
Retrieval Hit@5: 0.8190, MRR@5: 0.6856
```

Diễn giải kết quả: bộ test local có cả câu lookup đơn giản, câu hỏi danh sách và một số câu mixed intent cần kết hợp nhiều loại thông tin. Vì vậy điểm không tuyệt đối và phản ánh rõ hơn hạn chế của hệ thống rule-based khi gặp câu hỏi tổng hợp.

## 11. Reset pipeline

Linux:

```bash
chmod +x reset_pipeline.sh
./reset_pipeline.sh
```

Sau đó build lại:

```bash
venv/bin/python run_pipeline.py
```

Windows PowerShell:

```powershell
Remove-Item data\raw\* -Recurse -Force
Remove-Item data\processed\documents\* -Recurse -Force
Remove-Item data\processed\chunks\* -Recurse -Force
Remove-Item data\processed\metadata\* -Recurse -Force
Remove-Item vector_store\* -Recurse -Force
python run_pipeline.py
```

## 12. Cấu hình chính

File cấu hình: `config.py`

Model embedding:

```python
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
```

Model generation mặc định:

```python
GENERATION_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
```

Một số tham số quan trọng:

```python
CHUNK_SIZE = 900
CHUNK_OVERLAP = 180
TOP_K = 5
SEARCH_CANDIDATES = 12
CONTEXT_TOP_K = 4
GENERATION_MAX_INPUT_TOKENS = 1536
GENERATION_MAX_NEW_TOKENS = 96
```

Nếu máy yếu, có thể giảm:

```python
TOP_K = 3
CONTEXT_TOP_K = 3
GENERATION_MAX_INPUT_TOKENS = 1024
GENERATION_MAX_NEW_TOKENS = 64
```
