# Vietnam Tourism RAG

Hệ thống hỏi đáp du lịch Việt Nam sử dụng Retrieval Augmented Generation.

Pipeline chính:

```text
Seed CSV
→ Crawl raw data
→ Build documents
→ Chunking
→ Metadata
→ Embedding
→ FAISS + BM25
→ Hybrid Search
→ Generate Answer
→ Streamlit App
````

---

## 1. Yêu cầu môi trường

### Linux

```bash
python3 --version
pip --version
git --version
```

### Windows

Cài:

```text
Python 3.10+
Git
VS Code
```

Kiểm tra:

```powershell
python --version
pip --version
git --version
```

---

## 2. Clone project

```bash
git clone <github-url>
cd vietnam-tourism-rag
```

---

## 3. Tạo virtual environment

### Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

### Windows PowerShell

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Nếu PowerShell bị lỗi quyền chạy script:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Sau đó chạy lại:

```powershell
.\venv\Scripts\Activate.ps1
```

### Windows CMD

```cmd
python -m venv venv
venv\Scripts\activate.bat
```

---

## 4. Cài thư viện

```bash
pip install -r requirements.txt
```

Nếu cài thêm thư viện mới:

```bash
pip install tenacity
pip freeze > requirements.txt
```

---

## 5. Cấu trúc thư mục chính

```text
vietnam-tourism-rag/
├── app.py
├── config.py
├── requirements.txt
├── run_pipeline.py
├── reset_pipeline.sh
├── README.md
│
├── data/
│   ├── seeds/
│   ├── raw/
│   ├── processed/
│   ├── train/
│   └── test/
│
├── vector_store/
│   ├── faiss.index
│   └── chunks.pkl
│
├── src/
│   ├── crawler/
│   ├── preprocessing/
│   ├── retrieval/
│   ├── generation/
│   ├── evaluation/
│   └── utils/
│
└── system_outputs/
```

---

## 6. Chuẩn bị seed CSV

Các file seed nằm trong:

```text
data/seeds/
```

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

Format mỗi file:

```csv
province,title,url
Hà Nội,Hồ Hoàn Kiếm,https://vi.wikipedia.org/wiki/H%E1%BB%93_Ho%C3%A0n_Ki%E1%BA%BFm
```

---

## 7. Chạy toàn bộ pipeline

```bash
python run_pipeline.py
```

Lệnh này sẽ chạy:

```text
1. Crawl seed CSV
2. Build documents
3. Chunking
4. Build metadata
5. Build FAISS index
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

---

## 8. Chạy từng bước riêng

### 8.1 Crawl data

```bash
python src/crawler/crawl_seed.py
```

Input:

```text
data/seeds/*.csv
```

Output:

```text
data/raw/**/*.json
```

---

### 8.2 Build documents

```bash
python src/preprocessing/build_documents.py
```

Output:

```text
data/processed/documents/**/*.json
```

---

### 8.3 Chunking

```bash
python src/preprocessing/chunking.py
```

Output:

```text
data/processed/chunks/**/*.json
```

---

### 8.4 Build metadata

```bash
python src/preprocessing/build_metadata.py
```

Output:

```text
data/processed/metadata/metadata.json
```

---

### 8.5 Build FAISS index

```bash
python src/retrieval/build_faiss.py
```

Output:

```text
vector_store/faiss.index
vector_store/chunks.pkl
```

---

## 9. Test retrieval

```bash
python src/retrieval/hybrid_search.py
```

Ví dụ nhập:

```text
Hồ Hoàn Kiếm ở đâu?
```

Thoát:

```text
exit
```

---

## 10. Test generation

```bash
python src/generation/generate_answer.py
```

Ví dụ nhập:

```text
Hồ Hoàn Kiếm ở đâu?
```

Thoát:

```text
exit
```

---

## 11. Chạy Streamlit app

### Linux

```bash
streamlit run app.py
```

### Windows

```powershell
streamlit run app.py
```

Sau khi chạy, mở trình duyệt tại:

```text
http://localhost:8501
```

---

## 12. Tạo test data

File câu hỏi test:

```text
data/test/questions.txt
```

Ví dụ:

```text
Hồ Hoàn Kiếm ở đâu?
Vịnh Hạ Long thuộc tỉnh nào?
```

File đáp án chuẩn:

```text
data/test/reference_answers.txt
```

Ví dụ:

```text
Hà Nội
Quảng Ninh
```

Mỗi dòng trong `questions.txt` tương ứng với một dòng trong `reference_answers.txt`.

Nếu có nhiều đáp án đúng, dùng dấu `;`:

```text
Hà Nội;Thành phố Hà Nội
```

---

## 13. Sinh system output

```bash
python src/generation/generate_submission.py
```

Output:

```text
system_outputs/system_output_1.txt
```

---

## 14. Đánh giá kết quả

```bash
python src/evaluation/evaluate.py
```

Metric gồm:

```text
Exact Match
F1
Recall
```

---

## 15. Reset toàn bộ dữ liệu pipeline

### Linux

Cho quyền chạy lần đầu:

```bash
chmod +x reset_pipeline.sh
```

Chạy reset:

```bash
./reset_pipeline.sh
```

Ý nghĩa:

```text
Xóa:
- data/raw/
- data/processed/documents/
- data/processed/chunks/
- data/processed/metadata/
- vector_store/
```

Sau đó build lại:

```bash
python run_pipeline.py
```

### Windows PowerShell

Nếu dùng Windows, có thể xóa thủ công:

```powershell
Remove-Item data\raw\* -Recurse -Force
Remove-Item data\processed\documents\* -Recurse -Force
Remove-Item data\processed\chunks\* -Recurse -Force
Remove-Item data\processed\metadata\* -Recurse -Force
Remove-Item vector_store\* -Recurse -Force
```

Sau đó chạy lại:

```powershell
python run_pipeline.py
```

---

## 16. Cấu hình model

File cấu hình:

```text
config.py
```

Model embedding:

```python
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
```

Model generation:

```python
GENERATION_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
```

Nếu máy yếu, dùng model nhẹ hơn:

```python
GENERATION_MODEL_NAME = "google/flan-t5-base"
```

Nếu máy khỏe hơn:

```python
GENERATION_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
```

---

## 17. Lưu ý khi model trả lời chậm

Nếu dùng model lớn như:

```text
Qwen/Qwen2.5-3B-Instruct
```

trên CPU thì có thể rất chậm.

Cách tăng tốc:

```python
TOP_K = 2
```

và giảm:

```python
max_new_tokens=32
```

trong:

```text
src/generation/generate_answer.py
```

---

## 18. Git workflow

Add file:

```bash
git add .
```

Commit:

```bash
git commit -m "Update project"
```

Push:

```bash
git push
```

---

## 19. Các lệnh hay dùng

Chạy pipeline:

```bash
python run_pipeline.py
```

Test retrieval:

```bash
python src/retrieval/hybrid_search.py
```

Test generation:

```bash
python src/generation/generate_answer.py
```

Sinh output:

```bash
python src/generation/generate_submission.py
```

Evaluate:

```bash
python src/evaluation/evaluate.py
```

Chạy app:

```bash
streamlit run app.py
```

