# Báo cáo Assignment 2: Hệ thống hỏi đáp RAG end-to-end cho du lịch Việt Nam

**Thành viên nhóm**

| Họ tên | Mã sinh viên |
| --- | --- |
| Hoàng Sỹ Toàn | 23020426 |
| Nguyễn Khánh Tùng | 23020434 |

## Tóm tắt

Báo cáo này trình bày một hệ thống hỏi đáp factual question answering theo hướng retrieval-augmented generation (RAG) cho miền du lịch Việt Nam. Hệ thống xây dựng kho tri thức từ các trang du lịch công khai, chuyển tài liệu thô thành văn bản đã làm sạch và chia nhỏ, truy xuất bằng BM25 và tùy chọn FAISS semantic retrieval, sau đó sinh câu trả lời ngắn bằng bộ đọc extractive. Nhóm tạo 30 cặp câu hỏi-trả lời cho tập train, 105 cặp cho tập test và 10 câu được gán nhãn bởi hai annotator để tính inter-annotator agreement. Trên tập test local do nhóm xây dựng, hệ thống BM25 + extractive đạt Exact Match 0.9524, F1 0.9643 và Recall 0.9767. Biến thể Hybrid BM25 + FAISS có Exact Match thấp hơn nhưng vẫn giữ được mức token overlap cao, còn baseline closed-book gần như không trả lời được. Kết quả cho thấy truy xuất tài liệu là thành phần quan trọng đối với QA factual theo miền dữ liệu riêng.

## 1. Bài toán, miền dữ liệu và mức độ đáp ứng yêu cầu

Đề bài yêu cầu xây dựng một hệ thống RAG cho factual QA. Với một câu hỏi đầu vào, hệ thống cần truy xuất các tài liệu liên quan và dùng các tài liệu đó để sinh câu trả lời. Ngoài hệ thống chạy được, đề còn yêu cầu dữ liệu tự tạo, file train/test đúng định dạng, đánh giá chất lượng gán nhãn bằng IAA, ít nhất hai biến thể mô hình hoặc baseline, file output hệ thống, repository GitHub, file đóng góp thành viên và báo cáo mô tả đầy đủ quá trình phát triển.

Trong bài làm này, nhóm xây dựng hệ thống trên miền dữ liệu du lịch Việt Nam, tập trung vào các tỉnh/thành miền Bắc như Hà Nội, Quảng Ninh, Ninh Bình, Hà Giang, Cao Bằng, Lào Cai và Hải Phòng. Hệ thống trả lời các câu hỏi factual về tỉnh/thành, điểm du lịch, năm công nhận, độ cao, sông, món ăn, nguyên liệu, lễ hội, di tích lịch sử, khách sạn và lịch trình. Đây là miền phù hợp để minh họa RAG vì nhiều câu hỏi cần thông tin từ kho tri thức cụ thể, đồng thời đáp án thường đủ ngắn để đánh giá bằng EM, F1 và Recall.

Mức độ đáp ứng yêu cầu chính:

| Yêu cầu của đề | Cách đáp ứng trong bài làm |
| --- | --- |
| Chuẩn bị raw data | Dữ liệu công khai được định nghĩa qua seed CSV trong `data/seeds/` và crawl vào `data/raw/` |
| Tiền xử lý dữ liệu | Làm sạch, chuẩn hóa metadata, chia chunk |
| Dữ liệu train | `data/train/questions.txt`, `data/train/reference_answers.txt` với 30 QA pairs |
| Dữ liệu test | `data/test/questions.txt`, `data/test/reference_answers.txt` với 105 QA pairs |
| Đánh giá chất lượng annotation | 10 câu double annotation trong `data/annotation/`, tính IAA |
| Hệ thống RAG | BM25 retrieval, tùy chọn FAISS semantic retrieval, extractive answer reader |
| Ít nhất hai biến thể/baseline | BM25 + extractive, Hybrid + extractive, Closed-book baseline |
| Kết quả hệ thống | `system_outputs/system_output_1.txt`, `system_output_2.txt`, `system_output_3.txt` |
| Đánh giá | EM, F1, Recall, Hit@5, MRR@5, phân tích theo loại câu hỏi |

Mục tiêu của hệ thống không phải là chatbot du lịch trả lời dài, mà là hệ thống factual QA đo được bằng metric của đề. Vì vậy câu trả lời được thiết kế ngắn gọn. Điều này phù hợp với lưu ý trong đề rằng các metric token-based như EM/F1/Recall thường thưởng cho câu trả lời súc tích và đúng trọng tâm.

## 2. Tạo dữ liệu

### 2.1 Biên soạn kho tri thức

Kho tri thức được tạo từ các nguồn web công khai liên quan đến du lịch Việt Nam. Nhóm tạo các file seed CSV theo từng nhóm dữ liệu:

- `data/seeds/provinces_north.csv`
- `data/seeds/attractions_north.csv`
- `data/seeds/cuisine_north.csv`
- `data/seeds/culture_festivals_north.csv`
- `data/seeds/historical_sites_north.csv`
- `data/seeds/accommodations_north.csv`
- `data/seeds/travel_guides_north.csv`

Mỗi dòng seed lưu các thông tin như tên thực thể, tỉnh/thành, category và URL nguồn; vì vậy các URL nguồn cụ thể có thể được kiểm tra trực tiếp trong `data/seeds/`. Tài liệu được chọn để bao phủ cả câu hỏi factual ngắn và câu hỏi du lịch dạng liệt kê. Ví dụ, nhóm attraction gồm Hồ Hoàn Kiếm, Vịnh Hạ Long, Fansipan, Thác Bản Giốc, Tràng An, Cát Bà, Mã Pì Lèng và Chợ Bắc Hà. Nhóm cuisine gồm món ăn và nguyên liệu. Nhóm travel guide giúp trả lời các câu như "Gợi ý lịch trình du lịch ở Quảng Ninh".

Tiêu chí chọn tài liệu:

1. Nguồn phải công khai.
2. Nội dung có thông tin factual có thể dùng để tạo câu hỏi-trả lời.
3. Tài liệu thuộc một tỉnh/thành hoặc một category trong miền du lịch đã chọn.
4. Nội dung đủ sạch để tự động trích xuất văn bản và metadata.

Các tài liệu trùng lặp, quá ngắn hoặc không gắn rõ với miền dữ liệu được loại bỏ trong quá trình xử lý. Các URL lỗi được ghi log để kiểm tra sau mà không làm hỏng toàn bộ pipeline.

### 2.2 Trích xuất dữ liệu thô và tiền xử lý

Script `src/crawler/crawl_seed.py` đọc các file seed CSV, tải hoặc đọc nội dung trang, trích xuất văn bản hữu ích và lưu JSON thô vào `data/raw/`. Sau đó pipeline tiền xử lý chuyển tài liệu thô thành tài liệu chuẩn hóa và chunks.

Các bước chính:

| Bước | File chính |
| --- | --- |
| Crawl seed URLs | `src/crawler/crawl_seed.py` |
| Tạo cleaned documents | `src/preprocessing/build_documents.py` |
| Chia tài liệu thành chunks | `src/preprocessing/chunking.py` |
| Lưu/đọc dữ liệu | `src/utils/io.py` |
| Chuẩn hóa text | `src/utils/text.py` |

Chuẩn hóa text đặc biệt quan trọng với tiếng Việt vì cùng một thực thể có thể xuất hiện với dấu câu, khoảng trắng hoặc biến thể viết khác nhau. Mỗi chunk vẫn giữ metadata như title, province, category, URL và doc_id để hỗ trợ truy xuất và sinh câu trả lời.

Quy mô dữ liệu local:

| Thành phần | Số lượng |
| --- | ---: |
| Raw documents | 318 |
| Processed documents | 316 |
| Chunks | 6203 |
| Training QA pairs | 30 |
| Testing QA pairs | 105 |
| Double-annotated QA pairs | 10 |

### 2.3 Gán nhãn câu hỏi-trả lời

Dữ liệu QA được gán nhãn thủ công từ kho tài liệu đã biên soạn. Mỗi câu hỏi nằm trên một dòng trong `questions.txt`, và đáp án tham chiếu tương ứng nằm cùng số dòng trong `reference_answers.txt`. Nếu có nhiều đáp án hợp lệ, các đáp án được phân tách bằng dấu chấm phẩy theo yêu cầu của đề.

Tập train gồm 30 câu, dùng để phát triển hệ thống, kiểm tra kiểu trả lời và làm ví dụ phát triển cho các rule extractive. Bài làm không fine-tune một mô hình neural QA riêng vì kích thước dữ liệu train nhỏ; thay vào đó tập train được dùng để thiết kế answer format và kiểm thử pipeline. Tập test gồm 105 câu, được thiết kế để đa dạng hơn tập ban đầu và không chỉ gồm câu hỏi "thuộc tỉnh nào". Phân phối tập test:

| Loại câu hỏi | Số câu |
| --- | ---: |
| Province lookup | 16 |
| City lookup | 10 |
| Attraction list | 13 |
| Cuisine list | 14 |
| Travel guide list | 11 |
| Accommodation list | 9 |
| Festival list | 9 |
| Historical site list | 8 |
| Alias/nickname | 3 |
| Date lookup | 3 |
| Numeric lookup | 2 |
| River lookup | 2 |
| Ingredient lookup | 2 |
| Location lookup | 1 |
| Other/mixed intent | 2 |

Việc chọn 105 câu test giúp kết quả ổn định hơn so với tập rất nhỏ, nhưng vẫn đủ khả thi để kiểm tra thủ công. Các câu hỏi dạng danh sách như đặc sản, địa điểm, lễ hội, khách sạn và lịch trình được thêm vào để gần với tình huống hỏi đáp du lịch thực tế hơn. Tập test cũng có một số câu tổng hợp/mixed intent, ví dụ yêu cầu kết hợp điểm tham quan với món ăn hoặc so sánh hai địa danh, để phản ánh hạn chế của hệ thống rule-based thay vì chỉ đo các câu lookup đơn giản.

### 2.4 Annotation interface và kiểm soát chất lượng

Annotation interface là file text đơn giản, đúng với định dạng yêu cầu nộp bài. Cách này giúp dễ kiểm tra line alignment giữa question và reference. Chất lượng dữ liệu được kiểm soát bằng các bước:

1. Kiểm tra số dòng của questions và reference_answers.
2. Thêm nhiều reference answer cho câu hỏi có nhiều cách trả lời đúng.
3. Chạy evaluation sau mỗi lần chỉnh dữ liệu.
4. Double-annotate 10 câu để tính inter-annotator agreement.

Kết quả IAA:

| Metric | Giá trị |
| --- | ---: |
| Items | 10 |
| Exact-match agreement | 1.0000 |
| Average F1 agreement | 1.0000 |

Kết quả này cho thấy các câu hỏi factual trong tập double annotation có đáp án rõ ràng và nhất quán giữa hai annotator.

## 3. Chi tiết mô hình

### 3.1 Kiến trúc tổng quan

Pipeline hệ thống gồm:

1. Nhận câu hỏi tiếng Việt.
2. Chuẩn hóa query.
3. Truy xuất candidate chunks.
4. Rerank hoặc chọn evidence phù hợp.
5. Sinh câu trả lời ngắn.
6. Ghi một đáp án trên mỗi dòng vào file output.

Trong kiến trúc này, phần "document reader" được triển khai bằng extractive reader thay vì một LLM sinh văn bản dài. Đây vẫn là một thành phần đọc tài liệu: nó nhận evidence đã truy xuất và trích xuất/chuẩn hóa đáp án ngắn từ metadata hoặc nội dung chunk. Code cũng có đường dùng Hugging Face generation model, nhưng kết quả nộp ưu tiên extractive reader vì ổn định hơn trên máy local và phù hợp với metric EM/F1.

Các file triển khai chính:

| Thành phần | File |
| --- | --- |
| BM25 retrieval | `src/retrieval/bm25_retriever.py` |
| Hybrid retrieval | `src/retrieval/hybrid_search.py` |
| FAISS index | `src/retrieval/build_faiss.py` |
| Answer generation | `src/generation/generate_answer.py`, `src/generation/extractive_fallback.py` |
| Experiment runner | `src/evaluation/run_experiments.py` |
| Evaluation | `src/evaluation/evaluate.py`, `evaluate_retrieval.py`, `analyze_by_question_type.py` |
| Demo app | `app.py` |

### 3.2 Biến thể 1: BM25 + extractive answering

Biến thể tốt nhất dùng BM25 keyword retrieval và bộ trả lời extractive. BM25 phù hợp vì nhiều câu hỏi có dấu hiệu lexical rõ ràng như tên địa danh, tên món ăn, tỉnh/thành hoặc từ khóa category như "đặc sản", "lễ hội", "khách sạn", "lịch trình".

Bộ answer reader dùng các chiến lược:

- Metadata lookup cho câu hỏi tỉnh/thành/vị trí.
- Regex và text matching cho năm, độ cao, sông, biệt danh và nguyên liệu.
- Category-based list extraction cho điểm du lịch, đặc sản, lễ hội, di tích, lưu trú và travel guide.
- Fallback trích xuất từ snippet khi không có rule trực tiếp.

Biến thể này ổn định và nhanh trên máy local vì không cần GPU hoặc embedding dense khi inference. Đây là lý do `system_output_1.txt` được chọn làm output chính.

Điểm cần lưu ý là hệ thống không ghi nhớ đáp án trong code theo từng câu hỏi test. Các rule được thiết kế theo loại câu hỏi và metadata trong corpus, ví dụ lookup tỉnh/thành, trích năm, trích độ cao, hoặc liệt kê các thực thể theo category. Vì vậy khi thay câu hỏi bằng một entity khác cùng cấu trúc và entity đó có trong corpus, hệ thống vẫn có thể trả lời theo cùng cơ chế.

### 3.3 Biến thể 2: Hybrid BM25 + FAISS + extractive

Biến thể thứ hai kết hợp BM25 với semantic retrieval. Embedding model sử dụng:

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

Chunks và queries được encode thành vector, sau đó tìm kiếm bằng FAISS. Kết quả BM25 và semantic retrieval được gộp bằng reciprocal-rank-style scoring và rerank bằng query-match features.

Biến thể này được thử vì dense retrieval có thể hữu ích khi người dùng hỏi bằng cách diễn đạt khác với tài liệu. Tuy nhiên, trong tập test local, hybrid đôi khi chọn chunk liên quan về ngữ nghĩa nhưng không chứa trực tiếp đáp án cần trích xuất. Vì vậy EM thấp hơn BM25, dù F1 và Recall vẫn cao.

### 3.4 Biến thể 3: Closed-book baseline

Baseline này không dùng retrieval và luôn trả về "Không tìm thấy thông tin." Đây là baseline yếu có chủ đích, dùng để đo mức độ cần thiết của retrieve-and-augment. Nếu không truy xuất tài liệu, hệ thống gần như không thể trả lời câu hỏi factual theo miền riêng.

### 3.5 Lý do chọn phương pháp

BM25 được chọn vì mạnh, minh bạch, nhanh và rất phù hợp với factual QA có entity names. Hybrid FAISS được chọn để thử hướng retrieval hiện đại hơn, có khả năng xử lý paraphrase. Closed-book baseline được chọn để chứng minh lợi ích của retrieval. Ba biến thể này đáp ứng yêu cầu thử ít nhất hai phương pháp và có baseline để so sánh.

Các thư viện/mô hình sử dụng đều open-source hoặc có trên Hugging Face/PyPI: `sentence-transformers`, `transformers`, `torch`, `faiss-cpu`, `rank-bm25`, `scikit-learn`, `beautifulsoup4`, `requests`, `streamlit`.

## 4. Thiết lập đánh giá

Các metric chính:

- Exact Match: câu trả lời sau normalize có khớp hoàn toàn với một reference không.
- Token F1: overlap token giữa prediction và reference.
- Recall: tỉ lệ token reference được prediction bao phủ.

Metric retrieval:

- Hit@5: top-5 retrieved documents có ít nhất một evidence hỗ trợ reference hay không.
- MRR@5: reciprocal rank của document hỗ trợ đầu tiên.

Với câu trả lời dạng danh sách, evaluation retrieval tách các mục bằng dấu phẩy để tránh yêu cầu một chunk phải chứa toàn bộ danh sách dài. Điều này hợp lý hơn với câu hỏi như "Quảng Ninh có những đặc sản nào?".

Lệnh tái lập:

```bash
source venv/bin/activate
python -m unittest discover -s tests -v
python src/evaluation/run_experiments.py --variants bm25_extractive
python src/evaluation/evaluate.py
python src/evaluation/evaluate_retrieval.py
python src/evaluation/analyze_by_question_type.py
streamlit run app.py --server.fileWatcherType none
```

Nếu muốn chạy đủ ba biến thể:

```bash
python src/evaluation/run_experiments.py
```

Trong môi trường local không có GPU, hybrid có thể chạy chậm vì phải encode query bằng SentenceTransformer trên CPU.

Khi nộp trên test ẩn, chỉ cần thay `data/test/questions.txt` bằng file câu hỏi test ẩn, chạy script sinh output và giữ đúng định dạng một câu trả lời trên mỗi dòng. File output chính được khuyến nghị là `system_outputs/system_output_1.txt`.

## 5. Kết quả

Kết quả trên tập test local 105 câu do nhóm xây dựng:

| System | Retrieval | Answering | EM | F1 | Recall |
| --- | --- | --- | ---: | ---: | ---: |
| BM25 + extractive | BM25 | Extractive rules | 0.9524 | 0.9643 | 0.9767 |
| Hybrid + extractive | BM25 + FAISS | Extractive rules | 0.5714 | 0.9159 | 0.9305 |
| Closed-book baseline | None | No retrieval | 0.0000 | 0.0012 | 0.0007 |

Kết quả retrieval:

| Metric | Giá trị |
| --- | ---: |
| Hit@5 | 0.8190 |
| MRR@5 | 0.6856 |

Về Exact Match, BM25 + extractive trả lời đúng 100/105 câu trên tập local, trong khi closed-book đúng 0/105 câu. BM25 cũng vượt Hybrid về EM trên cùng tập test. Kết quả không tuyệt đối vì tập test có thêm các câu tổng hợp/mixed intent mà hệ thống rule-based chưa xử lý tốt. Tuy nhiên, vì đây vẫn là tập test tự tạo theo domain, kết quả nên được hiểu là kết quả phát triển local cho bộ dữ liệu hiện tại, không phải khẳng định tổng quát trên mọi test set ẩn.

Các lỗi chính xuất hiện ở câu hỏi danh sách có nhiều đáp án hợp lệ, câu hỏi cần kết hợp nhiều loại thông tin trong một câu trả lời và một số trường hợp retrieval lấy chunk liên quan nhưng không chứa đúng đáp án ngắn. Báo cáo vẫn giữ Hybrid và closed-book baseline để cho thấy so sánh có ý nghĩa giữa các thiết kế hệ thống, thay vì chỉ báo cáo một con số tốt nhất.

## 6. Phân tích

### 6.1 Phân tích theo loại câu hỏi

BM25 + extractive đạt kết quả rất tốt ở các câu lookup trực tiếp, nhưng giảm ở các câu danh sách và mixed intent. Kết quả theo nhóm:

| Nhóm câu hỏi | Số câu | EM | F1 | Recall |
| --- | ---: | ---: | ---: | ---: |
| Province lookup | 16 | 1.0000 | 1.0000 | 1.0000 |
| City lookup | 10 | 1.0000 | 1.0000 | 1.0000 |
| Attraction list | 13 | 1.0000 | 1.0000 | 1.0000 |
| Cuisine list | 14 | 0.7857 | 0.8498 | 0.9026 |
| Travel guide list | 11 | 0.9091 | 0.9362 | 0.9621 |
| Accommodation list | 9 | 1.0000 | 1.0000 | 1.0000 |
| Festival list | 9 | 1.0000 | 1.0000 | 1.0000 |
| Historical site list | 8 | 1.0000 | 1.0000 | 1.0000 |
| Các nhóm lookup nhỏ khác | 15 | 0.9333 | 0.9371 | 0.9556 |

Kết quả cao ở lookup đến từ việc thông tin quan trọng thường nằm trong title, province hoặc category. Ngược lại, câu hỏi list và mixed intent khó hơn vì có nhiều đáp án hợp lệ, thứ tự đáp án có thể khác nhau và một câu hỏi có thể cần kết hợp nhiều category như attraction + cuisine.

### 6.2 Retrieve-and-augment so với closed-book

Closed-book gần như thất bại vì không có evidence. Hai hệ thống retrieval-based có thể trả lời vì được grounding vào kho tài liệu. Điều này xác nhận giả định chính của RAG: với câu hỏi factual theo miền riêng, truy xuất tài liệu liên quan trước khi trả lời giúp cải thiện mạnh so với trả lời không dùng tài liệu.

### 6.3 Ví dụ output

| Câu hỏi | Reference | BM25 + extractive | Hybrid + extractive | Closed-book |
| --- | --- | --- | --- | --- |
| Vịnh Hạ Long được UNESCO công nhận là Di sản Thiên nhiên Thế giới vào năm nào? | 1994 | 1994 | 2000 | Không tìm thấy thông tin. |
| Fansipan cao bao nhiêu mét theo số liệu mới nhất? | 3147,3 m | 3147,3 m | Snippet dài không đúng trọng tâm | Không tìm thấy thông tin. |
| Du khách nên thử những đặc sản nào ở Hà Nội? | Danh sách món ăn Hà Nội | Danh sách overlap nhưng thiếu/thừa vài mục | Danh sách overlap nhưng khác thứ tự/mục | Không tìm thấy thông tin. |

Các ví dụ này giải thích vì sao F1/Recall vẫn khá cao nhưng EM thấp hơn. Với câu hỏi dạng danh sách, chỉ cần khác thứ tự hoặc khác vài mục là Exact Match giảm mạnh dù nội dung vẫn có overlap.

### 6.4 Hạn chế

Một số hạn chế còn lại:

1. Tập test local do nhóm tự tạo, nên điểm cao có thể chưa phản ánh khả năng tổng quát trên test ẩn.
2. Hệ thống tốt nhất dùng rule extractive, mạnh với factual QA nhưng kém linh hoạt hơn cho câu hỏi giải thích dài.
3. Hybrid retrieval nhạy với noisy chunks và có thể lấy chunk liên quan nhưng không chứa đáp án trực tiếp.
4. Câu trả lời dạng danh sách nhạy với thứ tự khi chấm Exact Match.
5. Hệ thống ưu tiên câu trả lời ngắn để phù hợp EM/F1, chưa tối ưu cho văn phong chatbot du lịch.

Hướng cải thiện gồm thêm reranker mạnh hơn, thêm citation evidence cho từng câu trả lời, mở rộng test set với câu hỏi suy luận/tổng hợp, và dùng open instruction-tuned model sau retrieval để tạo câu trả lời tự nhiên hơn.

Nếu bị đánh giá trên test ẩn có nhiều câu hỏi diễn giải dài hơn, hệ thống có thể cần thêm generation model hoặc answer synthesis sau retrieval. Tuy nhiên với yêu cầu nộp file answer ngắn, bản extractive vẫn là lựa chọn an toàn nhất cho metric token-based.

## 7. Tuân thủ model và data policy

Toàn bộ dữ liệu trong kho tri thức, tập train và tập test đến từ nguồn công khai hoặc được gán nhãn thủ công từ nguồn công khai. Hệ thống không dùng mô hình đóng như OpenAI/GPT. Biến thể semantic retrieval dùng SentenceTransformer có trên Hugging Face. Các thư viện hỗ trợ đều là open-source.

## 8. Kết luận

Bài làm đã xây dựng đầy đủ một pipeline RAG end-to-end cho hỏi đáp du lịch Việt Nam: thu thập dữ liệu, tiền xử lý, gán nhãn, retrieval, sinh câu trả lời, đánh giá và phân tích. Trên tập test local 105 câu, hệ thống BM25 + extractive đạt điểm cao nhất với EM 0.9524, F1 0.9643 và Recall 0.9767, trong khi Hybrid retrieval có token overlap cao nhưng Exact Match thấp hơn và closed-book baseline gần như bằng 0. Kết quả cho thấy với factual QA theo miền riêng, retrieve-and-augment là thành phần quyết định để hệ thống trả lời chính xác, nhưng các câu hỏi tổng hợp và câu hỏi danh sách vẫn là điểm cần cải thiện.

## Tài liệu tham khảo

- Lewis, P. et al. (2021). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
- Rajpurkar, P. et al. (2016). SQuAD: 100,000+ Questions for Machine Comprehension of Text.
- Robertson, S. and Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond.
- Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.
- Johnson, J., Douze, M., and Jegou, H. (2019). Billion-scale similarity search with GPUs.
- Hugging Face Transformers and SentenceTransformers documentation.
- FAISS, rank-bm25, BeautifulSoup, scikit-learn, PyTorch, Streamlit open-source documentation.
