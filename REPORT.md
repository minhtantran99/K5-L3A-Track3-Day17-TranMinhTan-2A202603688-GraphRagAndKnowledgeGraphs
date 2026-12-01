# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Trần Minh Tân · **MSSV:** 2A202603688 · **Provider / model:** `LLM_PROVIDER=openai` (Gemini OpenAI-compatible), `MODEL_STRONG=gemini-3.5-flash-lite`, `MODEL_FAST=gemini-3.5-flash-lite` *(lưu ý: bước `enrich` của wiki chạy trên Groq `openai/gpt-oss-20b`, và `graph_build` chạy trên Groq `openai/gpt-oss-120b` 72 trang đầu + `qwen/qwen3.8-27b` 38 trang cuối; toàn bộ `compile_wiki` và 6 hệ thống × 25 câu trong `benchmark` chạy thống nhất trên `gemini-3.5-flash-lite`)*.

## 0. Đọc repo (mục 0.1)

1. **Công bằng benchmark & cộng token đa luồng (`kb/llm.py`):** Mọi hệ thống đều gọi chung hàm `llm.chat()` với cùng model theo tầng (`strong`/`fast`), cùng `max_tokens` (nâng tối thiểu lên `THINKING_FLOOR` nếu cần cho thinking model), cùng `ANSWER_SYSTEM` trong `flat_rag.generate()`, và cache theo MD5 của `(provider:model, system, prompt, max_tokens)` kèm replay latency gốc (`sec`). Trong `llm.imap()`, mỗi worker chạy trong một `ThreadPoolExecutor` dùng `threading.local()` (`reset_usage()` đầu và cuối task) rồi gộp an toàn qua `_lock` vào `parent` `Usage` (`_merge(parent, child)`), nên token của các thread song song không bị lẫn hay mất.
2. **Metadata trong `kb/crawl.py`:** Mỗi trang trong `data/raw/*.md` có front-matter gồm `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`, kèm `slug` (từ tên file) và `markdown`. `prev`/`next` và `links` dùng cho tool `follow_links` ở Part 3 (`agentic_rag.py`) và cạnh `NEXT`, `LINKS_TO` ở Part 5 (`graph_build.py`); `symbols` dùng để tạo node `Symbol`/`Object` và cạnh `MENTIONS`, `MEMBER_OF` ở Part 5.
3. **Các loại câu hỏi trong `data/questions.json`:** Có 6 loại trên 25 câu: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1). Dự đoán ban đầu: flat RAG dễ thua ở `multi_hop`, `cross_component` và `conflict` vì top-6 chunk BM25 chỉ lấy một lần dễ bỏ sót trang thứ hai hoặc nghiêng về một phía mâu thuẫn.

## 1. Khám phá corpus

Tổng cộng **110 trang**, phân bố theo `section`:

| Section | Số trang | Section | Số trang |
|---|---:|---|---:|
| `timeline-js` | 24 | `best-practices` | 7 |
| `timeline-react` | 21 | `integrations` | 6 |
| `examples` | 13 | `about` | 5 |
| `features` | 12 | `graph-nexus` | 3 |
| `installing` | 10 | `site` | 1 |
| `basics` | 8 | | |

- **Trang dài nhất / ngắn nhất:** `graph-nexus-timeline-js-api` (41.246 ký tự) / `examples-teammessages` (105 ký tự).
- **Số cặp gần trùng (Jaccard shingle 5 từ ≥ 0,5 khác section):** **16 cặp** (đều giữa `timeline-react-*` và `timeline-js-*`, ví dụ `graph-nexus-timeline-react-accessibility` ↔ `graph-nexus-timeline-js-accessibility`).
- **Top symbol (xuất hiện ở nhiều trang nhất):** `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.expand` / `Chart.options` / `Chart.setProperties` / `Chart.merge` / `Graph.neighbours` (6).
- **Nhận xét:** Có 16 cặp trang React/JS gần như trùng lặp nội dung nên top-k chunk BM25 dễ bị chiếm chỗ bởi 2 phiên bản giống nhau. Ngoài ra thông tin tương tác giữa các tính năng (ví dụ 3D view + map mode, self links + centrality, beta + production) nằm rải ở nhiều trang khác nhau, và có mâu thuẫn giữa trang tính năng (`pdf-export`) với trang bảo mật/thư viện bên thứ ba.

## 2. Chunking, BM25, flat RAG

So sánh đưa đủ trang gold vào top-6 trên 23 câu có gold (`fixed`: **19/23**, `heading`: **20/23**; mẫu 8 câu):

| Câu hỏi | Gold page | `fixed` top-6 đủ gold? | `heading` top-6 đủ gold? |
|---|---|---|---|
| `q01` (WebGL support) | `graph-nexus-integrations-webgl` | Có (1/1) | Có (1/1) |
| `q04` (combo arrangement) | `...-combos`, `...-layout-basics` | Có (2/2) | Có (2/2) |
| `q06` (self links + centrality) | `...-self-links`, `...-graph-centrality` | Có (2/2) | Có (2/2) |
| `q09` (combos in map mode) | `...-map-mode`, `...-combos` | Thiếu (`...-combos`, 1/2) | Thiếu (`...-combos`, 1/2) |
| `q10` (3D view + map mode) | `...-3d-view`, `...-map-mode` | Thiếu (`...-map-mode`, 1/2) | Thiếu (`...-map-mode`, 1/2) |
| `q11` (PDF dependency) | `...-pdf-export`, `...-security`, `...-third-party-libraries` | Thiếu (`...-pdf-export`, 2/3) | **Có (3/3)** |
| `q14` (Timeline 2.0 React vs JS) | `...-react-migration`, `...-js-migration` | Có (2/2) | Có (2/2) |
| `q23` (combo perf + arrangement) | `...-performance`, `...-combos`, `...-layout-basics` | Có (3/3) | Có (3/3) |

**Vai trò breadcrumb và tokenizer:** `heading_chunks` giữ nguyên khối code fence và gắn breadcrumb `Title > H2 > H3` đầu mỗi chunk, nên một mục con ngắn (ví dụ `## Dependencies` trong `PDF Export`, vốn chỉ có vài chữ) vẫn mang đủ từ khóa `"PDF Export"` để BM25 tìm trúng (giúp `q11` đạt 3/3 thay vì 2/3 như `fixed`). Hàm `tokenize()` tách tên chấm và `camelCase` (`GraphNexus.webGLSupport` → `graphnexus`, `webglsupport`, `web`, `gl`, `support`), giúp khớp cả khi câu hỏi viết tách chữ tự nhiên lẫn tên API chính xác.

## 3. Agentic loop

Trace thực tế trên `agentic_rag.answer()`:

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---:|---|---|
| `q01` (dừng ngay bước 1) | 1 | `answer()` | `judge` xác nhận ngữ cảnh BM25 ban đầu đã đủ (`sufficient=True`) |
| `q07` (lấy thêm trang) | 2 | `open_page(graph-nexus-features-graph-centrality)` → `answer()` | Mở cả trang centrality bổ sung được phần `betweenness`, rồi đủ ngữ cảnh (`sufficient=True`) |
| `q24` (unanswerable) | 3 | `search(commercial license cost pricing developer seat)` → `search(pricing license cost commercial)` → `search(license)` | Bị kẹt (`added=[]` ở bước 3), `sufficient=False` |
| `q25` (unanswerable) | 2 | `search(Svelte installation)` → `search(Svelte)` | Bị kẹt (`added=[]` ở bước 2), `sufficient=False` |

*(Ghi chú: trong bộ 25 câu với `gemini-3.5-flash-lite`, vòng lặp agentic chỉ dùng `search` và `open_page`, chưa gọi `follow_links`.)* Trung bình `agentic` gọi **2,2 lượt LLM/câu** (`1.974` in / `105` out tokens, latency `14,55s`) so với `flat` chỉ **1,0 lượt** (`1.051` in / `65` out tokens, latency `4,00s`) — tốn gấp ~1,9× lượng token đầu vào và ~3,6× độ trễ.

## 4. Compiled wiki

- **Dòng `CONFLICT:` tìm được trong `data/wiki/_lint.md` (mục `export`, trích nguyên văn):**
  > `CONFLICT: One source states that PDF export is built into Nexus with no extra dependencies needed [graph-nexus-features-pdf-export], while another installation guide notes that Nexus includes extra dependencies for PDF export [graph-nexus-installing-using-graph-nexus-with-plain-javascript]. Additionally, a third-party libraries page mentions that PDF export uses PDFKit and can use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries].`
- **Kiểm chứng trên trang gốc:** Chính xác hoàn toàn: `data/raw/graph-nexus-features-pdf-export.md` ghi `"None. The PDF writer is built into Nexus, so there is nothing extra to install..."`, trong khi `graph-nexus-integrations-third-party-libraries.md` ghi `"PDF export uses PDFKit and can also use SVG-to-PDFKit"` (và `graph-nexus-about-security.md` cũng ghi tương tự). Toàn bộ `_lint.md` phát hiện **12 dòng `CONFLICT:`** trên 22 chủ đề.
- **Chi phí index wiki (`out/index_costs.json`):** phần `compile` ghi nhận **22 lời gọi**, **69.013** token vào / **19.535** token ra, `137,2s`, `$0.0695` (cộng với bước `enrich` 110 trang chạy trước đó trên Groq `gpt-oss-20b`).

## 5. Knowledge graph

Tổng cộng **1.074 node** và **3.580 cạnh** (`out/graph.json`):

| Loại node | Số lượng | Loại quan hệ | Số lượng | Lớp |
|---|---:|---|---:|---|
| `Symbol` | 266 | `MENTIONS` | 434 | `deterministic` |
| `Feature` | 178 | `LINKS_TO` | 347 | `deterministic` |
| `Option` | 157 | `MEMBER_OF` | 256 | `deterministic` |
| `Page` | 110 | `IN_SECTION` | 110 | `deterministic` |
| `Value` | 109 | `NEXT` | 95 | `deterministic` |
| `Method` | 89 | `REQUIRES` | 197 | `llm` |
| `Component` | 51 | `CONFIGURED_BY` | 193 | `llm` |
| `Library` | 44 | `PART_OF` | 159 | `llm` |
| `Event` | 29 | `DEFAULT_IS` | 81 | `llm` |
| `Mode` | 19 | `ALTERNATIVE_TO` | 48 | `llm` |
| `Section` | 11 | `INCOMPATIBLE_WITH` | 47 | `llm` |
| `Object` | 11 | `IGNORES` | 30 | `llm` |
| | | `REPLACED_BY` | 13 | `llm` |
| | | `MENTIONED_IN` | 1.052 | `derived` |
| | | `RELATED` | 518 | `derived` |

- **Tỉ lệ triple bị loại (tính trên 780 triple thô cached):** sai ontology (`relation` ngoài `RELATIONS`): **0,1%** (1/780); sai `evidence` (`evidence_ok` False): **0,9%** (7/780). Có **768** triple hợp lệ được đưa vào `out/triples.jsonl`.
- **3 triple hữu ích nhất:**
  1. `3D view -[INCOMPATIBLE_WITH]-> map mode` `[graph-nexus-features-3d-view]`
  2. `bind() -[REPLACED_BY]-> on()` `[graph-nexus-basics-events-basics]`
  3. `Alpha -[INCOMPATIBLE_WITH]-> production environment` `[graph-nexus-about-alpha-beta-features]`
- **1 triple sai lọt bộ lọc:** `deprecated item -[IGNORES]-> new features` `[graph-nexus-about-deprecation-process]` (evidence: `"we intend to end support for it in future"`). Triple này lọt qua vì `IGNORES` thuộc ontology và câu trích dẫn có thật trên trang, nhưng ngữ nghĩa bị suy diễn sai (hết hỗ trợ ≠ bỏ qua tính năng mới).

## 6. GraphRAG

- **`q11` (mâu thuẫn PDF):**
  - `flat` top-6 đưa vào: `third-party-libraries`, `about-security`, `basics-architecture`, `graph-nexus`, `chart-export`, `pdf-export` (có đủ 3 trang gold → recall 100%, nhưng vẫn chỉ chọn 1 phía nên điểm 0,5).
  - `graph` seeds: `ent:pdf export`, `ent:require`, `ent:export`, `ent:nexus`, `page:...-third-party-libraries`, `page:...-about-security`, `page:...-basics-architecture`. Subgraph mở rộng đạt **234 node, 455 cạnh**; 6 trang giữ lại trong `textualize`: `about-security`, `basics-architecture`, `installing-importing-graph-nexus`, `installing-upgrading`, `integrations-third-party-libraries`, `timeline-js-getting-started` → **thiếu `graph-nexus-features-pdf-export`** (recall 67%, điểm 0,5) vì `pdf-export` bị đẩy khỏi top-6 khi xếp hạng theo số fact chạm tới.
- **Bỏ hub cut-off (`HUB_DEGREE = 40`):** Subgraph của `q11` phình từ **234 node / 455 cạnh** lên **361 node / 845 cạnh** (gần gấp đôi cạnh), kéo theo hàng loạt trang không liên quan qua các hub chung như `GraphNexus` hoặc `Nexus`, làm loãng xếp hạng fact và tăng nhiễu ngữ cảnh.

## 7. Benchmark

Bảng chính từ `out/benchmark.md` (25 câu · `MODEL_STRONG=gemini-3.5-flash-lite` · `strong 0.3 / 2.5 · fast 0.1 / 0.4` USD/1M):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| `closed_book` | 34% | 0% | 12.12 | 1.0 | 41 / 83 | 0.0002 | 0 |
| `flat` | 96% | 93% | 4.00 | 1.0 | 1051 / 65 | 0.0005 | 0 |
| `agentic` | 98% | 92% | 14.55 | 2.2 | 1974 / 105 | 0.0005 | 0 |
| `wiki` | 62% | 96% | 3.58 | 1.0 | 2002 / 54 | 0.0007 | 0 |
| `graph` | 86% | 85% | 5.80 | 1.0 | 2823 / 51 | 0.0010 | 0 |
| `hybrid` | 94% | 96% | 7.26 | 1.0 | 2997 / 58 | 0.0010 | 0 |

Theo loại câu: `agentic` dẫn đầu hoặc đồng hạng nhất ở **5/6 loại** (`single_hop` 100%, `multi_hop` 100%, `cross_component` 100%, `aggregation` 100%, `unanswerable` 100%), riêng `conflict` (`q11`) thì **`wiki` thắng tuyệt đối 100%** (các hệ thống khác đều 50%).

1. **Hệ thống thắng từng loại & dẫn chứng:**
   - `aggregation` (`q07`): `agentic` đạt 100% nhờ gọi `open_page(graph-nexus-features-graph-centrality)` lấy đủ cả `betweenness`, `PageRank` và `eigencentrality`, trong khi `flat` bị thiếu ý `betweenness` (0,5).
   - `conflict` (`q11`): `wiki` đạt 1,0 vì trang `export.md` đã tổng hợp sẵn mục `## Conflicts and caveats` đặt cạnh nhau cả `pdf-export` và `third-party-libraries`, còn `flat`/`agentic`/`graph`/`hybrid` đều chọn một phía (0,5).
   - `cross_component` (`q14`): `flat`/`agentic`/`hybrid` đạt 100%, trong khi `graph` được 0% ở `q14` vì không đưa được cặp trang React/JS migration vào top-6 đoạn văn (`recall=0.0`), còn `hybrid` bù lại nhờ ghép thêm top-4 chunk BM25 (`1.0`).
2. **Recall có giải thích được accuracy không?** **Không hoàn toàn.** `wiki` có gold-page recall cao nhất (**96%**), nhưng accuracy chỉ đạt **62%** — vì khi tóm tắt thành `page_notes` rồi gộp bài wiki, nhiều chi tiết API cụ thể bị rơi mất (ví dụ `q04` recall 100% vẫn trả lời `"The documentation does not cover this."` vì bài `combos.md` không giữ lại cặp mặc định `lens`/`grid`). Tương tự `flat` ở `q07` và `q11` đều có recall 100% nhưng chỉ đạt 0,5 điểm do sót một ý hoặc không nêu mâu thuẫn.
3. **Điểm hoà vốn:** `flat` chỉ tốn `$0.0005`/câu (`1.051` in / `65` out), rẻ hơn cả `wiki` (`$0.0007`/câu, `2.002` in) và `graph`/`hybrid` (`$0.0010`/câu, `2.823`–`2.997` in). Vì chi phí mỗi câu hỏi của `wiki` và `graph` **cao hơn** `flat` (gửi nhiều token đầu vào hơn ~2–2,7×), nên **không bao giờ có điểm hoà vốn** về mặt tiền token trên corpus này (chưa kể chi phí index ban đầu `$0.0695` cho wiki compile và `$0.0344` cho phần graph được ghi nhận).
4. **Kiểm tra tay 5 câu với judge (`flat q07`, `flat q11`, `wiki q04`, `wiki q11`, `graph q14`):** Đồng ý **5/5** với judge (đều khớp chính xác rubric: sót `betweenness` ở `flat q07` → 0,5; chọn một phía ở `flat q11` → 0,5; abstention sai ở `wiki q04` và `graph q14` → 0,0; chỉ rõ mâu thuẫn ở `wiki q11` → 1,0). Tuy nhiên cần lưu ý thiên lệch khi judge và generator cùng model (`gemini-3.5-flash-lite`): model có xu hướng ưa chuộng cấu trúc/diễn đạt của chính mình và dễ ưu tiên câu trả lời dài hơn (Zheng et al. 2023; Panickssery et al. 2024).
5. **Bootstrap 95% CI (1.000 lần lấy mẫu lại 25 câu):**
   - `agentic` − `flat`: `[0,0%, 6,0%]` (chứa 0 → chưa đủ bằng chứng thống kê `agentic` hơn `flat`).
   - `flat` − `wiki`: `[+16,0%, +54,0%]` (không chứa 0 → `flat` hơn `wiki` rõ rệt).
   - `flat` − `graph`: `[+2,0%, +22,0%]` (không chứa 0 → `flat` hơn `graph` trên tổng thể 25 câu).
   - `hybrid` − `graph`: `[0,0%, +20,0%]` (chạm 0 → `hybrid` cải thiện nhưng sát ranh giới ý nghĩa).

**Giới hạn kết quả:** Cỡ mẫu nhỏ (25 câu, đặc biệt nhóm `conflict` chỉ có 1 câu), chạy 1 lần mỗi hệ thống, judge dùng cùng model với generator, phần `enrich` và `graph_build` dùng mô hình khác trước khi chốt `gemini-3.5-flash-lite` cho toàn bộ `compile_wiki` và `benchmark`, và đơn giá `PRICE_*` trong `.env` là mức ước lượng tham khảo.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` RAG (BM25 + `heading_chunks` có breadcrumb) làm mặc định, nâng lên `agentic` cho câu hỏi khó hoặc nhiều phần**, vì trên bộ tài liệu 110 trang này `flat` đạt **96%** accuracy với chi phí thấp nhất (`$0.0005`/câu, `4,0s`), không tốn chi phí index LLM và vượt xa `wiki` (`62%`) lẫn `graph` (`86%`). Chỉ nên đầu tư **compiled wiki** (kèm `_lint.md`) ở dạng công cụ QA/kiểm tra nhất quán tài liệu định kỳ — nơi nó phát hiện rất tốt các mâu thuẫn rải rác như `q11` (`100%`) — hoặc dùng **`hybrid` (`94%`)** khi câu hỏi đòi hỏi liên kết khái niệm chéo trang mà BM25 đơn lẻ bỏ sót."*
