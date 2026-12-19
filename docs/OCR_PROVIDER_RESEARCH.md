# OCR Provider Research & Adaptation Notes

日期：2026-12-17。范围：PaperForge-ocr 作为 `L1 RawDocument` 上游的 OCR 提供商（PaddleOCR 官方托管 API、MinerU 本地/云端 API），以及“能否直接使用这些提供商的输出”。

> 结论先行：**PaperForge-ocr 目前真正做过真实端到端验证的是 PaddleOCR 托管 API（`layoutParsingResults` / `prunedResult`）**：默认关闭 `useDocOrientationClassify` / `useDocUnwarping` / `useChartRecognition` 后，5 页数字原生论文上传—轮询—下载—归一化全程成功（约 2.1 s）；不关闭这三项时同一 PDF 连续两次在服务端 `failed`（`OCR服务请求失败，状态码 500`）。MinerU 3.x legacy `content_list.json` / `middle.json` 适配器仅有合成测试；MinerU 4.x `docvortex.middle` 归一化与云端 v4 provider 已实现并有合成测试，但本机无 MinerU 安装、无 `MINERU_API_KEY`，**尚未做真实 MinerU 产物回归**。MinerU Agent 轻量 API 只有 Markdown，**不满足 L1 IR 要求，不能直接用**。
>
> 实现状态（2026-12-17）：PaddleOCR 环境变量/重试/`Retry-After`/`pageRanges`/逐页进度/空结果检查已接入；MinerU 4.x `docvortex.middle`（要求 block 含 bbox，否则明确报错）与官方 `mineru.parser.parse(path, tier=..., ocr_mode=..., page_range=...)` 已对齐，保留 legacy CLI fallback；MinerU 云端 provider（`mineru-api`）默认走官方 4.x Tasks v1（`/v1/tasks`，创建→同源上传→轮询→下载 zip→取消，404/405 自动回退旧 v4 `/file-urls/batch`），支持 `Retry-After`、流式上传/下载、同源鉴权隔离、`data_id` 关联和 ZIP 校验；CLI `parse` 支持 `--provider-config`、`--progress` 和 `cancel_event` 取消。PaddleOCR 官方 API 无公开取消端点，取消时仅停止本地轮询。真实 API 联调测试 `tests/test_mineru_live.py` 与本地 fixture 已加入（默认 skip，需 `MINERU_API_KEY` + `PAPERFORGE_LIVE_MINERU=1`）。

---

## 1. PaperForge-ocr 到底需要 OCR 提供什么？

Provider 的唯一契约是 `OCRProvider.parse_document() -> RawDocument`（`src/paperforge_ocr/providers/base.py`），下游只消费规范化后的 L1 IR（Principles A1/A7）：

- 每个 `RawPage`：`page`、页面宽高、`rotation`、`RawBlock` 列表；
- 每个 `RawBlock`：`raw_label`（映射到 `doc_title` / `paragraph_title` / `text` / `figure_title` / `table` / `display_formula` 等）、`bbox`（归一化坐标）、`text`、`raw_order`；
- 对数字原生 PDF，`derive_document()` 会用 `PdfiumBackend` 提取 **L2 PDF 原生 span / 矢量 / 字体证据**（`evidence/document_evidence.json`），provider 文本/坐标主要作为回退与角色候选；扫描件没有 L2 文本层时，provider 的 bbox/text 就是几何与文本主来源。
- L4（角色、图表配对、阅读顺序）由 PaperForge-ocr 自己的确定性规则 + CPU arbiter 产生，不依赖 provider 的最终 Markdown。

因此一个 OCR 提供商“能直接用”的最低要求是：**能提供每页每个内容块的类型 + 文本 + 坐标**。只给 Markdown、只给整页 OCR 文本、或坐标体系与源 PDF 不一致的输出都不能直接用。

## 2. 当前仓库里已有什么（核对结果）

| 位置 | 事实 |
|---|---|
| `providers/paddleocr.py` | 已实现 PaddleOCR 官方异步托管 API：`POST /api/v2/ocr/jobs`（multipart 上传 PDF）→ 轮询 `GET /api/v2/ocr/jobs/{jobId}` → 读取 `resultUrl.jsonUrl` JSONL → `normalize_paddleocr_payload()`。默认模型 `PaddleOCR-VL-1.8`，默认在 `optionalPayload` 关闭 `useDocOrientationClassify` / `useDocUnwarping` / `useChartRecognition`（数字原生 PDF 保持源坐标；可用 provider 配置覆盖）。 |
| `providers/mineru.py` | 已实现 `content_list.json`、legacy `middle.json`、4.x `docvortex.middle` 归一化；优先尝试 MinerU Python SDK（`tier`，旧版回退 `backend`），否则回退 CLI 并支持解压输出 zip。4.x block 缺 bbox 时明确报错，不生成假坐标。 |
| `providers/mineru_api.py` | 已实现 MinerU 云端精准 API v4 provider（`mineru-api` / `mineru-cloud`）：批量上传、轮询、下载 zip、路径穿越防护、复用 MinerU normalizer；需要 `MINERU_API_KEY`。 |
| `providers/preparsed.py` | 离线导入 raw JSON/JSONL；不是 OCR 厂商。 |
| `tests/test_providers.py` | PaddleOCR/Preparsed 使用 6 篇真实 `ocr_payload.json` fixtures（若本地 fixtures 存在）；验证了 PaddleOCR 归一化的 raw_hash 确定性。 |
| `tests/test_mineru_provider.py`、`tests/test_mineru_v4_api.py` | 使用合成 `content_list` / legacy `middle` / `docvortex.middle` 与假 HTTP 会话；尚无真实 MinerU 输出或云端 zip fixture。 |
| `build/promo_cache/*_bundle/raw/raw_meta.json` | 现有演示 bundle 的 provider 均为 `paddleocr` / `PaddleOCR-VL-1.6`。 |
| `cli.py` | `paperforge-ocr parse` 支持 `--provider-config`（JSON）与 `--progress`（JSONL 进度事件）；PaddleOCR token 也可直接从 `PADDLEOCR_ACCESS_TOKEN` / `PADDLEOCR_API_TOKEN` 读取。 |

## 3. PaddleOCR 官方托管 API

### 3.1 提供的模型

- **OCR 任务**：`PP-OCRv5`、`PP-OCRv6`（官方 SDK 3.8.0 文档；CLI 还列出 `PP-OCRv5-latin`）。输出是 `prunedResult`（检测/识别框和文本），**不是**完整文档版面结构。
- **文档解析任务**：`PP-StructureV3`、`PaddleOCR-VL`、`PaddleOCR-VL-1.5`、`PaddleOCR-VL-1.6`（官方 SDK 3.8.0 / CLI 列表）。第三方实测站点与官方 AI Studio 页面还出现了 `PaddleOCR-VL-1.8`、`PP-StructureV4`（服务端/自托管 3.8.0 默认 VLM 为 VL-1.8）；**客户端 SDK 的 Model 枚举截至 3.8.0 仍以 VL-1.6 为文档解析默认**。
- 对 PaperForge-ocr：论文版面精修应使用**文档解析任务**（`PaddleOCR-VL-*` 或 `PP-StructureV3`），不要用纯 OCR 任务；当前默认 `PaddleOCR-VL-1.8`（1.6 已从服务端下线）；历史 benchmark 中 1.6 的结果仅保留作对照。

### 3.2 接入方式与时序

- 认证：AI Studio Access Token（`https://aistudio.baidu.com/account/accessToken`），请求头 `Authorization: Bearer <token>`。**官方 SDK/CLI 的默认环境变量是 `PADDLEOCR_ACCESS_TOKEN`**；本仓库 README 与当前用户环境使用的是 `PADDLEOCR_API_TOKEN` —— 适配器应同时接受两者（见适配清单）。
- 异步作业：`POST https://paddleocr.aistudio-app.com/api/v2/ocr/jobs`，multipart 文件字段 `file` 或 JSON `fileUrl`，附 `model` 与 `optionalPayload`；返回 `data.jobId`。轮询 `GET .../jobs/{jobId}`，状态 `pending → running → done|failed`，完成后取 `data.resultUrl.jsonUrl`，下载 JSONL（每页一行）再归一化。
- 官方 SDK/CLI：`paddleocr` 包内置 `PaddleOCRClient` / `paddleocr api`（`--model_type ocr|doc_parsing`）；`request_timeout` 默认 300s、`poll_timeout` 默认 600s；`PADDLEOCR_BASE_URL` 可覆盖域名；类型化错误 `AuthError`、`RateLimitError`、`ServiceUnavailableError`、`JobFailedError`、`PollTimeoutError` 等。
- 数字原生论文注意：`optionalPayload` 中默认关闭 `useDocOrientationClassify`、`useDocUnwarping`、`useChartRecognition`，避免服务端裁边/矫正导致坐标相对源 PDF 偏移与作业失败（实测未关闭时服务端返回 `OCR服务请求失败，状态码 500`）；可用 provider_config 的 `optional_payload` 覆盖。

### 3.3 可靠性与限制（官方文档/配额说明）

- **不是每次都能成功**：云端队列/限频/超时/配额是常态失败源；官方错误码含 403 无效 token、413 过大、422 参数错误、429 超配额或限频、503 服务繁忙、504 网关超时；作业也可能 `failed`。
- 配额与限制（官方 AI Studio 文档，多处存在版本差异）：
  - 免费额度：每用户每模型每天 3,000 页；超出 HTTP 429。
  - 单文件大小：上传 ≤ 50MB，URL ≤ 200MB（第三方实测指南引官方异步文档）；官方文档另有 200MB 说法。
  - 单文件页数：**官方文档自相矛盾**——较新的配额文档写推荐/最多 100 页（超出只解析前 100 页），另一份异步指南写单请求最多 1000 页。对学术论文通常 <100 页；>100 页必须预检/拆分或明确告警，避免静默截断。
- 隐私：托管 API 会把 PDF 上传到百度服务器；不可外传的论文应使用自托管 `paddlex --serve` 或本地 MinerU。
- 早期适配器缺口及处理结果（2026-12-17）：
  1. ~~只通过 `provider_config["token"]` 取 token~~ → 已支持 `PADDLEOCR_ACCESS_TOKEN` / `PADDLEOCR_API_TOKEN`、`PADDLEOCR_BASE_URL`、`PADDLEOCR_JOB_URL`、`PADDLEOCR_MODEL` 与 CLI `--provider-config`。
  2. ~~默认 `max_wait_s=300`~~ → 当前默认 `max_wait_s=600`。
  3. ~~无退避重试~~ → 提交/查询/下载对网络错误、429、500/502/503/504 做有限指数退避；作业内 `failed` 直接报错并带服务端消息。
  4. ~~只读 `resultUrl.jsonUrl`~~ → 兼容 `resultJsonUrl` / `resultUrl` 字符串。
  5. 上传前 >50 MB 直接拒绝；>100 页只能完成后附加 warning（服务端仍可能已截断）。
  6. ~~`failed` 只报 `job failed`~~ → 已带 `errMsg` / `errorMsg` / `message` / `msg`。
  7. 仍未校验 model 与任务类型匹配（由服务端返回错误）。
  8. ~~未统一 `optional_payload` 默认值~~ → 默认关闭三项矫正/裁图，可覆盖。

## 4. MinerU

### 4.1 本地 MinerU（CLI / Python SDK）

- **模型/档位（MinerU 4.x）**：解析质量档位 `flash / basic / standard / advanced`（见 `reference/migration_4` 与 `usage/cli_tools`）；`basic` 使用小模型，`standard/advanced` 使用 VLM（MinerU 2.5 1.2B VLM 系列）；旧 3.x 的 `pipeline` / `vlm` backend 名称已不是 4.x 的配置契约。要求 Python `>=3.11,<3.15`。
- **2.0 / 4.x 入口变化（关键）**：
  - 旧 `mineru -p input.pdf -o output` 在 4.0 已移除；4.0 文档库命令为 `mineru parse input.pdf --pages all -o output.md`；无状态工具为 `mineru-kit parse input.pdf -o ... --tier standard`。
  - `mineru parse` 默认只处理**前 10 页**，`-o` 输出的是渲染后 Markdown（`--json` 是命令响应，**不是** `MiddleJson`，不能传给 `ParseResult.from_dict()`）；`mineru-kit parse` 默认全页，可输出 `markdown` / `middle_json` / `zip`。
  - 4.x 输出契约是 `docvortex.middle` schema 2.0（`pages[].page_idx`, `pages[].blocks[].type/content`）以及 `structured_content.json` / `markdown.md` / `images/`；**不再保证有旧版 `pdf_info` 的 `middle.json` 或 `*_content_list.json`**。
- **输出是否符合要求**：
  - legacy 3.x `content_list.json`：含 `page_idx`、`type`、`bbox`、`text`、`img_caption`、`table_body`、`equation` 等，按 `MINERU_LABEL_MAP` 可映射到 PaperForge-ocr 的 raw_label；结构上**可用**（当前适配器已实现）。
  - legacy 3.x `middle.json`（`pdf_info`/`para_blocks`/`lines/spans`）：适配器可归一化，结构上**可用**。
  - **4.x `middle_json`（`docvortex.middle`）**：`_is_middle_json()` 只认 `pdf_info`，`_is_content_list_json()` 只认 content_list 形状，**当前会拒绝/误判**，需要新增 4.x schema 适配器（从 `content` spans 抽文本、`blocks[].bbox`、页面尺寸可从 `extensions.docvortex_layout.pages[]` 的 `width_pt/height_pt` 取得；公式/表格/图片 caption 的 4.x 结构需对照真实输出）。**不能直接用。**
  - 当前本地 CLI 调用 `_run_local_mineru`：`[mineru, "-p", "pdf", "-o", "out_dir"]` 在 MinerU 4.x 上**失效**；且只查找 `*_content_list.json`/`middle.json`，4.x `mineru-kit` 输出的 `middle_json` 不会命中。需要按版本探测/回退：优先 4.x `mineru-kit parse ... --format middle_json/zip`（或 Python SDK `mineru.parser.parse()`），再回退 legacy `mineru`/`magic-pdf`。
  - **真实产物验证缺失**：仓库里没有 MinerU 真实 fixture；`tests/test_mineru_provider.py` 全部是合成 JSON。需要至少三组真实 fixture：3.x content_list、3.x middle 或 4.x middle_json、云端 zip（验证 schema 与坐标）。

### 4.2 MinerU 云端精准解析 API（mineru.net v4）

- 认证与提交：Token（API 管理页创建），`Authorization: Bearer <token>`；`POST https://mineru.net/api/v4/extract/task`（JSON，`url` 必须可公开访问）或**批量本地文件上传流程**：`POST /api/v4/file-urls/batch`（`files[].name` 需带正确后缀，`model_version` 等）→ 返回 `batch_id` + `file_urls` → 逐个 `PUT` 上传 → 系统自动扫描并提交解析 → `GET /api/v4/extract-results/batch/{batch_id}` 轮询。单接口不支持 multipart 直接上传；单次申请上传链接 ≤50 个；`github/aws` 等国外 URL 易超时。
- 模型/参数：`model_version` = `pipeline`（默认）、`vlm`（推荐）、`MinerU-HTML`（仅 HTML）；`is_ocr` 默认 false；`enable_formula`/`enable_table` 默认 true；`language` 默认 `ch`；`page_ranges`；`callback` + `seed`（回调校验）；`no_cache`/`cache_tolerance`。
- 限制：文件 ≤ 200MB、页数 ≤ 200；每账号每天 1000 页最高优先级额度，超出降优先级；批量 ≤200 个文件（上传链接单次 ≤50）；状态 `waiting-file / pending / running / converting / done / failed`；进度 `extract_progress.extracted_pages / total_pages`。
- 错误码：`A0202` Token 错误、`A0211` Token 过期、`-500/-10002` 参数错误、`-60005` 文件过大、`-60006` 页数超限、`-60009` 队列满、`-60012` 找不到任务、`-60018` 每日任务数上限等。
- 结果：`data.full_zip_url` 下载 zip；API 文档仍写 zip 内含 `full.md`、`layout.json`（对应 middle.json）、`*_content_list.json`、`*_model.json`。**注意**：这是 3.x 时代的输出说明，MinerU 4.x 的公开输出契约已改为 `middle_json`/`structured_content`；云端服务是否已切到 4.x schema 需用真实任务验证；适配器必须兼容两种 zip 内容。
- 对 PaperForge-ocr：**目前没有云端 MinerU provider**；需要新增 async remote provider（上传/轮询/下载 zip/解压/复用 `normalize_mineru_payload` 或新增 4.x 归一化），并验证下载 zip 的真实 schema。

### 4.3 MinerU Agent 轻量 API

- `https://mineru.net/api/v1/agent/parse/url` / `parse/file`，无需 Token，按 IP 限频；固定 pipeline 轻量模型；**只输出 Markdown CDN 链接**；文件 ≤10MB、页数限额文档写作 20 页（错误示例中出现 50 页，存在文档不一致）；不支持表格/公式识别（或能力有限）。
- **不能用于 PaperForge-ocr**：缺少块级 bbox、类型和阅读顺序，无法构造 L1 RawDocument；只能作为“文本摘要/预览”类功能，不应进入干流。

### 4.4 与其他 provider 对比结论

| Provider / 路径 | 模型/能力 | 输出能否直接满足 PaperForge-ocr | 当前状态 |
|---|---|---|---|
| PaddleOCR 官方托管（doc parsing） | PP-StructureV3 / PaddleOCR-VL / VL-1.5 / VL-1.6（服务端另有 VL-1.8 / PP-StructureV4） | **能**：`layoutParsingResults` 有块类型/bbox/文本/表格/公式；已有真实 fixture 与 5 页真实 PDF 端到端验证 | 已实现；默认关闭矫正/裁图；补重试/大小限制/进度事件 |
| PaddleOCR 官方 OCR 任务（PP-OCRv5/v6） | 纯检测+识别 | 不推荐：无版面块类型/阅读顺序 | 不应作为主路径 |
| PaddleOCR 自托管 `paddlex --serve` | 可用任意 pipeline，含 VL-1.8 | 有 `/layout-parsing` / `/ocr`；需单独适配同步 HTTP（无异步 job） | 尚未适配 |
| MinerU 3.x 本地 content_list/middle | pipeline/vlm | 结构上能（适配器已实现） | 仅合成测试，无真实 fixture |
| MinerU 4.x 本地 `mineru-kit`/Python SDK | tiers flash/basic/standard/advanced（VLM） | **需支持 `docvortex.middle` 与 bbox**；`mineru parse` 默认前 10 页且输出不是 MiddleJson | 归一化与 Python SDK/CLI fallback 已实现；待真实安装验证 |
| MinerU 云端 API（Tasks v1 / 旧 v4） | Tasks: tier + ocr_mode；旧 v4: pipeline / vlm / MinerU-HTML | zip 下载后复用 normalizer | Tasks v1 已实现并自动回退 v4；合成测试 + opt-in live test（无 key 时 skip）；待真实 key/zip 验证 |
| MinerU Agent 轻量 API | 固定轻量 pipeline | **不能**：仅 Markdown | 不接入 |

## 5. 适配清单（P0 1–4 与 P1 6 已实现；真实 MinerU fixtures、7–8 仍待补）

### P0（不补就无法稳定做“选 PDF 自动解析”）

1. **统一 Provider 配置/凭证解析层（OCR API 层）**
   - PaddleOCR：接受显式 `token`，否则读取 `PADDLEOCR_ACCESS_TOKEN`，再回退 `PADDLEOCR_API_TOKEN`（兼容现有环境）；接受 `PADDLEOCR_BASE_URL`/`job_url`、`PADDLEOCR_MODEL`；CLI `parse` 支持 `--provider-config`（JSON 或 key=value）或至少让上述环境变量生效。
   - MinerU：读取 `MINERU_API_KEY`（云端）、`mineru_cmd`/`mineru-kit` 路径；支持从预解析 JSON、本地 CLI、云端 API 三种模式。
   - 对 PaperForge-trans 等宿主只暴露“provider + PDF + 输出 bundle + 可选参数”，不重复实现 token/provider 细节。
2. **PaddleOCR 重试与超时**：提交/查询/下载对网络错误、429、503、504 做有限指数退避重试；`max_wait_s` 默认 600s；失败时带上服务端 `errorMsg`；兼容 `resultJsonUrl` 回退。
3. **PaddleOCR 预检**：上传前用 PDF 页数/大小做检查与清晰错误（>50MB 上传风险、>100 页可能截断、模型与任务类型校验）；数字原生 PDF 默认 `optional_payload` 关闭矫正/裁边（或文档强制说明）。
4. **MinerU 4.x 适配**：探测 `mineru-kit`/`mineru` 版本；支持 `mineru-kit parse ... --format middle_json`（无状态、全页）和 Python SDK；实现 `docvortex.middle` → L1 RawDocument 归一化；保留 3.x 回退；明确拒绝 Agent API。
5. **真实 fixtures 与回归**：把真实 MinerU 3.x content_list/middle、4.x middle_json、云端 zip 纳入可选 fixtures（缺失时 skip），补 provider contract 测试；验证数字 PDF 的 L2 span 匹配与扫描件坐标。

### P1

6. **MinerU 云端精准 API provider**：提交上传任务/轮询/下载 zip，解压并复用 normalizer；支持 `model_version=vlm`、`pages` 进度、失败错误映射；处理 50MB/200 页、每日额度、外链超时。
7. **PaddleOCR 自托管 `paddlex --serve` provider**（可选）：同步 `/layout-parsing`；无 token，适合隐私场景。
8. **可观测性**：OCR 阶段耗时、页面进度、重试次数、降级原因写入 pipeline stages/performance；provider 健康检查（doctor）报告 token/环境变量/CLI 是否可用。

## 6. 来源（官方优先）

- PaddleOCR 官方 API Overiew / Python / CLI（PaddlePaddle/PaddleOCR, `docs/version3.x/inference_deployment/serving/paddleocr_official_api/`）：
  - https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/inference_deployment/serving/paddleocr_official_api/overview.en.md
  - https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/inference_deployment/serving/paddleocr_official_api/python.en.md
  - https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/inference_deployment/serving/paddleocr_official_api/cli.en.md
- AI Studio 官方文档：异步 API 使用指南 https://ai.baidu.com/ai-doc/AISTUDIO/Mml7n69e7 ；文档解析参数 https://ai.baidu.com/ai-doc/AISTUDIO/fml7mozw5 ；配额与错误码 https://ai.baidu.com/ai-doc/AISTUDIO/pmjcld5qm （页面为动态渲染，部分数值通过上述第三方实测指南摘录核对）。
- PaddleOCR 托管 API 实测与限制汇总（第三方，引用官方文档）：https://paddleocr.dev/api （2026-12-05 更新，PaddleOCR 3.8.0）。
- MinerU 官方文档：
  - 云端 API 文档（精准解析 + Agent 轻量）：https://mineru.net/apiManage/docs
  - CLI Tools（4.x 入口、mineru/mineru-kit、tiers、环境变量）：https://opendatalab.github.io/MinerU/usage/cli_tools/
  - Migration to 4.0：https://opendatalab.github.io/MinerU/reference/migration_4/
  - Output File Format / Result Contract：https://opendatalab.github.io/MinerU/reference/output_files/
- PaperForge-ocr 内部证据：
  - `src/paperforge_ocr/providers/paddleocr.py`、`providers/mineru.py`、`providers/preparsed.py`
  - `tests/test_providers.py`、`tests/test_mineru_provider.py`
  - `build/promo_cache/*/raw/raw_meta.json`（`provider_name: paddleocr`、`PaddleOCR-VL-1.6`）
