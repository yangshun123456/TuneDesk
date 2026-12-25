# MLX 工作台 · 知识库（本地 RAG）设计文档

- **日期**：2026-12-25
- **状态**：待确认
- **范围**：选项 A（文档导入管理 + 混合检索 + 仅接入内置聊天并展示引用来源）

---

## 1. 目标与非目标

### 目标
1. 新增一级模块 **「知识库」**，支持创建、重命名、删除多个知识库，导入 `.txt` / `.md` / `.csv` / `.json` / `.jsonl` / `.pdf` / `.docx` 文档并自动切片入库。
2. 采用与 Dify 同思路的 **混合检索（Hybrid Search）**：
   - **关键词路**：纯 Go 实现 **BM25**（中文二元分词 bigram + 英文/数字词元），零外部依赖、毫秒级响应。
   - **向量路**：独立轻量 Python 环境 `runtime/kb-venv/` 使用 **`fastembed`（Apache 2.0，ONNX Runtime CPU，无需 PyTorch）+ `BAAI/bge-small-zh-v1.5`（MIT，~95 MB，512 维）**，强制 CPU 运行避免抢占 16 GB 推理 GPU。
   - **融合路**：**RRF（Reciprocal Rank Fusion，`k=60`）** 合并两路排名；若只就绪 BM25 则自动平滑降级为关键词检索并标注检索模式。
3. **缺环境引导与无缝升级**：
   - 未安装 `kb-venv` 或未下载 `bge-small-zh-v1.5` 时，不阻断纯文本建库与聊天检索；界面顶部与 PDF/DOCX 导入处提供**一键安装/下载引导**（联动现有 PyPI 清华源与 `hf-mirror` 镜像配置）。
   - 组件就绪后支持一键 **「补建向量索引」**，为之前仅做关键词入库的切片补齐向量。
4. **内置聊天 RAG 引用溯源**：在「API 与聊天」中可选挂载某个知识库（默认不挂载），发送消息前自动检索 Top-K 相关片段注入本次请求上下文，并在助手回复下方展示可折叠的 **「引用来源」**。

### 非目标（本阶段不做）
- 不拦截或改写外部客户端调用 `/v1/chat/completions` 的请求体（选项 B 留待后续）。
- 不做文档切片自动生成微调 QA JSONL（选项 C 留待后续）。
- 不做扫描版 PDF 图片 OCR 或复杂表格版面还原。
- 不引入外部向量数据库（Qdrant/Chroma/Milvus），向量 BLOB 直接存入现有 SQLite（中小规模知识库在 Go 内计算余弦相似度仅需毫秒级）。
- 不做 Rerank 重排模型。

---

## 2. 架构与环境隔离

- **固定新增运行时目录**：`~/Library/Application Support/MLXWorkbench/runtime/kb-venv/`（与 `mlx-venv`、`gguf-venv` 完全隔离），按需安装：
  - `fastembed`（ONNX Runtime CPU，无 PyTorch）
  - `pypdf`（文本型 PDF 提取）
  - `python-docx`（DOCX 提取）
- **Embedding 模型缓存**：存放在 `~/Library/Application Support/MLXWorkbench/runtime/kb-models/`（`FASTEMBED_CACHE_PATH` / `cache_dir`），遵循全局 `HF_ENDPOINT`（支持 `hf-mirror.com`）与 `HF_TOKEN`，推理时强制 `local_files_only=True` 与 `providers=["CPUExecutionProvider"]` 防止联网卡顿或抢占 GPU。
- **嵌入辅助脚本**：新增 `python/kb_helper.py`（通过现有 `//go:embed *.py` 自动同步），提供 3 个子命令：
  - `extract --file=<path>`：提取 PDF / DOCX 纯文本输出 JSON（纯文本格式由 Go 直接读取）。
  - `download-model --model=BAAI/bge-small-zh-v1.5 --cache-dir=<dir>`：拉取并校验模型（尊重 `HF_ENDPOINT`）。
  - `embed --model=BAAI/bge-small-zh-v1.5 --cache-dir=<dir>`：从 stdin 接收 JSON 字符串数组，批量输出归一化 `float32` 向量 JSON（隔离第三方 stdout 噪声）。
- **并发保护**：`kb-venv` 安装复用 `env.Service` 的独立 `TryLock` 互斥锁（不阻塞 `mlx-venv` / `gguf-venv`）；导入/建库与检索作为轻任务运行（纯 CPU），不占用 GPU 重任务互斥锁。

---

## 3. 数据库迁移（`internal/db/migrations/002_knowledge.sql`）

通过版本化迁移在现有 `app.db` 新增 3 张表，并给 `chat_messages` 增加 `citations_json` 列：

- `kb_bases`：`id`, `name`, `description`, `embed_model`, `chunk_size`（默认 `500`）, `chunk_overlap`（默认 `80`）, `created_at`, `updated_at`
- `kb_documents`：`id`, `kb_id`（外键级联删除）, `file_name`, `source_path`, `file_type`, `size_bytes`, `chunk_count`, `indexed_with_vec`（0/1）, `status`（`ready`/`partial`/`failed`）, `error_summary`, `created_at`
- `kb_chunks`：`id`, `kb_id`（外键级联删除）, `doc_id`（外键级联删除）, `chunk_index`, `content`, `embedding`（`BLOB`，小端 `float32` 数组）, `embed_dim`（`512` 或 `0`）, `created_at`；索引 `(kb_id, doc_id)`
- `chat_messages`：新增可空列 `citations_json TEXT`（存储本次回答命中的引用数组）

（同时兼容全新建库与用户本机已有 v1 `app.db` 的平滑升级。）

---

## 4. 核心模块与接口

### 4.1 后端新包 `internal/kb/`
- `chunker.go`：递归分隔切块（段落 `\n\n` → 换行 `\n` → 中英文句号/分号/感叹/问号 → 字符滑窗），保留 `chunk_overlap` 重叠，跳过空白块。
- `bm25.go`：纯 Go 分词（中文连续字生成 unigram + bigram；英文/数字转小写按词切分）与标准 BM25 评分（`k1=1.5, b=0.75`）。
- `vector.go`：`float32` 小端字节编码/解码 + 余弦相似度计算 + RRF 融合（`1/(60+rank)`）。
- `service.go`：
  - `CreateBase / ListBases / RenameBase / DeleteBase`
  - `ImportDocuments(ctx, kbID, filePaths[])`（支持纯 Go 读 `.txt`/`.md`/`.csv`/`.json`/`.jsonl` 与调 `kb_helper.py` 读 `.pdf`/`.docx`；若向量环境就绪则自动批量写入 embedding，否则标记 `indexed_with_vec=0` 并提示）
  - `DeleteDocument(docID)`
  - `ListDocuments(kbID)`
  - `BackfillEmbeddings(ctx, kbID, onProgress)`（为 `embed_dim = 0` 的切片补建向量）
  - `Search(ctx, kbID, query, topK)`（返回 `SearchResult{Mode: "hybrid"|"bm25", Citations: []Citation}`；支持相关度过滤）

### 4.2 `internal/env/` 扩展
- `Status` 新增 `KBVenvReady bool`、`KBModelReady bool`、`KBModelName string`、`KBPackages string`。
- 新增 `EnsureKBVenv(ctx, pypiMirror, onLog)` 与 `DownloadKBModel(ctx, onLog)`，并复用 `diagnostics.go` 日志脱敏与 `errorsx.Translate` 中文报错翻译。

### 4.3 `internal/server/` 聊天挂载
- `ChatRequest` 新增可选 `KBID string`、`KBTopK int`（默认 `4`）。
- `server.Service` 提供 `SetKBRetriever(...)` 回调接口避免循环依赖。
- 发起上游推理前，若 `KBID != ""` 且检索到命中片段：
  - 将带编号的参考资料块注入本次请求的 **system prompt**（明确指示模型优先依据资料回答、未知时不编造），不篡改数据库中 `user` 消息原文；
  - 将 `citations` 序列化进助手 `chat_messages.citations_json`，并通过 `chat:done`（或消息重载）返回给前端显示。
- 若知识库检索出错（如向量模型缺失），记录告警并降级 BM25，或返回明确提示不静默吞错。

### 4.4 前端界面
- 侧栏 `Sidebar.vue` 在「训练数据」与「微调训练」之间新增 **「知识库」**。
- 新建 `frontend/src/stores/kb.ts` 与 `frontend/src/views/KnowledgeView.vue`：
  - 顶部环境状态条：显示「文档解析（PDF/DOCX）+ 语义向量模型」就绪状态，未安装时展示一键引导按钮（`一键安装知识库组件` / `下载语义向量模型`）与可展开安装日志。
  - 左侧：知识库列表（新建、重命名、删除、统计文档数/切片数/向量覆盖率）。
  - 右侧：切片配置（默认 `500 / 80`）、导入文档按钮与 Wails 拖拽区、文档列表（删除、补建向量按钮、状态标签）及 **「检索测试」** 面板（输入问题直接预览 Top-K 命中片段、模式 `混合检索`/`关键词` 与得分）。
- `ApiChatView.vue`：
  - 聊天输入框/顶部增加简洁的 **「知识库」下拉选择器**（默认「不使用知识库」）。
  - 每条带引用的助手回复下方展示可折叠 **「引用来源 (N)」** 条目（文档名、检索方式标签、分数、切片原文预览）。

---

## 5. 默认工程决策（供核对）
- `kb-venv` 使用 `fastembed`（CPU `ONNXRuntime`，无 PyTorch），避免给用户再装 1 GB+ PyTorch。
- 纯文本格式（TXT/MD/CSV/JSON/JSONL）纯 Go 解析，即使不装 `kb-venv` 也能立刻建库并用 BM25 检索。
- `kb_chunks.embedding` 用小端 `float32` BLOB 存现有 SQLite，升级 `.app` 不丢知识库数据。
- RRF 常数固定 `k=60`，默认 `Top-K=4`，仅对内置聊天生效（不拦截外部 `/v1/chat/completions`）。
