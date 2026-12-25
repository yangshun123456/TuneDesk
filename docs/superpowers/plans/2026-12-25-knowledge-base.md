# MLX 工作台 · 知识库（本地 RAG）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 `mlx-workbench` 新增本地 RAG 知识库模块（多库管理、TXT/MD/CSV/JSON/JSONL/PDF/DOCX 导入切片、纯 Go BM25 + 轻量 CPU `fastembed`/`BAAI/bge-small-zh-v1.5` RRF 混合检索、缺环境引导与自动降级 BM25、内置聊天挂载与引用来源溯源）。

**Architecture:** 复用现有 SQLite (`app.db`) 通过版本化迁移 `002_knowledge.sql` 新增 3 张知识库表及 `chat_messages.citations_json`；新增独立轻量 Python 运行时 `runtime/kb-venv/`（无 PyTorch）和嵌入脚本 `python/kb_helper.py`；Go 包 `internal/kb/` 实现递归切块、中文二元 BM25、float32 余弦相似度与 RRF 融合；`internal/server/` 通过回调接口注入检索器，仅针对内置聊天注入上下文，不修改外部 `/v1/chat/completions` 代理。

**Tech Stack:** Go 1.27 (`modernc.org/sqlite`)、Wails v2.17.1、Vue 3 + TypeScript + Pinia + `lucide-vue-next`、Python 3.11+（`uv` 托管独立 `runtime/kb-venv/`：`fastembed`、`pypdf`、`python-docx`；模型 `BAAI/bge-small-zh-v1.5`）。

**Spec:** [2026-12-25-knowledge-base-design.md](../specs/2026-12-25-knowledge-base-design.md)

## Global Constraints

- 独立运行时目录：`~/Library/Application Support/MLXWorkbench/runtime/kb-venv/`；模型缓存目录：`~/Library/Application Support/MLXWorkbench/runtime/kb-models/`；绝不污染 `mlx-venv` 与 `gguf-venv`。
- 依赖：`fastembed`（Apache 2.0，强制 `providers=["CPUExecutionProvider"]`、`local_files_only=True` 推理）、`pypdf`（BSD-3）、`python-docx`（MIT），模型 `BAAI/bge-small-zh-v1.5`（MIT，512 维）。
- 安装与下载尊重全局 `PyPIMirror`（`"tsinghua" | "default"`）、`HF_ENDPOINT` 与可选 `HF_TOKEN`；注入 `NO_COLOR=1`。
- 纯文本格式（`.txt`/`.md`/`.markdown`/`.csv`/`.json`/`.jsonl`）纯 Go 读取（兼容 UTF-8 BOM）；`.pdf`/`.docx` 经 `kb_helper.py extract` 提取。
- 缺 `kb-venv` 或未下载向量模型时：不阻断纯文本导入和聊天检索，自动降级为 `bm25` 并在界面显著引导一键安装/下载；组件就绪后支持一键 `BackfillEmbeddings`。
- 切片默认值：`chunk_size = 500`，`chunk_overlap = 80`；RRF `k = 60`；默认 `Top-K = 4`。
- `chat_messages` 存储用户原始问题（不混入检索参考文本）；检索参考片段仅注入本次请求的 effective system prompt；`citations_json` 持久化引用数组。
- 视觉延续 **A · macOS 原生雾白** token；全简体中文界面；所有错误经 `errorsx` 两层结构。

## Review Focus

1. **老版本 `app.db` 平滑升级**：已有 v1 数据的 `app.db` 打开执行 `002_knowledge.sql` 迁移时，不破坏原有 9 张表数据，正确增加 3 张 KB 表与 `chat_messages.citations_json`（且重复打开幂等）。（Task 1）
2. **中英文混合切块与空/超长文档**：中文无空格长句、段落/句号边界、`chunk_overlap >= chunk_size` 防死循环、UTF-8 BOM、单字符/空文本不应 panic 或无限循环。（Task 2）
3. **维度不一致/损坏 BLOB 与降级**：若 `embedding` BLOB 长度非 `4*dim` 或 `kb_helper.py` 失败/缺失，检索应优雅降级为 `bm25`（或跳过损坏向量）并给出 `mode="bm25"` 而非崩溃。（Task 2）
4. **RAG 不篡改聊天历史与流式引用传递**：挂载知识库发送问题时，`chat_messages` 中 `user` 消息必须是原始用户输入，无引用时不注入冗余 prompt，有引用时 `assistant` 消息保存 `citations_json` 且重新加载会话仍显示引用卡片。（Task 3）
5. **KB 导入/安装并发与路径安全**：`EnsureKBVenv` / `DownloadKBModel` 各自或协同加锁避免同时写同一目录；`kb_helper.py` 使用 `--flag=val` 兼容 `-` 开头文件名；删除知识库外键级联清理文档与切片。（Task 1 & Task 2）

---

### Task 1: 运行时路径、SQLite `002_knowledge.sql` 迁移、`kb_helper.py` 与 `env.Service` 扩展

**Files:**
- Modify: `internal/config/paths.go`（新增 `KBVenvDir`, `KBModelsDir`）
- Create: `internal/db/migrations/002_knowledge.sql`
- Modify: `internal/db/db.go`（按版本顺序执行嵌入迁移 `001_init.sql`、`002_knowledge.sql`，幂等检查 `schema_migrations`）
- Create: `python/kb_helper.py`
- Modify: `internal/env/env.go`, `internal/env/uv.go`（`Status` 新增 `KBVenvReady`, `KBModelReady`, `KBModelName`, `KBPackages`；新增 `KBPythonPath()`, `KBModelsDir()`, `BuildKBVenvCmds`, `EnsureKBVenv`, `DownloadKBModel` 及独立 `kbInstallMu`）
- Test: `internal/db/db_test.go`, `internal/env/env_test.go`

- [ ] **Step 1: 补充 `db_test.go`（v1→v2 迁移幂等与级联删除）和 `env_test.go`（`BuildKBVenvCmds`、并发锁、探测隔离）失败测试**
- [ ] **Step 2: 实现 `paths.go`、`002_knowledge.sql`、`db.go` 顺序迁移、`python/kb_helper.py`（`extract`, `download-model`, `embed` 子命令，隔离 stdout，CPU-only `local_files_only=True` 推理）、`env.go`/`uv.go` 扩展**
- [ ] **Step 3: 运行 `go test -race -v -count=1 ./internal/config ./internal/db ./internal/env ./python && python3 -m py_compile python/kb_helper.py && rm -rf python/__pycache__`**
- [ ] **Step 4: 提交** `feat(kb): add kb-venv paths, sqlite migration 002, kb_helper.py, and env provisioning`

---

### Task 2: `internal/kb/` 核心包（切块、BM25 中文二元分词、向量余弦、RRF 融合与服务）

**Files:**
- Create: `internal/kb/chunker.go`
- Create: `internal/kb/bm25.go`
- Create: `internal/kb/vector.go`
- Create: `internal/kb/service.go`
- Test: `internal/kb/chunker_test.go`, `internal/kb/bm25_test.go`, `internal/kb/vector_test.go`, `internal/kb/service_test.go`

**Interfaces:**
- Produces: `KBBase`, `KBDocument`, `KBChunk`, `Citation{DocID, DocName, ChunkID string, ChunkIndex int, Content string, Score float64, Mode string}`, `SearchResult{Mode string, Citations []Citation, Warning string}`, `BackfillResult{Updated, Failed int, Warning string}`, `Service`（`CreateBase`, `ListBases`, `RenameBase`, `DeleteBase`, `ImportDocuments`, `ListDocuments`, `DeleteDocument`, `BackfillEmbeddings`, `Search`）。

- [ ] **Step 1: 编写切块边界、中文 BM25（含同义词外字面命中）、向量编解码/余弦/RRF、服务 CRUD + 导入 + 损坏 BLOB/缺失 helper 自动降级 BM25 + `BackfillEmbeddings` + 级联删除失败测试**
- [ ] **Step 2: 实现 `chunker.go`, `bm25.go`, `vector.go`, `service.go`（纯 Go 解析 `.txt`/`.md`/`.markdown`/`.csv`/`.json`/`.jsonl` 并剥离 UTF-8 BOM；PDF/DOCX 调 `kb_helper.py extract --file=<path>`）**
- [ ] **Step 3: 运行 `go test -race -v -count=1 ./internal/kb && go vet ./internal/kb`**
- [ ] **Step 4: 提交** `feat(kb): implement chunker, Chinese bigram BM25, vector cosine, RRF fusion, and kb service`

---

### Task 3: `internal/server/` 聊天 RAG 挂载与引用持久化

**Files:**
- Modify: `internal/server/chat_store.go`（`ChatMessage.Citations []Citation` 读取/写入 `citations_json`）
- Modify: `internal/server/service.go`（`ChatRequest` 增加 `KBID string`, `KBTopK int`；定义 `Citation` 与 `KBRetrieverFunc` 及 `SetKBRetriever`；发送前检索并注入 effective system prompt，不修改数据库 user 消息原文；`onDone` / 助手消息持久化 `citations`）
- Test: `internal/server/chat_store_test.go`, `internal/server/proxy_test.go`

- [ ] **Step 1: 编写 `citations_json` 读写测试与 RAG 检索注入测试（含：有引用注入 system prompt 且不改动 user 消息、无引用不注入、检索失败平滑降级不阻断对话）**
- [ ] **Step 2: 实现 `chat_store.go` 与 `service.go` 修改**
- [ ] **Step 3: 运行 `go test -race -v -count=1 ./internal/server && go vet ./internal/server`（回环测试按需 `BypassSandbox: true`）**
- [ ] **Step 4: 提交** `feat(kb): integrate optional RAG retrieval and citation persistence into chat server`

---

### Task 4: Wails RPC 绑定、绑定重生成与 Pinia 状态层

**Files:**
- Modify: `app.go`（装配 `kb.Service`、注册 `server.SetKBRetriever`、暴露 `EnvInstallKB`, `EnvDownloadKBModel`, `KBCreateBase`, `KBListBases`, `KBRenameBase`, `KBDeleteBase`, `KBImportDocuments`, `KBListDocuments`, `KBDeleteDocument`, `KBBackfillEmbeddings`, `KBSearch`，全部经 `a.beginOp()` 保护；`SelectFiles` 支持多选文档；`chat:done` 载荷附带 `citations`）
- Modify: `app_test.go`
- Regenerate: `frontend/wailsjs/`
- Modify: `frontend/src/lib/wails.ts`, `frontend/src/stores/env.ts`, `frontend/src/stores/chat.ts`, `frontend/src/stores/app.ts`（新增 `'kb'` 路由）
- Create: `frontend/src/stores/kb.ts`

- [ ] **Step 1: 补充 `app_test.go` 中 KB CRUD、shutdown 安全及 `SelectFiles` 辅助校验测试**
- [ ] **Step 2: 修改 `app.go` 并运行 `wails generate module`，更新 `wails.ts` 与 Pinia stores**
- [ ] **Step 3: 运行 `go test -race -count=1 . && go vet . && pnpm --dir frontend exec vue-tsc --noEmit`**
- [ ] **Step 4: 提交** `feat(kb): wire Wails RPC bindings, KB store, and chat citation state`

---

### Task 5: Vue 3 界面（侧栏、知识库管理页、聊天引用溯源与设置页状态）

**Files:**
- Modify: `frontend/src/components/Sidebar.vue`（在「训练数据」与「微调训练」间新增「知识库」导航项）
- Modify: `frontend/src/App.vue`（接入 `KnowledgeView` 路由）
- Create: `frontend/src/views/KnowledgeView.vue`
- Modify: `frontend/src/views/ApiChatView.vue`（增加「知识库」下拉选择器与助手回复下可折叠「引用来源 (N)」卡片）
- Modify: `frontend/src/views/SettingsView.vue`（展示 `kb-venv` 与 `bge-small-zh-v1.5` 状态及安装/下载入口）

- [ ] **Step 1: 实现 `KnowledgeView.vue`（顶部环境引导横幅 + 一键安装/下载按钮 + 可展开 `LogPanel`；左侧知识库列表 CRUD 与统计；右侧切片参数、多文件导入与 Wails 拖拽、文档列表 + 补建向量、检索测试面板）**
- [ ] **Step 2: 改造 `ApiChatView.vue`、`Sidebar.vue`、`App.vue`、`SettingsView.vue`（沿用「macOS 原生雾白」CSS token、零 `v-html` XSS、全简体中文）**
- [ ] **Step 3: 运行 `pnpm --dir frontend exec vue-tsc --noEmit && pnpm --dir frontend build && go build ./...`**
- [ ] **Step 4: 提交** `feat(kb): add KnowledgeView UI, chat KB selector, and citation cards`

---

### Task 6: 许可更新、全分支复核、重新打包与安装到 `/Applications`

**Files:**
- Modify: `THIRD_PARTY_NOTICES.md`（补充 `fastembed` Apache-2.0、`pypdf` BSD-3-Clause、`python-docx` MIT、`BAAI/bge-small-zh-v1.5` MIT）
- Modify: `README.md`（补充知识库使用与混合检索说明）

- [ ] **Step 1: 更新 `THIRD_PARTY_NOTICES.md` 与 `README.md` 并提交**
- [ ] **Step 2: 运行全量验证（`go vet ./...`、`go test -race -count=1 ./...`、`vue-tsc --noEmit`、`vite build`）**
- [ ] **Step 3: 派发独立子代理对全部知识库改动做一次综合代码评审，修复任何 Critical/Important 问题并复验**
- [ ] **Step 4: 重新运行 `UV_BIN=/opt/homebrew/bin/uv bash scripts/package-dmg.sh` 并将 `build/bin/mlx-workbench.app` 覆盖安装到 `/Applications/MLX 工作台.app`（校验 `codesign --verify --strict`）**
