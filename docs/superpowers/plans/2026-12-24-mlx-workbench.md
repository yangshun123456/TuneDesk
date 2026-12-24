# MLX 工作台（`mlx-workbench`）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一款全简体中文、免终端、支持自用与 `.app`/`.dmg` 分发的 Apple Silicon `mlx-lm` 桌面客户端（模型下载/转换、JSONL 校验切分、LoRA/QLoRA/DoRA 训练、Adapter 对比与融合、全架构 GGUF 导出与量化、本地 OpenAI API 服务、流式聊天与数据回流）。

**Architecture:** Wails v2 (`darwin/arm64`) 提供轻量原生桌面壳，Vue 3 + TypeScript + Pinia 实现「macOS 原生雾白」界面；Go 后端作为本地控制面，使用纯 Go SQLite（`modernc.org/sqlite`）持久化元数据、全局互斥 `TaskManager` 保护统一内存、中文报错翻译层 `errorsx` 与 `//go:embed` 辅助 Python 脚本；计算层完全运行在 `~/Library/Application Support/MLXWorkbench/runtime/` 下的独立 `.venv`（主 `mlx-venv` 与按需 `gguf-venv`）中。

**Tech Stack:** Go 1.27 (`darwin/arm64`)、Wails v2.17.1、`modernc.org/sqlite`、Vue 3 + TypeScript + Vite + Pinia + `lucide-vue-next`、Python 3.11+（由内置 `uv` 托管 `mlx-lm`、`huggingface_hub`）、可选 `llama.cpp`。

**Spec:** [2026-12-24-mlx-workbench-design.md](../specs/2026-12-24-mlx-workbench-design.md)

## Global Constraints

- 目标平台：`darwin/arm64`（非 `arm64` 启动时显示阻断说明并禁止启动训练/推理）；默认窗口 `1200 × 780`（最小 `980 × 640`）。
- 产品工作名：`MLX 工作台`（`mlx-workbench`）；自研代码与依赖不引入 AGPL-3.0 组件。
- 固定运行时与元根目录：`~/Library/Application Support/MLXWorkbench/`（含 `app.db`、`settings.json`、`scripts/`、`runtime/mlx-venv/`、`runtime/gguf-venv/`），不允许迁移。
- 可修改但仅对新项生效的目录：大体积产物根（`datasets/`、`runs/`、`adapters/`、`exports/`，默认在 `MLXWorkbench/` 下）与模型缓存根（默认 `~/.cache/huggingface/hub`，支持多根目录扫描）。
- `uv` (`darwin/arm64`) 在打包时内置到 `.app/Contents/Resources/bin/uv`（保留 Apache 2.0 / MIT 许可声明）；Python 拉取支持 `UV_PYTHON_INSTALL_MIRROR`，PyPI 支持默认源 / 清华镜像源；HF 支持 `https://huggingface.co` / `https://hf-mirror.com` + 可选 Token（优先 macOS Keychain，退回 `0600` 文件）。
- `llama.cpp` 不打入 `.dmg` 首包；通用 GGUF 路径依赖 `llama-quantize` + `convert_hf_to_gguf.py` + 独立 `runtime/gguf-venv/`（按需创建安装 `gguf`、`torch`、`sentencepiece` 等，不污染 `mlx-venv`）。
- 全局互斥重任务类型：`train`、`fuse`、`export_gguf`、`convert_mlx`、`serve`、`compare_eval`（同一时刻最多 1 个）；轻任务（下载、JSONL 校验/切分/统计、环境检测、元数据读取）允许并行。
- 断点续训始终创建新 `training_run` 和独立 `adapter_dir`，通过 `parent_run_id` / `parent_checkpoint` 关联，不原地覆盖旧检查点。
- 聊天回流仅允许写入 `messages` 格式数据集的 `pending.jsonl`，合并时生成新不可变目录 `datasets/<new_id>/` 并记录 `parent_dataset_id`。
- 视觉 Token（`frontend/src/styles/tokens.css`）：`--bg-sidebar: #f0f2f6`、`--bg-canvas: #ffffff`、`--bg-topbar: #fbfcfd`、`--bg-surface: #f6f8fb`、`--border-default: #e1e5ec`、`--text-primary: #1c232d`、`--text-secondary: #626d7d`、`--accent: #0a66d6`（激活底 `#e2ecfb`、文字 `#0a58b8`）、运行 `#137a47`（底 `#e6f5ed`）、警告 `#b45309`（底 `#fef3c7`）、错误 `#c0262d`（底 `#feecec`）；侧栏宽 `216px`，面板圆角 `8px`，控件圆角 `6px`，数字 `tabular-nums`。
- 所有用户可见错误包含两层：`user_message`（中文结论 + 下一步建议）与默认折叠的 `raw_detail`（原始日志/traceback）。

## Review Focus

1. **脏 JSONL 输入**：带 UTF-8 BOM、Windows CRLF、空行、缺失/非字符串 `content` 字段的 `.jsonl` 不应崩溃或错位行号；空行跳过，错误行输出精确的 1-based 行号和中文原因。（测试落地在 Task 6）
2. **软链接与残缺的本地 HF 模型缓存**：`~/.cache/huggingface/hub/models--*/snapshots/<hash>/` 使用符号链接指向 `blobs/`；扫描器必须安全解引用、忽略悬空链接和缺少 `config.json` / `*.safetensors` 的半成品目录。（测试落地在 Task 5）
3. **`mlx_lm.lora` 多版本输出与 `\r` 刷新行 + 子进程异常退出**：解析器需兼容不同空格/大小写及缺少部分字段的指标行，非零退出或停止时按进程组（`Setpgid: true`）彻底终止子进程，不留僵尸进程占 GPU。（测试落地在 Task 3 & Task 7）
4. **GGUF 导出中断/磁盘不足/临时目录清理**：非 `llama`/`mistral`/`mixtral` 架构或目标为量化格式时必须选通用路径；空间预检不足应在写入前阻断；开启自动清理时，失败或取消也应清理临时 FP16 目录。（测试落地在 Task 9）
5. **API 代理鉴权、流式中断与端口占用**：配置 API Key 时缺失或错误的 `Bearer` 头须返回 `401` JSON；客户端流式对话中途断开须取消上游请求不挂起；端口已被占用时应立刻返回友好中文提示。（测试落地在 Task 10）

---

### Task 1: 初始化仓库与 Wails v2 + Vue 3 脚手架

**Files:**
- Create: `.gitignore`
- Create: `go.mod`
- Create: `wails.json`
- Create: `main.go`
- Create: `app.go`
- Create: `frontend/package.json`
- Create: `frontend/tsconfig.json`
- Create: `frontend/vite.config.ts`
- Create: `frontend/index.html`
- Create: `frontend/src/main.ts`
- Create: `frontend/src/App.vue`
- Create: `frontend/src/styles/tokens.css`
- Test: `app_test.go`

**Interfaces:**
- Produces:
  - Go module `mlx-workbench`（依赖 `github.com/wailsapp/wails/v2`、`modernc.org/sqlite`、`gopkg.in/yaml.v3`）。
  - `type App struct` 与 `func NewApp() *App`、`func (a *App) AppVersion() string`（返回 `"0.1.0"`）。
  - `frontend/src/styles/tokens.css`（定义 Global Constraints 中的全部 `:root` CSS 变量，预留 `[data-theme="dark"]` 注释扩展位）。

- [ ] **Step 1: 初始化 git 仓库与 `.gitignore`**
  运行 `git init`，`.gitignore` 排除 `.superpowers/`、`build/bin/`、`frontend/dist/`、`frontend/node_modules/`、`*.db`、`*.log`、`.DS_Store`、`packaging-bin/`。
- [ ] **Step 2: 编写 `app_test.go` 失败测试**
  断言 `NewApp().AppVersion() == "0.1.0"`。
- [ ] **Step 3: 运行测试确认失败**
  Run: `go test ./...`
  Expected: FAIL（`go.mod` / `NewApp` 不存在）。
- [ ] **Step 4: 创建 `go.mod`、`wails.json`、`main.go`、`app.go` 与 `frontend/` 最小骨架**
  - `main.go` 配置 Wails 窗口 `Title: "MLX 工作台"`、`Width: 1200`、`Height: 780`、`MinWidth: 980`、`MinHeight: 640`、`AssetServer` 嵌入 `frontend/dist`、macOS `TitleBarHiddenInset` 或协调标题栏。
  - `frontend/package.json` 引入 `vue`、`pinia`、`lucide-vue-next`、`typescript`、`vite`、`@vitejs/plugin-vue`、`vue-tsc`。
  - 安装依赖：`go mod tidy` 与 `pnpm --dir frontend install`。
  - `tokens.css` 写入全部「macOS 原生雾白」CSS 变量及基础排版（`tabular-nums` 工具类、等宽字体变量）。
- [ ] **Step 5: 验证 Go 测试与前端类型检查/构建**
  Run: `go test ./... && pnpm --dir frontend exec vue-tsc --noEmit && pnpm --dir frontend build`
  Expected: PASS（生成 `frontend/dist/`，零 TS/Go 错误）。
- [ ] **Step 6: 提交**
  Run: `git add . && git commit -m "chore: scaffold Wails v2 + Vue 3 + Go project"`

---

### Task 2: 核心基础层（配置路径、SQLite、中文错误翻译、硬件监控）

**Files:**
- Create: `internal/config/paths.go`
- Create: `internal/config/settings.go`
- Create: `internal/config/keychain.go`
- Create: `internal/db/db.go`
- Create: `internal/db/migrations/001_init.sql`
- Create: `internal/errorsx/errorsx.go`
- Create: `internal/sysmon/sysmon.go`
- Test: `internal/config/settings_test.go`
- Test: `internal/db/db_test.go`
- Test: `internal/errorsx/errorsx_test.go`
- Test: `internal/sysmon/sysmon_test.go`

**Interfaces:**
- Produces:
  - `config.Paths`: `AppSupportDir`, `DBPath`, `SettingsPath`, `ScriptsDir`, `RuntimeDir`, `MLXVenvDir`, `GGUFVenvDir`, `DefaultArtifactsDir`, `DefaultHFCacheDir`, `DatasetsDir(artifactsRoot string)`, `RunsDir(artifactsRoot string)`, `AdaptersDir(artifactsRoot string)`, `ExportsDir(artifactsRoot string)`; `func ResolvePaths() (config.Paths, error)` 与 `func EnsureDirs(p config.Paths) error`。
  - `config.Settings`: `HFEndpoint`（默认 `"https://hf-mirror.com"` 或 `"https://huggingface.co"`，首次向导可改，默认给 `"https://hf-mirror.com"` 标注国内镜像）、`PyPIMirror`（`"default"` | `"tsinghua"`）、`PythonInstallMirror`、`ArtifactsRoot`、`HFCacheDirs []string`、`CustomLlamaCPPDir`、`CustomUVPath`、`DefaultPort`（`8080`）、`OnboardingDone bool`；`Store.Load() (Settings, error)`、`Store.Save(Settings) error`。
  - `config.TokenStore`: `GetHFToken() (string, error)`、`SetHFToken(token string) error`、`DeleteHFToken() error`（优先调用 macOS `security` CLI 存 Keychain，失败退回 `0600` 权限 JSON 文件并返回来源标识 `"keychain"`/`"file"`）。
  - `db.Open(path string) (*db.DB, error)`（使用 `modernc.org/sqlite`，启用 `WAL` 与外键约束，执行嵌入的 `001_init.sql` 创建 spec 中全部 9 张表：`settings`、`models`、`datasets`、`training_runs`、`training_metrics`、`adapters`、`export_jobs`、`chat_sessions`、`chat_messages`）。
  - `errorsx.AppError{Code, UserMessage, RawDetail string}`、`func Translate(raw string) AppError`（覆盖 spec 要求的 8 类错误：非 Apple Silicon、网络/uv 超时、HF 401/403 gated、JSONL 解析/字段缺失、Metal/OOM、原生 `--export-gguf` 不支持架构、缺 `llama-quantize`/`convert_hf_to_gguf.py`、端口被占用）与 `func New(code, userMsg, raw string) AppError`。
  - `sysmon.Snapshot{Arch string, TotalMemBytes uint64, UsedMemBytes uint64, FreeDiskBytes uint64, TotalDiskBytes uint64, ChipName string}` 与 `func Read(diskPath string) (sysmon.Snapshot, error)`（调用 `sysctl` / `vm_stat` / `syscall.Statfs`）。

- [ ] **Step 1: 编写各包失败单元测试**
  - `settings_test.go`: 断言默认配置值、`Save`/`Load` 往返一致、Token 文件回退模式权限为 `0600`、修改 `ArtifactsRoot` 不改变 `MLXVenvDir` 与 `DBPath`。
  - `db_test.go`: 断言在 `t.TempDir()` 打开数据库、重复打开幂等、9 张表全部存在、外键约束生效、`datasets.parent_dataset_id` 与 `training_runs.parent_run_id` 可存空/关联值。
  - `errorsx_test.go`: 表驱动测试 8 类典型 stderr/错误字符串，断言返回非空 `Code` 和包含操作建议的中文 `UserMessage` 且保留 `RawDetail`。
  - `sysmon_test.go`: 断言在本机读取到 `Arch == "arm64"`、`TotalMemBytes > 0`、`FreeDiskBytes > 0`。
- [ ] **Step 2: 运行测试确认失败**
  Run: `go test ./internal/config ./internal/db ./internal/errorsx ./internal/sysmon`
  Expected: FAIL（包不存在）。
- [ ] **Step 3: 实现 `config`、`db`、`errorsx`、`sysmon`**
  仅用标准库 + `modernc.org/sqlite`；`001_init.sql` 通过 `//go:embed` 嵌入；`settings.json` 与回退 token 文件原子写入（写临时文件后 `os.Rename`）。
- [ ] **Step 4: 运行测试确认通过**
  Run: `go test -v ./internal/config ./internal/db ./internal/errorsx ./internal/sysmon`
  Expected: PASS。
- [ ] **Step 5: 提交**
  Run: `git add internal/config internal/db internal/errorsx internal/sysmon && git commit -m "feat: add config, sqlite migrations, error translator, and sysmon"`

---

### Task 3: 全局互斥任务管理器与嵌入 Python 脚本同步

**Files:**
- Create: `internal/task/manager.go`
- Create: `internal/task/process.go`
- Create: `python/embed.go`
- Create: `python/README.md`（说明三个辅助脚本职责，后续 Task 5/6/8 填充）
- Test: `internal/task/manager_test.go`
- Test: `internal/task/process_test.go`

**Interfaces:**
- Produces:
  - `task.Kind`: `KindTrain`, `KindFuse`, `KindExportGGUF`, `KindConvertMLX`, `KindServe`, `KindCompareEval`（互斥重任务），`KindDownload`, `KindEnvInstall`, `KindDatasetOp`（并行轻任务）。
  - `task.ActiveTask{ID, Kind, Title string, StartedAt time.Time, Progress float64, Message string}`。
  - `task.Event{Type string, TaskID string, Kind Kind, Payload any}`（回调 `func(Event)` 供 Task 11 桥接 Wails `EventsEmit`）。
  - `task.Manager`:
    - `func NewManager(emit func(Event)) *Manager`
    - `func (m *Manager) AcquireHeavy(kind Kind, title string, cancelFn func()) (taskID string, err error)`（若已有重任务运行，返回 `*ConflictError{Active ActiveTask}`，由 UI 区分 `Active.Kind == KindServe` 提示暂停 API 或提示终止当前重任务）
    - `func (m *Manager) ReleaseHeavy(taskID string)`
    - `func (m *Manager) StopActive(timeout time.Duration) error`（调用 `cancelFn` 并等待释放）
    - `func (m *Manager) Active() *ActiveTask`
    - `func (m *Manager) UpdateProgress(taskID string, progress float64, msg string)`
    - `func (m *Manager) AppendLog(taskID string, stream, line string)`（环形缓冲最近 2000 行并广播）
    - `func (m *Manager) Logs(taskID string) []LogLine`
  - `task.RunProcess(ctx context.Context, spec ProcessSpec, onLine func(stream, line string)) error`（设置 `SysProcAttr{Setpgid: true}`；按 `\n` 与 `\r` 分割实时输出；`ctx` 取消时先向负 PGID 发 `SIGINT`，2s 后发 `SIGTERM`，再 3s 后发 `SIGKILL`）。
  - `python.SyncScripts(destDir string) error`（`//go:embed *.py` 按 sha256 比对写入 `~/Library/Application Support/MLXWorkbench/scripts/`，版本号不一致或缺失时覆盖）。

- [ ] **Step 1: 编写并发互斥与进程组清理失败测试**
  - `manager_test.go`: 断言同时 `AcquireHeavy(KindTrain, ...)` 与 `AcquireHeavy(KindServe, ...)` 时第二个返回 `*ConflictError` 且带当前活跃任务；`StopActive` 后可成功获取新锁；并发启动轻任务无冲突。
  - `process_test.go`: 启动一个会 spawn 子睡眠进程的 `/bin/sh -c "sleep 30 & wait"`，触发 `ctx` 取消后验证整个进程组被终止且无残留子进程；验证 `\r` 刷新行被正确回调。
- [ ] **Step 2: 运行测试确认失败**
  Run: `go test ./internal/task`
  Expected: FAIL。
- [ ] **Step 3: 实现 `internal/task` 与 `python/embed.go`**
  确保 `ReleaseHeavy` 幂等且仅释放匹配 `taskID` 的锁；使用 `bufio.Scanner` 自定义 split 支持 `\r` 与 `\n` 并调大 buffer 至 `1 MB` 避免长 JSON 行截断。
- [ ] **Step 4: 运行测试确认通过（含 `-race`）**
  Run: `go test -race -v ./internal/task`
  Expected: PASS。
- [ ] **Step 5: 提交**
  Run: `git add internal/task python && git commit -m "feat: add mutex task manager, process-group runner, and script embedder"`

---

### Task 4: 环境自检、内置 `uv`、独立双 `.venv` 与诊断包

**Files:**
- Create: `internal/env/env.go`
- Create: `internal/env/uv.go`
- Create: `internal/env/llamacpp.go`
- Create: `internal/env/diagnostics.go`
- Test: `internal/env/env_test.go`
- Test: `internal/env/diagnostics_test.go`

**Interfaces:**
- Produces:
  - `env.Status`: `ArchSupported bool`, `Arch`, `ChipName string`, `TotalMemGB float64`, `FreeDiskGB float64`, `MemoryTier string`（`"8gb"`/`"16gb"`/`"24gb"`/`"32gb+"`）, `UVPath`, `UVSource string`（`"bundled"`/`"custom"`/`"system"`/`"missing"`）, `MLXVenvReady bool`, `MLXLMVersion`, `MLXVersion`, `PythonVersion string`, `LlamaQuantizePath`, `ConvertScriptPath string`, `GGUFVenvReady bool`, `OllamaPath string`。
  - `env.Service`:
    - `func NewService(paths config.Paths, settings *config.Store, tokens config.TokenStore, tasks *task.Manager) *Service`
    - `func (s *Service) Detect(ctx context.Context) (Status, error)`
    - `func (s *Service) EnsureMLXVenv(ctx context.Context, pypiMirror string, upgrade bool, onLog func(string)) error`（优先 `bundled` `uv`；必要时设置 `UV_PYTHON_INSTALL_MIRROR`；创建 `runtime/mlx-venv` 并安装 `mlx-lm[train]`、`huggingface_hub`、`transformers`、`pyyaml`）
    - `func (s *Service) EnsureGGUFVenv(ctx context.Context, pypiMirror string, convertScriptPath string, onLog func(string)) error`（独立创建 `runtime/gguf-venv`，优先按 `llama.cpp` 同目录 requirements 或 `gguf`、`torch`、`sentencepiece`、`transformers`、`protobuf`、`numpy`、`safetensors` 安装，不触碰 `mlx-venv`）
    - `func (s *Service) ExportDiagnosticsZip(destPath string, db *db.DB) error`（收集脱敏环境快照 + 最近日志 + 失败任务摘要，**绝不包含 HF Token 或 API Key**）。
  - `env.ResolveBundledUV(exePath string) string`（检查 `<App>.app/Contents/Resources/bin/uv` 是否存在且可执行）。
  - `env.FindLlamaCPP(customDir string, pathEnv string, brewPrefixes []string) (quantizePath, convertScript string)`（自动探测 `PATH`、`/opt/homebrew/bin`、`/opt/homebrew/opt/llama.cpp/libexec`、`customDir`）。

- [ ] **Step 1: 编写失败单元测试**
  - `env_test.go`: 断言 `MemoryTier` 分档边界（8/16/24/32+）、`ResolveBundledUV` 命中模拟 `.app/Contents/Resources/bin/uv`、`FindLlamaCPP` 在 Homebrew `libexec/` 布局和自定义目录下分别正确定位 `llama-quantize` 与 `convert_hf_to_gguf.py`、`uv` 命令参数构造正确包含 `tsinghua` 镜像 index URL 与 `UV_PYTHON_INSTALL_MIRROR`。
  - `diagnostics_test.go`: 模拟包含 `hf_secret_token_123` 的错误日志与设置，断言导出 `.zip` 后解压内容可正常解析且**不包含**该 token 字符串。
- [ ] **Step 2: 运行测试确认失败**
  Run: `go test ./internal/env`
  Expected: FAIL。
- [ ] **Step 3: 实现 `internal/env`**
  确保 `EnsureMLXVenv` / `EnsureGGUFVenv` 使用 `task.KindEnvInstall` 推流日志；当 `mlx-lm` 安装失败时经 `errorsx.Translate` 输出中文建议（如切换清华源）。
- [ ] **Step 4: 运行测试确认通过**
  Run: `go test -v ./internal/env`
  Expected: PASS。
- [ ] **Step 5: 提交**
  Run: `git add internal/env && git commit -m "feat: add environment detection, dual uv venv provisioning, and diagnostics export"`

---

### Task 5: 模型库、HF 搜索下载、本地扫描与 `mlx_lm.convert`

**Files:**
- Create: `python/hf_helper.py`
- Create: `internal/model/catalog.go`
- Create: `internal/model/scanner.go`
- Create: `internal/model/service.go`
- Test: `internal/model/scanner_test.go`
- Test: `internal/model/service_test.go`

**Interfaces:**
- Produces:
  - `python/hf_helper.py` 子命令：`search --query Q --limit N`、`download --repo-id R --cache-dir D`、`info --repo-id R`；全部从环境变量 `HF_ENDPOINT` 与 `HF_TOKEN` 读取镜像和令牌，stdout 输出单行 JSON（`{"event":"progress","downloaded":...,"total":...,"speed":...}` / `{"event":"done","path":...}` / `{"event":"error","message":...}`）。
  - `model.PresetModel{RepoID, Title, Family, Params, QuantBits, MinMemGB, Description, Tags}`（内置中文友好 `mlx-community` 轻量至 8B 推荐列表，标注推荐内存下限）。
  - `model.ModelRecord{ID, RepoID, LocalPath, ModelType, QuantBits, SizeBytes, Source, NativeGGUF bool, CreatedAt int64}`。
  - `model.Service`:
    - `func NewService(paths config.Paths, settings *config.Store, tokens config.TokenStore, db *db.DB, tasks *task.Manager, envSvc *env.Service) *Service`
    - `func (s *Service) Presets() []PresetModel`
    - `func (s *Service) SearchHF(ctx context.Context, query string, limit int) ([]HFModelItem, error)`
    - `func (s *Service) StartDownload(ctx context.Context, repoID string) (taskID string, err error)`（轻任务，不占 GPU 锁；预检磁盘；支持取消 `CancelDownload(taskID)`；完成后自动扫描登记）
    - `func (s *Service) ScanAndList(ctx context.Context) ([]ModelRecord, error)`（扫描 `settings.HFCacheDirs` 多根目录并合并 SQLite 中手动导入/融合产物，读取 `config.json` 判断 `model_type`、`quantization.bits` 与 `NativeGGUF`）
    - `func (s *Service) ImportLocal(dirPath string, alias string) (ModelRecord, error)`（校验 `config.json` + tokenizer + `*.safetensors`）
    - `func (s *Service) Delete(modelID string, deleteFiles bool) (affectedAdapters int, err error)`
    - `func (s *Service) StartConvert(ctx context.Context, req ConvertRequest) (taskID string, err error)`（重任务 `KindConvertMLX`，调 `mlx_lm.convert --hf-path ... --mlx-path ... -q --q-bits ...`）。
  - `model.IsNativeGGUFModelType(modelType string) bool`（`llama`、`mistral`、`mixtral` 返回 `true`，其余返回 `false`）。

- [ ] **Step 1: 编写覆盖 Review Focus #2 的失败测试**
  - `scanner_test.go`: 在 `t.TempDir()` 构造标准 HF 缓存布局（含真实 `blobs/` + `snapshots/<hash>/` 符号链接）、悬空符号链接、缺 `config.json` 或缺 `*.safetensors` 的残缺目录、`quantization: {"bits": 4}` 的 `qwen2` 与未量化 `llama` 目录；断言扫描器解引用成功、跳过悬空/残缺目录、正确计算 `SizeBytes`、`QuantBits`、`ModelType` 和 `NativeGGUF`。
  - `service_test.go`: 断言 `ImportLocal` 拒绝缺文件的目录、正常入库合法目录、`Delete` 能准确报告关联 `adapters` 数量、重复 `ScanAndList` 不产生重复行。
- [ ] **Step 2: 运行测试确认失败**
  Run: `go test ./internal/model`
  Expected: FAIL。
- [ ] **Step 3: 实现 `python/hf_helper.py` 与 `internal/model`**
  `hf_helper.py` 下载时使用 `huggingface_hub.snapshot_download` 并通过 tqdm 自定义 hook/字节轮询输出节流进度 JSON（每 ~300ms 一次），设置 `HF_HUB_DISABLE_TELEMETRY=1`。
- [ ] **Step 4: 运行测试确认通过（含 Python 语法检查）**
  Run: `go test -v ./internal/model && python3 -m py_compile python/hf_helper.py`
  Expected: PASS。
- [ ] **Step 5: 提交**
  Run: `git add python/hf_helper.py internal/model && git commit -m "feat: add model catalog, symlink-safe cache scanner, HF downloader, and mlx convert"`

---

### Task 6: 训练数据管理（JSONL 校验、切分、统计、模板预览、回流版本化）

**Files:**
- Create: `python/tokenizer_helper.py`
- Create: `internal/dataset/validator.go`
- Create: `internal/dataset/splitter.go`
- Create: `internal/dataset/service.go`
- Test: `internal/dataset/validator_test.go`
- Test: `internal/dataset/service_test.go`

**Interfaces:**
- Produces:
  - `python/tokenizer_helper.py` 子命令：`stats --model PATH --data-file FILE --max-seq INT`（输出 P50/P95/Max token 长度、超限条数 JSON）、`preview --model PATH --data-file FILE --limit 5`（按 `tokenizer.apply_chat_template` 渲染前 N 条 JSON）。
  - `dataset.LineError{Line int, Reason string, Raw string}`、`dataset.ValidationReport{FormatType string, TotalLines, ValidLines, BlankLines int, Errors []LineError, SampleRows []string}`。
  - `dataset.DatasetRecord{ID, Name, ParentDatasetID, DirPath, FormatType string, TrainCount, ValidCount, TestCount, PendingCount int, TokenStatsJSON, Status string, CreatedAt int64}`。
  - `dataset.Service`:
    - `func NewService(paths config.Paths, settings *config.Store, db *db.DB, envSvc *env.Service) *Service`
    - `func (s *Service) ValidateFile(path string) (ValidationReport, error)`（自动去除首行 UTF-8 BOM、兼容 CRLF、跳过空行、自动识别 `messages`/`text`/`prompt_completion`、拒绝混用不同 schema 或非字符串 `content`）
    - `func (s *Service) ImportSingleFile(name, srcPath string, trainPct, validPct, testPct int, seed int64, skipInvalid bool) (DatasetRecord, error)`（写入新不可变目录 `<artifactsRoot>/datasets/<id>/`，生成 `train.jsonl`、`valid.jsonl`、可选 `test.jsonl`）
    - `func (s *Service) ImportDirectory(name, dirPath string) (DatasetRecord, error)`（校验 `train.jsonl` 与 `valid.jsonl` 存在并复制或登记）
    - `func (s *Service) ExportCleanCopy(srcPath, destPath string) (kept, dropped int, err error)`
    - `func (s *Service) AppendPendingMessage(datasetID string, messages []ChatTurn) error`（**仅允许 `format_type == "messages"`**，否则返回中文错误；追加到 `pending.jsonl` 并原子递增 `pending_count`；绝不修改 `train.jsonl` / `valid.jsonl`）
    - `func (s *Service) MergePendingAsNewVersion(datasetID, newName string, trainPct, validPct, testPct int, seed int64) (DatasetRecord, error)`（汇总原 `train`+`valid`+`test`+`pending`，创建新不可变版本目录与 `parent_dataset_id`，清空原 `pending.jsonl` 并归零 `pending_count`）
    - `func (s *Service) CreateMessagesDataset(name string, initialMessages [][]ChatTurn) (DatasetRecord, error)`（供聊天回流时快速新建）
    - `func (s *Service) TokenStats(ctx context.Context, datasetID, modelPath string, maxSeq int) (TokenStats, error)`
    - `func (s *Service) PreviewChatTemplate(ctx context.Context, datasetID, modelPath string, limit int) ([]TemplatePreview, error)`
    - `func (s *Service) List() ([]DatasetRecord, error)`、`func (s *Service) Delete(id string, deleteFiles bool) error`。

- [ ] **Step 1: 编写覆盖 Review Focus #1 的失败测试**
  - `validator_test.go`: 测试带 UTF-8 BOM + `\r\n` + 空行 + 坏 JSON 行 + `messages` 中 `content` 为数字/缺失 + 混合 `text` 与 `messages` 的文件；断言 BOM 不破坏第 1 行解析、空行跳过但**错误行号严格等于文件真实 1-based 行号**、返回清晰中文原因。
  - `service_test.go`: 测试按 `90/10/0` 切分与随机种子可复现；测试 `AppendPendingMessage` 拒绝 `text` 数据集、对 `messages` 数据集不修改原 `train.jsonl` 的字节哈希；测试 `MergePendingAsNewVersion` 生成新 `ID`、`parent_dataset_id` 指向旧 ID、新总数等于原总数+待合并数、旧 `pending_count` 归零。
- [ ] **Step 2: 运行测试确认失败**
  Run: `go test ./internal/dataset`
  Expected: FAIL。
- [ ] **Step 3: 实现 `python/tokenizer_helper.py` 与 `internal/dataset`**
  单文件切分支持 `bufio.Scanner` 10 MB 行缓冲，使用 `math/rand` + 指定 seed 洗牌索引写入。
- [ ] **Step 4: 运行测试确认通过**
  Run: `go test -v ./internal/dataset && python3 -m py_compile python/tokenizer_helper.py`
  Expected: PASS。
- [ ] **Step 5: 提交**
  Run: `git add python/tokenizer_helper.py internal/dataset && git commit -m "feat: add JSONL validator, splitter, tokenizer preview, and versioned pending merge"`

---

### Task 7: 微调训练引擎（参数预设、内存估算、指标解析、断点续训）

**Files:**
- Create: `internal/train/config.go`
- Create: `internal/train/parser.go`
- Create: `internal/train/service.go`
- Test: `internal/train/parser_test.go`
- Test: `internal/train/config_test.go`
- Test: `internal/train/service_test.go`

**Interfaces:**
- Produces:
  - `train.RunConfig`: `Name`, `BaseModelID`, `DatasetID`, `Mode` (`"lora"`/`"dora"`/`"qlora"`), `Iters`, `BatchSize`, `LearningRate float64`, `MaxSeqLength`, `NumLayers`, `LoRARank`, `LoRAScale float64`, `LoRADropout float64`, `GradCheckpoint bool`, `MaskPrompt bool`, `StepsPerReport`, `StepsPerEval`, `SaveEvery`, `ValBatches`, `Seed int`, `ParentRunID`, `ParentCheckpoint string`。
  - `train.MemoryEstimate{MinGB, MaxGB float64, UsageRatio float64, Level string, Advice string}`（`Level`: `"ok"` / `"warn"` >= 75% / `"danger"` >= 90%）。
  - `train.MetricPoint{Step int, Split string, Loss float64, LR float64, ItPerSec float64, TokPerSec float64, PeakMemGB float64}`。
  - `func RecommendPreset(preset string, totalMemGB float64, quantBits int, modelSizeBytes int64, trainCount int) RunConfig`（`preset`: `"conservative"`/`"balanced"`/`"quality"`，并按 `trainCount` 提供 `iters` 建议）。
  - `func EstimateMemory(cfg RunConfig, modelSizeBytes int64, quantBits int, totalMemGB float64) MemoryEstimate`。
  - `func BuildYAML(modelPath, dataDir, adapterDir string, cfg RunConfig) ([]byte, error)`（严格对齐 `mlx_lm.lora -c` 字段：`model`, `data`, `train: true`, `fine_tune_type`, `iters`, `batch_size`, `learning_rate`, `max_seq_length`, `num_layers`, `lora_parameters`, `grad_checkpoint`, `mask_prompt`, `steps_per_report`, `steps_per_eval`, `save_every`, `val_batches`, `seed`, `adapter_path`, 及可选 `resume_adapter_file`）。
  - `func ParseMetricLine(line string) (MetricPoint, bool)`（兼容多种 `mlx_lm.lora` 输出格式与大小写/可选字段，例如含/不含 `Peak mem`、`Tokens/sec`、`Val loss`、`Train loss`）。
  - `train.Service`: `Start(ctx, cfg) (runID string, err error)`（重任务 `KindTrain`；若 `ParentCheckpoint != ""` **始终创建新 `runID` 与新 `adapter_dir`** 并记录 `parent_run_id`/`parent_checkpoint`）、`Stop() error`、`ListRuns() ([]TrainingRunRecord, error)`、`GetMetrics(runID string) ([]MetricPoint, error)`、`DeleteRun(runID string, deleteFiles bool) error`。

- [ ] **Step 1: 编写覆盖 Review Focus #3 解析部分的失败测试**
  - `parser_test.go`: 喂入至少 6 种真实/变体 `mlx_lm.lora` 行（标准 Train、Val、无 Peak mem、有 `\r`、纯文本日志、带科学计数法 `Learning Rate 1.250e-05`），断言准确解析数值且非指标行返回 `false`。
  - `config_test.go`: 断言 `16 GB` 下 `7B 4bit` 模型 `balanced` 预设合理、`EstimateMemory` 在大 `batch_size` / 关 `grad_checkpoint` 时升至 `"warn"`/`"danger"`、`BuildYAML` 可被 `yaml.Unmarshal` 正确解析且续训包含 `resume_adapter_file`。
  - `service_test.go`: 断言续训生成新 `runID`、写入新 `adapter_dir`、不覆盖父目录且写入 SQLite `parent_run_id`。
- [ ] **Step 2: 运行测试确认失败**
  Run: `go test ./internal/train`
  Expected: FAIL。
- [ ] **Step 3: 实现 `internal/train`**
  `qlora` 模式映射到 `fine_tune_type: "lora"`（使用量化底座运行）；训练结束自动扫描 `adapter_dir` 下生成的 `adapters.safetensors` 与 `0000*_adapters.safetensors` 并登记进 `adapters` 表；失败时经 `errorsx.Translate` 写入 `error_summary`。
- [ ] **Step 4: 运行测试确认通过**
  Run: `go test -v ./internal/train`
  Expected: PASS。
- [ ] **Step 5: 提交**
  Run: `git add internal/train && git commit -m "feat: add LoRA training presets, memory estimator, metric parser, and forked resume"`

---

### Task 8: LoRA 管理、顺序对比测试与融合为独立 MLX 模型

**Files:**
- Create: `python/compare_helper.py`
- Create: `internal/adapter/service.go`
- Test: `internal/adapter/service_test.go`

**Interfaces:**
- Produces:
  - `python/compare_helper.py`: 单次加载生成脚本 `--model PATH [--adapter PATH] --system S --prompt P --temp T --max-tokens M`，输出单行 JSON `{"event":"result","text":...,"reasoning":...,"duration_ms":...,"tok_per_sec":...}`。
  - `adapter.CheckpointInfo{Filename, FullPath string, Step int, SizeBytes int64, IsFinal bool}`。
  - `adapter.AdapterRecord{ID, Name, RunID, BaseModelID, BaseModelName, AdapterPath, BestCheckpoint, Notes string, SizeBytes int64, Checkpoints []CheckpointInfo, CreatedAt int64}`。
  - `adapter.CompareResult{BaseText, BaseReasoning string, BaseDurationMs int64, BaseTokPerSec float64, AdapterText, AdapterReasoning string, AdapterDurationMs int64, AdapterTokPerSec float64}`。
  - `adapter.Service`:
    - `func NewService(paths config.Paths, settings *config.Store, db *db.DB, tasks *task.Manager, envSvc *env.Service, modelSvc *model.Service) *Service`
    - `func (s *Service) List() ([]AdapterRecord, error)`
    - `func (s *Service) ImportExternal(name, baseModelID, dirPath, notes string) (AdapterRecord, error)`（校验存在 `adapters.safetensors` 或 `0000*_adapters.safetensors` + `adapter_config.json`）
    - `func (s *Service) UpdateMeta(id, name, notes string) error`
    - `func (s *Service) DeleteCheckpoint(id, filename string) error`
    - `func (s *Service) DeleteAdapter(id string, deleteFiles bool) error`
    - `func (s *Service) CompareBaseVsLoRA(ctx context.Context, req CompareRequest, onStage func(string)) (CompareResult, error)`（重任务 `KindCompareEval`，**严格顺序执行**：先基座完成后释放进程，再加载基座+Adapter，回调阶段文本）
    - `func (s *Service) StartFuse(ctx context.Context, req FuseRequest) (jobID string, err error)`（重任务 `KindFuse`，调用 `mlx_lm.fuse --model ... --adapter-path ... --save-path ... [--dequantize]`，完成后登记入 `models` 表且 `source="fused"`）。

- [ ] **Step 1: 编写失败单元测试**
  - `service_test.go`: 断言检查点列表按 step 排序且识别 `adapters.safetensors` 为 `IsFinal`；导入缺 `adapter_config.json` 的目录返回中文错误；`UpdateMeta` 修改名称与备注；`DeleteCheckpoint` 删除指定文件且不误删其它检查点。
- [ ] **Step 2: 运行测试确认失败**
  Run: `go test ./internal/adapter`
  Expected: FAIL。
- [ ] **Step 3: 实现 `python/compare_helper.py` 与 `internal/adapter`**
  若用户选择非 final checkpoint（如 `0000200_adapters.safetensors`）做融合或对比，创建一个只含 `adapter_config.json` 与指向目标权重的软链接的临时目录作为 `--adapter-path`（用完清理），兼容 `mlx_lm.fuse` / `generate` 对目录结构的要求。
- [ ] **Step 4: 运行测试确认通过**
  Run: `go test -v ./internal/adapter && python3 -m py_compile python/compare_helper.py`
  Expected: PASS。
- [ ] **Step 5: 提交**
  Run: `git add python/compare_helper.py internal/adapter && git commit -m "feat: add LoRA adapter management, sequential base-vs-LoRA compare, and MLX fuse"`

---

### Task 9: GGUF 导出流水线、磁盘预检与 Ollama Modelfile

**Files:**
- Create: `internal/export/planner.go`
- Create: `internal/export/service.go`
- Test: `internal/export/planner_test.go`
- Test: `internal/export/service_test.go`

**Interfaces:**
- Produces:
  - `export.TargetFormat`: `"f16"`, `"q8_0"`, `"q5_k_m"`, `"q4_k_m"`, `"q4_0"`。
  - `export.Plan{Route string, NeedsDequantize, NeedsLlamaCPP, NeedsGGUFVenv bool, EstTempBytes, EstFinalBytes, PeakDiskBytes int64, Warnings []string}`（`Route`: `"native_f16"` | `"llama_cpp"`）。
  - `func BuildPlan(modelType string, quantBits int, modelSizeBytes int64, target TargetFormat, llamaReady, ggufVenvReady bool) Plan`。
  - `func CheckDiskSpace(freeBytes, peakBytes int64) error`（预留 10% 安全缓冲，不足返回含「预计需要 X GB / 当前剩余 Y GB」的中文 `errorsx.AppError`）。
  - `func BuildModelfile(ggufPath, modelType, systemPrompt string) string`。
  - `export.Service`:
    - `func NewService(paths config.Paths, settings *config.Store, db *db.DB, tasks *task.Manager, envSvc *env.Service) *Service`
    - `func (s *Service) PreviewPlan(req ExportRequest) (Plan, error)`
    - `func (s *Service) StartExport(ctx context.Context, req ExportRequest) (jobID string, err error)`（重任务 `KindExportGGUF`；在 `defer` 中当 `req.CleanupTemp` 为真时无论成功/失败/取消都清理临时 FP16 目录与临时 F16 `.gguf`）
    - `func (s *Service) WriteModelfile(ggufPath, modelType, systemPrompt string) (string, error)`
    - `func (s *Service) ImportToOllama(ctx context.Context, modelName, modelfilePath string) error`
    - `func (s *Service) ListJobs() ([]ExportJobRecord, error)`。

- [ ] **Step 1: 编写覆盖 Review Focus #4 的失败测试**
  - `planner_test.go`: 断言 `llama` + `f16` 走 `native_f16`、`llama` + `q4_k_m` 走 `llama_cpp`、`qwen2` + `f16` 走 `llama_cpp`、`gemma2` + `q8_0` 走 `llama_cpp`；量化底座均标记 `NeedsDequantize: true` 且峰值空间按 FP16 体积倍数估算；`CheckDiskSpace` 在空间不足时返回含 GB 数字的中文错误。
  - `service_test.go`: 用注入的假 runner 模拟在 `convert_hf_to_gguf.py` 步骤失败或 `ctx` 取消，断言 `CleanupTemp: true` 时临时目录被彻底删除、目标目录不留半成品 `.gguf` 且 `export_jobs` 状态为 `failed`/`stopped`；断言 `CleanupTemp: false` 时保留临时目录；断言 `BuildModelfile` 含正确 `FROM` 行。
- [ ] **Step 2: 运行测试确认失败**
  Run: `go test ./internal/export`
  Expected: FAIL。
- [ ] **Step 3: 实现 `internal/export`**
  支持将运行命令器抽象为接口方便测试；`llama_cpp` 路径严格按「可选 fuse --dequantize → `gguf-venv/bin/python convert_hf_to_gguf.py --outtype f16` → 如非 f16 则 `llama-quantize <in> <out> <LEVEL>`」顺序执行并上报阶段进度（0–35% / 35–70% / 70–95% / 95–100%）。
- [ ] **Step 4: 运行测试确认通过**
  Run: `go test -v ./internal/export`
  Expected: PASS。
- [ ] **Step 5: 提交**
  Run: `git add internal/export && git commit -m "feat: add GGUF export planner, dual-route pipeline, cleanup guard, and Modelfile generator"`

---

### Task 10: API 服务托管（含 API Key 代理）与流式聊天存储

**Files:**
- Create: `internal/server/proxy.go`
- Create: `internal/server/service.go`
- Create: `internal/server/think.go`
- Create: `internal/server/chat_store.go`
- Test: `internal/server/proxy_test.go`
- Test: `internal/server/think_test.go`
- Test: `internal/server/chat_store_test.go`

**Interfaces:**
- Produces:
  - `server.ServerConfig`: `ModelID`, `AdapterID`, `Checkpoint`, `Host`（`"127.0.0.1"` 或 `"0.0.0.0"`）, `Port int`, `APIKey string`, `DefaultTemp float64`, `DefaultTopP float64`, `DefaultMaxTokens int`。
  - `server.Status`: `Running bool`, `State` (`"stopped"`/`"starting"`/`"running"`/`"failed"`), `Host`, `Port int`, `ModelLabel string`, `PID int`, `StartedAt int64`, `HasAPIKey bool`, `ErrorMessage string`。
  - `server.NewAuthProxy(targetURL string, apiKey string) http.Handler`（当 `apiKey != ""` 时校验 `Authorization: Bearer <apiKey>` 恒定时间比对，失败返回 `401` + OpenAI 风格 JSON 错误；流式响应支持 `http.Flusher` 与上游取消透传）。
  - `server.SplitThinking(raw string) (reasoning, content string)`（解析 `<think>...</think>`，兼容流式未闭合 `<think>` 块）。
  - `server.Service`: `Start(ctx, cfg) error`（重任务 `KindServe`；先检测对外端口是否空闲，失败立即报中文端口占用错误；内部 `mlx_lm.server` 绑定 `127.0.0.1:<随机空闲端口>` 并轮询 `/v1/models` 就绪；对外监听用户端口转发）、`Stop() error`、`GetStatus() Status`、`Snippets() CodeSnippets`（返回 `curl` 与 Python `openai` SDK 示例）、`SendChatStream(ctx, req, onDelta)`（消费托管服务 SSE，实时回调 delta/reasoning，记录 `ttft_ms` 与 `tok_per_sec` 并写入 `chat_messages`）、`StopChat()`；以及会话 CRUD（`ListSessions`, `CreateSession`, `RenameSession`, `DeleteSession`, `ListMessages`, `ClearSession`）。

- [ ] **Step 1: 编写覆盖 Review Focus #5 的失败测试**
  - `proxy_test.go`: 使用 `httptest.Server` 模拟 SSE 上游，测试缺失/错误 `Bearer` token 返回 `401` JSON；正确 token 正常逐块透传 SSE；客户端取消请求后上游 handler 的 `r.Context().Done()` 触发；检测已监听端口返回 `errorsx` 的端口占用错误。
  - `think_test.go`: 测试完整 `<think>思路</think>答案`、无 think 标签、未闭合流式 `<think>思路一半`。
  - `chat_store_test.go`: 测试会话创建/重命名/消息按序读/级联删除。
- [ ] **Step 2: 运行测试确认失败**
  Run: `go test ./internal/server`
  Expected: FAIL。
- [ ] **Step 3: 实现 `internal/server`**
  若 `Port` 为 `0` 或被占用，`net.Listen("tcp", addr)` 失败即立刻返回翻译后的中文报错；当 `APIKey == ""` 时代理同样工作但不强制鉴权，并支持 CORS 预检（方便本地 OpenWebUI/调试页面接入）。
- [ ] **Step 4: 运行测试确认通过（含 `-race`）**
  Run: `go test -race -v ./internal/server`
  Expected: PASS。
- [ ] **Step 5: 提交**
  Run: `git add internal/server && git commit -m "feat: add managed mlx_lm.server, auth SSE proxy, think parser, and chat store"`

---

### Task 11: Wails RPC 绑定、事件桥接与前端状态层

**Files:**
- Modify: `app.go`
- Modify: `main.go`
- Create: `frontend/src/lib/wails.ts`
- Create: `frontend/src/stores/app.ts`
- Create: `frontend/src/stores/env.ts`
- Create: `frontend/src/stores/tasks.ts`
- Create: `frontend/src/stores/models.ts`
- Create: `frontend/src/stores/datasets.ts`
- Create: `frontend/src/stores/train.ts`
- Create: `frontend/src/stores/chat.ts`
- Test: `app_test.go`

**Interfaces:**
- Produces:
  - `app.go` 中初始化全部后端服务并暴露分组 RPC 方法（`Env*`、`Settings*`、`SelectDirectory` / `SelectFile` / `SaveFile` / `RevealInFinder`、`Model*`、`Dataset*`、`Train*`、`Adapter*`、`Export*`、`Server*`、`Chat*`、`Task*`、`SysSnapshot`），在 `startup(ctx)` 中同步 `python.SyncScripts`、启动 `sysmon` 每 2 秒推送 `sys:stats` 事件，在 `shutdown(ctx)` 中停止活跃子进程与 API 服务。
  - Wails 事件名约定：`sys:stats`、`task:event`、`task:log`、`train:metric`、`download:progress`、`server:status`、`chat:delta`、`chat:done`、`chat:error`。
  - `frontend/src/lib/wails.ts`：强类型封装 Wails `runtime` 与生成绑定 `wailsjs/go/main/App`，提供在无 Wails 上下文时安全降级的提示。

- [ ] **Step 1: 补充 `app_test.go` 集成冒烟测试**
  断言在临时 `paths` 下 `App.InitWithPaths(...)` 能正常完成数据库迁移、脚本同步、返回初始 `Settings` 与 `SysSnapshot`，且 `Shutdown` 不 panic。
- [ ] **Step 2: 运行测试确认失败**
  Run: `go test -run TestAppInit .`
  Expected: FAIL。
- [ ] **Step 3: 完善 `app.go`、`main.go`（绑定 `OnStartup` / `OnBeforeClose` / `OnShutdown`）并生成/检查 Wails 绑定**
  `OnBeforeClose` 在仍有重任务运行时调用原生对话框二次确认是否停止任务并退出（避免直接杀掉跑了几小时的训练）。
- [ ] **Step 4: 创建 `frontend/src/lib/wails.ts` 与 Pinia stores**
  Run: `go test ./... && wails generate module`
  Expected: `go test` PASS，生成 `frontend/wailsjs/`。
- [ ] **Step 5: 检查前端类型并提交**
  Run: `pnpm --dir frontend exec vue-tsc --noEmit`
  Expected: PASS。
  Run: `git add app.go main.go app_test.go frontend/src/lib frontend/src/stores frontend/wailsjs && git commit -m "feat: wire Wails RPC bindings, event bus, lifecycle hooks, and Pinia stores"`

---

### Task 12: Vue 3 桌面界面（「macOS 原生雾白」全套 7 页 + 首次向导）

**Files:**
- Modify: `frontend/src/App.vue`
- Create: `frontend/src/styles/app.css`
- Create: `frontend/src/components/Sidebar.vue`
- Create: `frontend/src/components/MemoryMeter.vue`
- Create: `frontend/src/components/ErrorCard.vue`
- Create: `frontend/src/components/LogPanel.vue`
- Create: `frontend/src/components/LossChart.vue`
- Create: `frontend/src/components/MutexModal.vue`
- Create: `frontend/src/components/OnboardingWizard.vue`
- Create: `frontend/src/views/ModelsView.vue`
- Create: `frontend/src/views/DatasetsView.vue`
- Create: `frontend/src/views/TrainView.vue`
- Create: `frontend/src/views/AdaptersView.vue`
- Create: `frontend/src/views/ExportView.vue`
- Create: `frontend/src/views/ApiChatView.vue`
- Create: `frontend/src/views/SettingsView.vue`

**Interfaces:**
- Consumes: Task 11 中的 `stores/*` 与 `lib/wails.ts` 全部方法/事件。
- Produces: 完整中文「macOS 原生雾白」界面（无英文残留按钮/提示、所有重任务冲突弹出 `MutexModal` 区分 `serve` 暂停确认与重任务终止确认、所有报错走 `ErrorCard` 折叠原始详情）。

- [ ] **Step 1: 实现布局外壳、公共组件与首次启动向导**
  - `Sidebar.vue`: 固定 `216px` 宽、顶部品牌 `MLX 工作台` +  macOS 窗口控制区留白、7 个导航项、底部 `MemoryMeter.vue`（显示已用/总 GB + 当前活跃重任务徽标与快捷跳转）。
  - `LossChart.vue`: 自绘响应式 SVG 双折线（Train 钴蓝 `#0a66d6` 实线 + Val 灰蓝虚线，支持 hover 查看具体 `step / loss / lr`），无重型第三方图表体积负担。
  - `OnboardingWizard.vue`: 当 `!settings.onboardingDone` 或 `!env.archSupported` / `!env.mlxVenvReady` 时引导用户走「硬件检测 → 镜像源选择 → 一键安装 `mlx-venv` → 完成」，全程实时滚动日志。
- [ ] **Step 2: 实现前 3 个核心业务页（模型、数据、训练）**
  - `ModelsView.vue`: Tab 切换「本地模型库」「推荐与搜索」「下载队列」「HF 转 MLX」；展示原生 GGUF 兼容性徽标与磁盘预检提示。
  - `DatasetsView.vue`: 拖入/选择 JSONL、错误行号表格与导出合法副本、比例切分、Token 分布与超长占比、Chat Template 渲染预览、待合并 `pending_count` 徽标与「合并并生成新版本数据集」。
  - `TrainView.vue`: 预设档位按钮、完整参数表单、实时内存估算警告条、Loss 曲线、日志流、停止按钮及「从检查点继续训练（创建新任务）」入口。
- [ ] **Step 3: 实现后 4 个业务页（LoRA 管理、导出 GGUF、API 与聊天、环境设置）**
  - `AdaptersView.vue`: Adapter 列表、备注重命名、检查点管理、「Base vs LoRA 同屏对比」面板（标注顺序执行阶段）、融合为独立 MLX 模型弹窗。
  - `ExportView.vue`: 路径判定卡片（自动标注 `原生 F16` 或 `通用 llama.cpp 转换+量化`）、缺失 `llama.cpp` 或 `gguf-venv` 时原位引导与一键安装转换依赖、峰值空间预检、临时文件清理勾选（默认开）、导出完成后一键生成 Ollama `Modelfile` / 导入 Ollama。
  - `ApiChatView.vue`: 顶部 API 服务控制栏（模型/LoRA、端口、Host 局域网开关与安全提醒、API Key、状态/复制 `curl` & Python 示例）；下方左右分栏「会话列表 + 流式聊天」，支持 System Prompt、采样预设、`<think>` 折叠、TTFT/tok/s、停止生成与每条回复「修正并加入训练集」弹窗（仅允许选/建 `messages` 数据集）。
  - `SettingsView.vue`: 硬件与双 `.venv` 状态/升级、HF 镜像与 Token、`llama.cpp` 路径、产物根与 HF 缓存根（明确提示「仅对新项生效」）、导出脱敏诊断包。
- [ ] **Step 4: 验证前端类型检查、生产构建与 Go 构建**
  Run: `pnpm --dir frontend exec vue-tsc --noEmit && pnpm --dir frontend build && go build ./...`
  Expected: PASS（零错误）。
- [ ] **Step 5: 提交**
  Run: `git add frontend/src && git commit -m "feat: implement macOS native fog-white Vue 3 UI views and onboarding wizard"`

---

### Task 13: 打包脚本（内置 `uv`、`.dmg`）、许可声明与全量验证

**Files:**
- Create: `scripts/package-dmg.sh`
- Create: `THIRD_PARTY_NOTICES.md`
- Create: `README.md`
- Modify: `.gitignore`（确认忽略临时打包输出）

**Interfaces:**
- Produces:
  - `scripts/package-dmg.sh`: 接受本地 `UV_BIN`（或提示下载官方 `uv-aarch64-apple-darwin.tar.gz` 放入 `packaging-bin/`），执行 `wails build -platform darwin/arm64 -clean`，复制 `uv` 至 `build/bin/MLX 工作台.app/Contents/Resources/bin/uv` 并 `chmod +x`，附带 `THIRD_PARTY_NOTICES.md`，使用 `hdiutil create` 生成 `build/bin/MLX-Workbench-arm64.dmg`（附带 `/Applications` 快捷链接）。
  - `README.md`: 包含开发环境运行命令、`.dmg` 打包步骤、未公证 macOS 应用首次打开指引（右键打开 / `xattr -dr com.apple.quarantine`）、`llama.cpp` 按需安装说明、已验证的 16 GB Apple Silicon 推荐用法。

- [ ] **Step 1: 编写 `scripts/package-dmg.sh`、`THIRD_PARTY_NOTICES.md`、`README.md`**
  确保 `THIRD_PARTY_NOTICES.md` 列明 Wails (MIT)、`modernc.org/sqlite` (BSD-3)、Vue 3 / Pinia / Vite / Lucide (MIT)、`uv` (Apache 2.0 / MIT)、`mlx-lm` (MIT)。
- [ ] **Step 2: 赋予执行权限并做脚本语法检查**
  Run: `chmod +x scripts/package-dmg.sh && bash -n scripts/package-dmg.sh`
  Expected: PASS。
- [ ] **Step 3: 运行全量静态检查、单测与 Wails `.app` 构建验证**
  Run: `go vet ./... && go test -race ./... && pnpm --dir frontend exec vue-tsc --noEmit && pnpm --dir frontend build && wails build -platform darwin/arm64`
  Expected: PASS，产物位于 `build/bin/` 下（若本机有下载好的 `uv` 则一并验证内置流程；未下载时在最终汇报中如实说明 `package-dmg.sh` 已完成语法校验但未实际拉取 `uv` 包）。
- [ ] **Step 4: 提交**
  Run: `git add scripts/package-dmg.sh THIRD_PARTY_NOTICES.md README.md .gitignore && git commit -m "chore: add darwin/arm64 dmg packaging script, notices, and user docs"`

---

## Self-Review 核对结果
- **Spec 覆盖**：第 1–8 节全部需求（首次向导与内置 `uv`、国内镜像/Keychain Token、双 `.venv` 与 `llama.cpp` 按需引导、模型下载/多根扫描/转换、JSONL 校验/切分/模板预览/`pending.jsonl` 版本合并、LoRA/QLoRA/DoRA 预设/内存估算/曲线/分叉续训、Adapter 管理/顺序对比/融合、双路径 GGUF 导出/磁盘预检/临时清理/Modelfile、托管 API Key 代理/流式聊天/`<think>` 折叠/回流、统一内存互斥与中文报错翻译、`.dmg` 打包与 Gatekeeper 说明）均已落入 Task 1–13。
- **Review Focus 覆盖**：5 项高频边界场景分别在 Task 6、Task 5、Task 3/7、Task 9、Task 10 明确配有对应测试步骤。
- **类型与命名一致**：`config.Paths`、`config.Store`、`config.TokenStore`、`task.Manager`、`env.Service`、`model.Service`、`dataset.Service`、`train.Service`、`adapter.Service`、`export.Service`、`server.Service` 与 `app.go` 边界保持一致。
