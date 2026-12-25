# TuneDesk 重命名设计方案（方案 C：最小改动）

- **日期**：2026-12-25
- **规模**：小型改动（仅调整用户可见文案、产品元数据与打包展示名）
- **决策状态**：已确认（用户已批准执行并要求替换本机旧软件、删除旧版）

## 意图与背景

软件最初命名为「MLX 工作台（`MLX Workbench` / `mlx-workbench`）」，面向 Apple Silicon `mlx-lm`。目前项目已扩展为支持 macOS 与 Windows 的跨平台本地大模型微调桌面应用（涵盖模型下载、数据集、本地 RAG 知识库、LoRA/DoRA/QLoRA 微调、LoRA 融合、GGUF 导出与 API/聊天）。为摆脱对 MLX 单一平台的命名绑定，将其重新命名为 **TuneDesk**。

## 目标 / 非目标 / 反目标

- **目标**：将所有用户可见的产品展示名称、窗口标题、关于信息、应用显示文件名（`.app` / `.exe`）及文档说明统一更新为 **TuneDesk**，并同步将过于狭隘的「Apple Silicon mlx-lm 桌面微调工作台」描述修正为跨平台表述。
- **非目标**：不修改 Go 模块名、前端包名、安装器/DMG/诊断导出文件名、应用数据目录、钥匙串服务名、工作区根目录（`mlx-lm客户端`）及历史设计/计划文档。
- **反目标**：不破坏现有用户的本地数据库、虚拟环境（`mlx-venv` / `torch-venv` / `kb-venv`）、模型缓存与 Hugging Face Token 读取路径；不修改 Wails `name` 导致 macOS `CFBundleIdentifier` 或安装器脚本路径失效。

## 约束条件

- 沿用现有 `build/appicon.png`（蓝底双收敛曲线绿点图标，不含旧品牌文字）。
- `wails.json` 中 `"name": "mlx-workbench"` 保持不变，因此：
  - Wails macOS 构建中间产物仍为 `build/bin/mlx-workbench.app`；
  - `CFBundleIdentifier` 仍为 `com.wails.mlx-workbench`；
  - Windows NSIS 安装器产物仍为 `build/bin/mlx-workbench-amd64-installer.exe`。
- `wails.json` 中 `"outputfilename": "TuneDesk"` 会使二进制可执行文件名变为 `Contents/MacOS/TuneDesk`（macOS）与 `TuneDesk.exe`（Windows），NSIS 模板通过 `${INFO_PRODUCTNAME}` 与 `${PRODUCT_EXECUTABLE}` 自动同步快捷方式和安装目录名。

## 方案对比（Approaches）

| 方案 | 范围 | 取舍 | 结论 |
| --- | --- | --- | --- |
| A：品牌与安装包全改，保留旧数据目录/钥匙串兼容 | 展示层 + 构建/安装包名，保留 `MLXWorkbench` 目录与钥匙串名 | 不丢老数据，但代码/目录保留旧名 | 未选 |
| B：从里到外彻底统一为 `TuneDesk` / `tunedesk` | 含 `go.mod`、import、数据目录、钥匙串全部改名 | 最彻底，但本机已有环境需迁移或重配 | 未选 |
| **C：仅改界面文案和产品名（最小改动）** | 仅用户可见展示层、`productName`、`outputfilename`、打包展示名与文档 | 改动面最小、零兼容性风险；代价是安装包/DMG 文件名与内部标识仍为 `mlx-workbench` | **已选** |

## 选定改动清单

### 1. 构建元数据与主程序
- `wails.json`：
  - `"outputfilename"`: `"TuneDesk"`
  - `"author.name"`: `"TuneDesk"`
  - `"info.productName"`: `"TuneDesk"`
  - `"info.comments"`: `"跨平台本地大模型微调桌面工作台"`
  - 保留 `"name": "mlx-workbench"`
- `main.go`：
  - `Title`: `"TuneDesk"`
  - `Mac.About.Title`: `"TuneDesk"`
  - `Mac.About.Message`: `"跨平台本地大模型微调桌面工作台 v" + appVersion`
- `app.go`：
  - 初始化错误弹窗 `Title`: `"TuneDesk 初始化失败"`

### 2. 前端界面文案
- `frontend/index.html`：`<title>TuneDesk</title>`
- `frontend/src/components/Sidebar.vue`：品牌 `alt` 与 `.brand-name` 改为 `TuneDesk`
- `frontend/src/components/OnboardingWizard.vue`：欢迎标题改为 `欢迎使用 TuneDesk`（macOS / Windows 统一）
- `frontend/src/App.vue`：向导完成提示改为 `环境准备完成，欢迎使用 TuneDesk`（macOS / Windows 统一）
- `frontend/src/styles/app.css`：顶部注释改为 `/* TuneDesk — macOS 原生雾白公共组件样式 */`
- 保留 `frontend/src/views/SettingsView.vue` 中诊断包默认文件名 `mlx-workbench-diagnostics-YYYY-MM-DD.zip`（遵循方案 C 不改内部/产物标识）

### 3. 打包脚本与文档
- `scripts/package-dmg.sh`：注释与 `APP_NAME="TuneDesk"`（使暂存应用名为 `TuneDesk.app`、DMG 卷标为 `TuneDesk`）；保留 `APP_BUNDLE=".../mlx-workbench.app"` 与 `DMG_NAME="MLX-Workbench-arm64.dmg"`。
- `scripts/package-windows.sh`：顶部注释改为 `TuneDesk`；输出提示中的 `mlx-workbench.exe` 修正为 `TuneDesk.exe`（与 `outputfilename` 一致）；保留 `INSTALLER_PATH=".../mlx-workbench-amd64-installer.exe"`。
- `build/windows/installer/project.nsi`：顶部注释改为 `TuneDesk（mlx-workbench）`，保留 `%LOCALAPPDATA%\MLXWorkbench` 说明注释。
- `README.md`：标题、平台介绍、`Contents/MacOS/TuneDesk`、`TuneDesk.app`、`TuneDesk.exe` 等用户可见表述更新为 `TuneDesk`；保留 `mlx-workbench.app`、`MLX-Workbench-arm64.dmg`、`mlx-workbench-amd64-installer.exe`、`MLXWorkbench` 数据目录路径。
- `THIRD_PARTY_NOTICES.md`：正文首句改为 `**TuneDesk（mlx-workbench）**`，保留安装器文件名说明。

### 4. 明确保持不变
- `go.mod` 与所有 Go 文件 import 路径（`mlx-workbench/...`）
- `frontend/package.json`（`"name": "mlx-workbench-frontend"`）
- `internal/config/paths.go`（`appFolderName = "MLXWorkbench"`）与 `internal/config/keychain.go`（`mlx-workbench.hf-token`）及对应测试
- `internal/kb/*_test.go`、`app_test.go`、`python/README.md`（测试示例文本及旧路径说明）
- `build/darwin/Info.plist` 与 `build/windows/wails.exe.manifest`（已通过模板读取 `wails.json`）

## 本次由我暂定的细节（可随时调整）
1. 主显示名直接统一使用英文 **`TuneDesk`**（不再混用「精调台」作为主名）。
2. `wails.json` 的 `comments` 和 `main.go` 的 `About.Message` 同步由「Apple Silicon mlx-lm 桌面微调工作台」更新为「跨平台本地大模型微调桌面工作台」，避免 Windows 或关于弹窗中仍出现旧表述。
3. 诊断导出文件名 `mlx-workbench-diagnostics-*.zip`、`DMG_NAME`（`MLX-Workbench-arm64.dmg`）和 Windows 安装包名（`mlx-workbench-amd64-installer.exe`）按方案 C 保持不变。

## 实施留给执行阶段的内容
- 修改完成后执行验证：`go vet ./...`、`go test -race ./...`、`pnpm --dir frontend exec vue-tsc --noEmit`、`pnpm --dir frontend build` 与 `bash -n scripts/package-dmg.sh scripts/package-windows.sh`（以及视环境情况执行 `wails build` 验证产物名称）。
