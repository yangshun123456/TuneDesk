# TuneDesk 重命名实施计划（方案 C：最小改动）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 按方案 C 将软件用户可见品牌名、产品元数据、打包展示名与文档统一重命名为 **TuneDesk**，并重新打包替换本机 `/Applications/MLX 工作台.app`，删除旧版应用与旧产物文件。

**Architecture:** 保留 `wails.json` 的 `name`（`mlx-workbench`）、Go 模块名、前端包名、数据目录 `MLXWorkbench`、钥匙串 `mlx-workbench.hf-token` 及安装包文件名不变；仅更新展示名称、`outputfilename`、`author`/`comments`、UI 文案、打包脚本展示名与文档，再复用原应用内置的 `uv` 重新构建 macOS `.app`/`.dmg`（及 Windows `.exe` 交叉编译产物）并替换本机旧软件。

**Tech Stack:** Wails v2、Go 1.27、Vue 3 + TypeScript + Vite、Bash、macOS `hdiutil` / `codesign`。

**Spec:** `docs/superpowers/specs/2026-12-25-rename-tunedesk-design.md`

## Global Constraints

- 主显示名统一使用 `TuneDesk`（不混用「精调台」作为主名）。
- `wails.json` 保留 `"name": "mlx-workbench"`，仅改 `outputfilename`、`author.name`、`info.productName`、`info.comments`。
- 保留 `DMG_NAME="MLX-Workbench-arm64.dmg"`、`INSTALLER_PATH=".../mlx-workbench-amd64-installer.exe"`、`mlx-workbench-diagnostics-*.zip`、`MLXWorkbench` 数据目录、`mlx-workbench.hf-token` 钥匙串。
- 保留 `go.mod` 与所有 Go import 路径、`frontend/package.json`、`internal/config/*`、`internal/kb/*_test.go`、`app_test.go`、`python/README.md` 及历史 `docs/superpowers/` 文档不变。
- `wails build -clean` 前先备份现有 `uv` 二进制到临时路径，确保重打的 `TuneDesk.app` 与 `.dmg` 仍完整内置 `uv` 并通过 `codesign --verify`。

## Review Focus

- `wails.json` 保留 `name: "mlx-workbench"` 的同时将 `outputfilename` 改为 `TuneDesk`，检查构建后的 `Contents/MacOS/TuneDesk`、`Info.plist` 中 `CFBundleName` / `CFBundleExecutable` 是否一致且 `CFBundleIdentifier` 仍为 `com.wails.mlx-workbench`。
- `scripts/package-dmg.sh` 暂存的 `TuneDesk.app` 内 `Contents/Resources/bin/uv` 是否存在、可执行且通过 ad-hoc 重签验证。
- `frontend/src/components/OnboardingWizard.vue` 与 `frontend/src/App.vue` 的 Windows/macOS 双分支文案是否都统一为 `TuneDesk`。
- `/Applications/MLX 工作台.app` 彻底删除，`/Applications/TuneDesk.app` 存在且可正常校验签名，`build/bin/MLX 工作台.exe` 旧产物被清理。
- 仓库内除明确保留项（`mlx-workbench` 标识、`MLXWorkbench` 路径、测试样本和历史文档）外，不再残留 `MLX 工作台` 用户可见文案。

---

### Task 1: 更新构建元数据、Go 主程序与前端展示文案

**Files:**
- Modify: `wails.json`
- Modify: `main.go:20,44-45`
- Modify: `app.go:397`
- Modify: `frontend/index.html:6`
- Modify: `frontend/src/components/Sidebar.vue:80,82`
- Modify: `frontend/src/components/OnboardingWizard.vue:204`
- Modify: `frontend/src/App.vue:231`
- Modify: `frontend/src/styles/app.css:1`

- [ ] **Step 1:** 更新 `wails.json` 的 `outputfilename`、`author.name`、`info.productName` 为 `"TuneDesk"`，`info.comments` 为 `"跨平台本地大模型微调桌面工作台"`，保持 `"name": "mlx-workbench"`。
- [ ] **Step 2:** 更新 `main.go` 窗口与关于弹窗标题为 `"TuneDesk"`，`About.Message` 为 `"跨平台本地大模型微调桌面工作台 v" + appVersion`；更新 `app.go` 错误弹窗标题为 `"TuneDesk 初始化失败"`。
- [ ] **Step 3:** 更新 `frontend/index.html`、`Sidebar.vue`、`OnboardingWizard.vue`、`App.vue` 与 `app.css` 中的品牌展示名与注释为 `TuneDesk`；保持 `SettingsView.vue` 的诊断 zip 文件名不变。

### Task 2: 更新打包脚本与项目文档

**Files:**
- Modify: `scripts/package-dmg.sh:4,17`
- Modify: `scripts/package-windows.sh:4,113`
- Modify: `build/windows/installer/project.nsi:4`
- Modify: `README.md`
- Modify: `THIRD_PARTY_NOTICES.md:3`

- [ ] **Step 1:** 更新 `scripts/package-dmg.sh` 注释及 `APP_NAME="TuneDesk"`，保留 `APP_BUNDLE` 与 `DMG_NAME`。
- [ ] **Step 2:** 更新 `scripts/package-windows.sh` 注释与 `TuneDesk.exe` 输出提示，保留 `INSTALLER_PATH`。
- [ ] **Step 3:** 更新 `build/windows/installer/project.nsi` 顶部注释为 `TuneDesk（mlx-workbench）`。
- [ ] **Step 4:** 更新 `README.md` 标题、平台说明及 `Contents/MacOS/TuneDesk`、`TuneDesk.app`、`TuneDesk.exe` 表述；更新 `THIRD_PARTY_NOTICES.md` 第 3 行。

### Task 3: 检查、测试、打包并替换本机旧版应用

- [ ] **Step 1:** 运行 `git grep -n "MLX 工作台"` 检查仅剩保留项（测试样本/历史文档）。
- [ ] **Step 2:** 运行 `go vet ./...`、`go test -race ./...`、`pnpm --dir frontend exec vue-tsc --noEmit`、`pnpm --dir frontend build`、`bash -n scripts/package-dmg.sh scripts/package-windows.sh`。
- [ ] **Step 3:** 备份 `build/bin/mlx-workbench.app/Contents/Resources/bin/uv` 到临时/scratch 目录；执行 `UV_BIN=... ./scripts/package-dmg.sh` 重新打包 macOS `.app` 与 `.dmg`；如交叉编译可用，执行 `CGO_ENABLED=0 wails build -platform windows/amd64` 更新为 `build/bin/TuneDesk.exe` 并移除旧的 `build/bin/MLX 工作台.exe`。
- [ ] **Step 4:** 校验新 `build/bin/mlx-workbench.app/Contents/Info.plist`、`Contents/MacOS/TuneDesk`、`Contents/Resources/bin/uv` 与 `codesign --verify`。
- [ ] **Step 5:** 确认无旧进程运行后，将新版 `TuneDesk.app` 复制安装到 `/Applications/TuneDesk.app`（并校验签名），删除 `/Applications/MLX 工作台.app`，验证最终目录状态。
