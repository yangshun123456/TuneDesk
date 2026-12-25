# 第三方开源组件许可声明（THIRD_PARTY_NOTICES）

**MLX 工作台（mlx-workbench）** 在构建与分发过程中使用了以下第三方开源软件与工具。各组件的许可证版本均已核对自项目 `go.mod`、`frontend/package.json` 及本地已安装的模块许可证文件。

---

## 1. Go 后端核心依赖

| 组件 | 版本 | 许可证 | 版权声明 / 说明 |
| --- | --- | --- | --- |
| [`github.com/wailsapp/wails/v2`](https://github.com/wailsapp/wails) | `v2.17.1` | **MIT** | Copyright (c) 2018-Present Lea Anthony |
| [`modernc.org/sqlite`](https://gitlab.com/cznic/sqlite) | `v1.64.0` | **BSD-3-Clause** | Copyright (c) 2017 The Sqlite Authors. All rights reserved. 其内置 SQLite 核心与子组件声明详见上游模块中的 `LICENSE-SQLITE`、`LICENSE-SQLITE_VEC` 与 `LICENSE-3RD-PARTY.md` |
| [`gopkg.in/yaml.v3`](https://github.com/go-yaml/yaml) | `v3.0.1` | **MIT / Apache-2.0** | 双重许可：移植自 `libyaml` 的文件采用 MIT License；其余部分采用 Apache License 2.0（Copyright 2011-2016 Canonical Ltd.） |

> 其余间接 Go 依赖（如 `echo/v4`、`gorilla/websocket`、`golang.org/x/*`、`modernc.org/libc` 等）的完整清单见仓库根目录 `go.mod` 与 `go.sum`，均遵循各自上游许可证。

---

## 2. 前端依赖（Vue 3 应用）

| 组件 | 实际安装版本 | `package.json` 范围 | 许可证 | 版权声明 / 说明 |
| --- | --- | --- | --- | --- |
| [`vue`](https://github.com/vuejs/core) | `3.5.48` | `^3.5.13` | **MIT** | Copyright (c) 2018-present, Yuxi (Evan) You |
| [`pinia`](https://github.com/vuejs/pinia) | `3.0.4` | `^3.0.1` | **MIT** | Copyright (c) 2019-present Eduardo San Martin Morote |
| [`lucide-vue-next`](https://github.com/lucide-icons/lucide) | `0.487.0` | `^0.487.0` | **ISC**（部分源自 Feather 为 **MIT**） | Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2022 as part of Feather (MIT). All other copyright (c) for Lucide are held by Lucide Contributors 2022 |
| [`vite`](https://github.com/vitejs/vite) | `6.4.6` | `^6.2.0` | **MIT** | Copyright (c) 2019-present, VoidZero Inc. and Vite contributors |
| [`@vitejs/plugin-vue`](https://github.com/vitejs/vite-plugin-vue) | `5.2.4` | `^5.2.1` | **MIT** | Copyright (c) 2019-present, Yuxi (Evan) You and Vite contributors |
| [`typescript`](https://github.com/microsoft/TypeScript) | `5.9.3` | `^5.7.3` | **Apache-2.0** | Copyright (c) Microsoft Corporation（构建期类型检查依赖） |
| [`vue-tsc`](https://github.com/vuejs/language-tools) | `2.2.12` | `^2.2.4` | **MIT** | Copyright (c) 2021-present Johnson Chu（构建期类型检查依赖） |

---

## 3. 打包内置工具与运行时按需安装组件

| 组件 | 集成方式 | 许可证 | 说明 |
| --- | --- | --- | --- |
| [`uv`](https://github.com/astral-sh/uv) | 打包 `.dmg` 时通过 `scripts/package-dmg.sh` 内置到 `Contents/Resources/bin/uv`（DMG 内显示为 `MLX 工作台.app`） | **Apache-2.0 OR MIT** | Astral 开发的 Python 环境与包管理器；本 Git 仓库不提交其二进制文件，分发 `.dmg` 时请一并保留本声明文件 |
| [`mlx-lm`](https://github.com/ml-explore/mlx-lm) | **不内置于 `.dmg`**，用户首次配置后由 `uv` 按需安装到 `mlx-venv` | **MIT** | Apple MLX 社区提供的 Apple Silicon 语言模型推理与微调工具库 |
| [`fastembed`](https://github.com/qdrant/fastembed) | **不内置于 `.dmg`**，用户开启知识库混合检索后由 `uv` 按需安装到 `kb-venv` | **Apache-2.0** | 轻量 CPU ONNX Runtime 文本向量推理库（无 PyTorch 依赖） |
| [`pypdf`](https://github.com/py-pdf/pypdf) | **不内置于 `.dmg`**，随 `kb-venv` 按需安装 | **BSD-3-Clause** | 纯 Python PDF 文档文本提取库 |
| [`python-docx`](https://github.com/python-openxml/python-docx) | **不内置于 `.dmg`**，随 `kb-venv` 按需安装 | **MIT** | DOCX 文档文本提取库 |
| [`BAAI/bge-small-zh-v1.5`](https://huggingface.co/BAAI/bge-small-zh-v1.5) | **不内置于 `.dmg`**，用户点击下载后缓存到 `runtime/kb-models/` | **MIT** | 智源研究院开源中文语义向量模型（512 维，约 95 MB，CPU 离线推理） |

用户在应用运行期间通过 `uv` 或 Homebrew 按需安装的其他第三方组件（例如 `huggingface_hub`、`transformers`、`pyyaml`、`onnxruntime`、以及可选导出链路使用的 `llama.cpp`、`gguf`、`torch`、`sentencepiece`、`protobuf`、`numpy`、`safetensors`）均由各自上游仓库分发并受其自身许可协议约束；如未来制作离线安装包并捆绑上述组件，请另行补充其许可证与 `NOTICE` 原文。

---

## 4. 常见许可证摘要

以下摘要仅作快速参考，不替代原许可证全文：

- **MIT License**：允许自由使用、复制、修改、合并、发布、分发、再授权及销售，须保留版权声明与许可声明，软件按“原样”提供，不附带任何担保。
- **ISC License**：允许以任何目的（无论是否收费）使用、复制、修改与分发，须在所有副本中保留版权声明与许可声明；软件按“原样”提供。
- **BSD-3-Clause License**：允许源码与二进制形式的再分发和使用，须保留版权声明、条件列表与免责声明，且未经书面许可不得使用版权方或贡献者名称为衍生产品背书。
- **Apache License 2.0**：允许使用、复制、修改与分发，授予专利许可；再分发时须提供许可证副本、保留版权/专利/商标/归属声明（含 `NOTICE` 文件，如有），并在修改过的文件中注明变更说明。

如需查阅完整许可证原文，请访问上述各组件的官方开源仓库，或查看对应 Go 模块缓存（`go env GOMODCACHE`）及 `frontend/node_modules/<package>/LICENSE*`。
