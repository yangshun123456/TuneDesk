# Python 辅助脚本目录

本目录中的全部 `*.py` 脚本通过 `embed.go` 的 `//go:embed *.py` 内嵌进 Go 二进制。
应用启动时调用 `python.SyncScripts(destDir)`（默认同步至 `~/Library/Application Support/MLXWorkbench/scripts/`），
按 SHA-256 校验内容：一致则跳过，缺失或变更则通过临时文件原子覆盖（权限 `0644`）。

## 脚本职责

- `runtime_probe.py`（已提供）：仅依赖标准库，输出当前 Python 版本、CPU 架构及 `mlx`、`mlx-lm`、`huggingface-hub`、`transformers` 版本号 JSON（未安装时为空字符串），供环境探测复用。
- `hf_helper.py`（Task 5 添加）：封装 Hugging Face 模型搜索、详情查询与断点续传下载；从环境变量 `HF_ENDPOINT` / `HF_TOKEN` 读取镜像与令牌，并向 stdout 输出单行 JSON 进度事件。
- `tokenizer_helper.py`（Task 6 添加）：提供数据集 Token 长度分位数统计（P50 / P95 / Max 与超限条数）以及 `tokenizer.apply_chat_template` 渲染预览。
- `compare_helper.py`（Task 8 添加）：负责单次加载基座或基座 + LoRA 适配器生成对比评测结果，并输出文本、耗时与 tok/s JSON。
