#!/usr/bin/env bash
set -euo pipefail

# MLX 工作台 windows/amd64 NSIS 打包脚本
# 作用：
#   1) 校验本地预置的 Windows x86_64 uv.exe（不自动联网下载，也不内置 PyTorch wheel）；
#   2) 将 uv.exe、THIRD_PARTY_NOTICES.md、README.md 复制到 NSIS 暂存目录；
#   3) 执行 CGO_ENABLED=0 wails build -platform windows/amd64 -webview2 download -nsis -clean；
#   4) 校验并输出 build/bin/mlx-workbench-amd64-installer.exe。
#
# 用法：
#   将官方 Windows x86_64 uv.exe 放到 packaging-bin/windows/uv.exe，或通过 UV_WIN_BIN 指定路径：
#     ./scripts/package-windows.sh
#     UV_WIN_BIN="/path/to/uv.exe" ./scripts/package-windows.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

INSTALLER_DIR="${ROOT_DIR}/build/windows/installer"
PROJECT_NSI="${INSTALLER_DIR}/project.nsi"
STAGE_DIR="${INSTALLER_DIR}/resources"
INSTALLER_PATH="${ROOT_DIR}/build/bin/mlx-workbench-amd64-installer.exe"
NOTICES_SRC="${ROOT_DIR}/THIRD_PARTY_NOTICES.md"
README_SRC="${ROOT_DIR}/README.md"
DEFAULT_UV_WIN_BIN="${ROOT_DIR}/packaging-bin/windows/uv.exe"
UV_WIN_BIN="${UV_WIN_BIN:-${DEFAULT_UV_WIN_BIN}}"

CREATED_STAGE=0
cleanup() {
  if [[ "${CREATED_STAGE}" -eq 1 && -d "${STAGE_DIR}" ]]; then
    rm -rf "${STAGE_DIR}"
  fi
}
trap cleanup EXIT

if ! command -v wails >/dev/null 2>&1; then
  echo "错误：未找到 wails CLI，请先安装 Wails v2 并确保其在 PATH 中。" >&2
  exit 1
fi

if ! command -v makensis >/dev/null 2>&1; then
  echo "错误：未找到 makensis（NSIS 编译器）。macOS 可执行：brew install makensis" >&2
  exit 1
fi

if [[ ! -f "${PROJECT_NSI}" ]]; then
  echo "错误：未找到 NSIS 安装脚本模板：${PROJECT_NSI}" >&2
  exit 1
fi

if [[ ! -f "${NOTICES_SRC}" ]]; then
  echo "错误：未找到第三方许可声明文件：${NOTICES_SRC}" >&2
  exit 1
fi

if [[ ! -f "${README_SRC}" ]]; then
  echo "错误：未找到 README 文件：${README_SRC}" >&2
  exit 1
fi

if [[ ! -f "${UV_WIN_BIN}" ]]; then
  cat >&2 <<EOF
错误：未找到待内置的 Windows uv.exe：${UV_WIN_BIN}

请先手动下载官方 Windows x86_64 版本并放置到 packaging-bin/windows/uv.exe：
  1. 前往 https://github.com/astral-sh/uv/releases 下载 uv-x86_64-pc-windows-msvc.zip
  2. 解压出 uv.exe 并放置到：${DEFAULT_UV_WIN_BIN}
     例如：
       mkdir -p "${ROOT_DIR}/packaging-bin/windows"
       unzip -o /path/to/uv-x86_64-pc-windows-msvc.zip uv.exe -d "${ROOT_DIR}/packaging-bin/windows"
  3. 重新执行本脚本，或通过环境变量指定已有二进制：
       UV_WIN_BIN="/path/to/uv.exe" "${SCRIPT_DIR}/package-windows.sh"

提示：本脚本不会自动联网下载 uv.exe，也严禁使用占位或伪造文件。
EOF
  exit 1
fi

if command -v file >/dev/null 2>&1; then
  UV_FILE_INFO="$(file -L "${UV_WIN_BIN}")"
  if [[ "${UV_FILE_INFO}" != *"PE32+"* || "${UV_FILE_INFO}" != *"x86-64"* ]]; then
    echo "错误：${UV_WIN_BIN} 不是有效的 Windows amd64 (PE32+ x86-64) 可执行文件：${UV_FILE_INFO}" >&2
    exit 1
  fi
fi

echo "==> [1/3] 准备 NSIS 暂存资源（仅内置 uv.exe、README.md、THIRD_PARTY_NOTICES.md）..."
rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/bin"
CREATED_STAGE=1
cp "${UV_WIN_BIN}" "${STAGE_DIR}/bin/uv.exe"
cp "${NOTICES_SRC}" "${STAGE_DIR}/THIRD_PARTY_NOTICES.md"
cp "${README_SRC}" "${STAGE_DIR}/README.md"

echo "==> [2/3] 构建 Wails 应用并生成 NSIS 安装包（windows/amd64，-webview2 download -clean）..."
(
  cd "${ROOT_DIR}"
  CGO_ENABLED=0 wails build -platform windows/amd64 -webview2 download -nsis -clean
)

echo "==> [3/3] 校验安装包产物..."
if [[ ! -s "${INSTALLER_PATH}" ]]; then
  echo "错误：未在预期路径找到有效的 NSIS 安装包：${INSTALLER_PATH}" >&2
  echo "请检查 ${ROOT_DIR}/build/bin/ 目录内容：" >&2
  ls -la "${ROOT_DIR}/build/bin" >&2 || true
  exit 1
fi

INSTALLER_SIZE="$(du -h "${INSTALLER_PATH}" | awk '{print $1}')"
echo ""
echo "打包完成："
echo "  Installer: ${INSTALLER_PATH} (${INSTALLER_SIZE})"
echo "  释放内容:  \$INSTDIR\\mlx-workbench.exe, \$INSTDIR\\resources\\bin\\uv.exe, \$INSTDIR\\README.md, \$INSTDIR\\THIRD_PARTY_NOTICES.md"
echo "  说明:      安装包内置 WebView2 Evergreen 引导程序；若 Windows 10 目标机缺少 WebView2 运行时，首次安装时需联网下载。"
echo "  说明:      安装包不包含 PyTorch wheel；首次运行后由应用内 uv.exe 按硬件档位按需安装到 %LOCALAPPDATA%\\MLXWorkbench\\runtime\\torch-venv。"
