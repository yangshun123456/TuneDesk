#!/usr/bin/env bash
set -euo pipefail

# TuneDesk darwin/arm64 打包脚本
# 作用：构建 Wails .app，内置 darwin/arm64 uv 与第三方许可声明，并生成带 /Applications 链接的 .dmg。
#
# 用法：
#   1) 将官方 darwin/arm64 uv 二进制放到 packaging-bin/uv 并 chmod +x，或通过 UV_BIN 指定路径：
#        ./scripts/package-dmg.sh
#        UV_BIN="/path/to/uv" ./scripts/package-dmg.sh
#   2) 如需使用 Developer ID 签名（默认关闭）：
#        CODESIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" ./scripts/package-dmg.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

APP_NAME="TuneDesk"
APP_BUNDLE="${ROOT_DIR}/build/bin/mlx-workbench.app"
STAGED_APP_NAME="${APP_NAME}.app"
DMG_NAME="MLX-Workbench-arm64.dmg"
DMG_PATH="${ROOT_DIR}/build/bin/${DMG_NAME}"
NOTICES_SRC="${ROOT_DIR}/THIRD_PARTY_NOTICES.md"
README_SRC="${ROOT_DIR}/README.md"
DEFAULT_UV_BIN="${ROOT_DIR}/packaging-bin/uv"
UV_BIN="${UV_BIN:-${DEFAULT_UV_BIN}}"
CODESIGN_IDENTITY="${CODESIGN_IDENTITY:-}"

STAGE_DIR=""
cleanup() {
  if [[ -n "${STAGE_DIR}" && -d "${STAGE_DIR}" ]]; then
    rm -rf "${STAGE_DIR}"
  fi
}
trap cleanup EXIT

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "错误：此打包脚本仅支持在 macOS 上运行。" >&2
  exit 1
fi

if ! command -v wails >/dev/null 2>&1; then
  echo "错误：未找到 wails CLI，请先安装 Wails v2 并确保其在 PATH 中。" >&2
  exit 1
fi

if ! command -v hdiutil >/dev/null 2>&1; then
  echo "错误：未找到 hdiutil（macOS 系统自带磁盘映像工具）。" >&2
  exit 1
fi

if [[ ! -f "${NOTICES_SRC}" ]]; then
  echo "错误：未找到第三方许可声明文件：${NOTICES_SRC}" >&2
  exit 1
fi

if [[ ! -f "${UV_BIN}" ]]; then
  cat >&2 <<EOF
错误：未找到待内置的 uv 二进制文件：${UV_BIN}

请先手动下载官方 Apple Silicon (darwin/arm64) 版本并放置到 packaging-bin/uv：
  1. 前往 https://github.com/astral-sh/uv/releases 下载 uv-aarch64-apple-darwin.tar.gz
  2. 解压出 uv 二进制并放到：${DEFAULT_UV_BIN}
     例如：
       mkdir -p "${ROOT_DIR}/packaging-bin"
       tar -xzf /path/to/uv-aarch64-apple-darwin.tar.gz -C "${ROOT_DIR}/packaging-bin" --strip-components=1
       chmod +x "${DEFAULT_UV_BIN}"
  3. 重新执行本脚本，或通过环境变量指定已有二进制：
       UV_BIN="/path/to/uv" "${SCRIPT_DIR}/package-dmg.sh"

提示：本脚本不会自动联网下载 uv，请提前准备好本地文件。
EOF
  exit 1
fi

if command -v file >/dev/null 2>&1; then
  UV_FILE_INFO="$(file -L "${UV_BIN}")"
  if [[ "${UV_FILE_INFO}" != *"Mach-O"* || "${UV_FILE_INFO}" != *"arm64"* ]]; then
    echo "错误：${UV_BIN} 不是有效的 macOS arm64 Mach-O 可执行文件：${UV_FILE_INFO}" >&2
    exit 1
  fi
fi

echo "==> [1/5] 构建 Wails 应用（darwin/arm64，clean 模式）..."
(
  cd "${ROOT_DIR}"
  wails build -platform darwin/arm64 -clean
)

if [[ ! -d "${APP_BUNDLE}" ]]; then
  echo "错误：未在预期路径找到构建产物：${APP_BUNDLE}" >&2
  echo "请检查 ${ROOT_DIR}/build/bin/ 目录内容：" >&2
  ls -la "${ROOT_DIR}/build/bin" >&2 || true
  exit 1
fi

echo "==> [2/5] 内置 uv 二进制与 THIRD_PARTY_NOTICES.md..."
RESOURCES_DIR="${APP_BUNDLE}/Contents/Resources"
mkdir -p "${RESOURCES_DIR}/bin"
cp "${UV_BIN}" "${RESOURCES_DIR}/bin/uv"
chmod +x "${RESOURCES_DIR}/bin/uv"
cp "${NOTICES_SRC}" "${RESOURCES_DIR}/THIRD_PARTY_NOTICES.md"

echo "==> [3/5] 代码签名检查..."
if [[ -n "${CODESIGN_IDENTITY}" ]]; then
  if ! command -v codesign >/dev/null 2>&1; then
    echo "错误：已设置 CODESIGN_IDENTITY，但未找到 codesign 工具。" >&2
    exit 1
  fi
  echo "使用签名身份：${CODESIGN_IDENTITY}"
  ENTITLEMENTS_PLIST="${ROOT_DIR}/build/darwin/entitlements.plist"
  if [[ ! -f "${ENTITLEMENTS_PLIST}" ]]; then
    echo "错误：未找到 macOS entitlements 文件：${ENTITLEMENTS_PLIST}" >&2
    exit 1
  fi
  codesign --force --options runtime --timestamp --sign "${CODESIGN_IDENTITY}" "${RESOURCES_DIR}/bin/uv"
  codesign --force --options runtime --timestamp --entitlements "${ENTITLEMENTS_PLIST}" --sign "${CODESIGN_IDENTITY}" "${APP_BUNDLE}"
  codesign --verify --strict --verbose=2 "${APP_BUNDLE}"
else
  echo "未设置 CODESIGN_IDENTITY，跳过 Developer ID 签名，改为刷新本地 ad-hoc 签名以密封新增资源（仍为未公证包；首次打开步骤见 README.md）。"
  if command -v codesign >/dev/null 2>&1; then
    codesign --force --sign - "${RESOURCES_DIR}/bin/uv"
    codesign --force --sign - "${APP_BUNDLE}"
    codesign --verify --strict --verbose=2 "${APP_BUNDLE}"
  else
    echo "警告：未找到 codesign 工具，跳过本地 ad-hoc 签名，生成的应用包签名可能无效。" >&2
  fi
fi

echo "==> [4/5] 准备 DMG 暂存目录..."
STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/mlx-workbench-dmg.XXXXXX")"
if command -v ditto >/dev/null 2>&1; then
  ditto "${APP_BUNDLE}" "${STAGE_DIR}/${STAGED_APP_NAME}"
else
  cp -R "${APP_BUNDLE}" "${STAGE_DIR}/${STAGED_APP_NAME}"
fi
ln -s /Applications "${STAGE_DIR}/Applications"
cp "${NOTICES_SRC}" "${STAGE_DIR}/THIRD_PARTY_NOTICES.md"
if [[ -f "${README_SRC}" ]]; then
  cp "${README_SRC}" "${STAGE_DIR}/README.md"
fi

echo "==> [5/5] 生成压缩 DMG 镜像..."
rm -f "${DMG_PATH}"
hdiutil create \
  -volname "${APP_NAME}" \
  -srcfolder "${STAGE_DIR}" \
  -ov \
  -format UDZO \
  "${DMG_PATH}"

DMG_SIZE="$(du -h "${DMG_PATH}" | awk '{print $1}')"
echo ""
echo "打包完成："
echo "  App: ${APP_BUNDLE}"
echo "  DMG: ${DMG_PATH} (${DMG_SIZE})"
echo "  已内置: Contents/Resources/bin/uv, Contents/Resources/THIRD_PARTY_NOTICES.md"
if [[ -z "${CODESIGN_IDENTITY}" ]]; then
  echo "  提示: 当前 DMG 未签名公证，用户首次打开时需右键打开或移除 quarantine 属性（详见 README.md）。"
fi
