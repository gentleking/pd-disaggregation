#!/bin/bash
# =============================================================================
# LMCache 0.4.3 + LMCache-Ascend（Ascend NPU，host staging）一键安装
#
# 用法:
#   bash tools/lmcache-ascend/install.sh [VENV_DIR] [SRC_DIR]
# 默认:
#   VENV_DIR=/workspace/lmcache-venv   SRC_DIR=/workspace/lmcache-ascend-src
#
# 可覆盖的环境变量:
#   LMCACHE_ASCEND_REF   默认钉 commit e05a7570962a5c76cd32ec0bab86aeda1a3a4057
#   LMCACHE_ASCEND_REPO  默认 https://github.com/LMCache/LMCache-Ascend
#   HCOMM_REPO           默认 https://gitcode.com/cann/hcomm.git
#   KVCACHE_OPS_REPO     默认 https://atomgit.com/openeuler/kvcache-ops.git
#
# 前置条件:
#   - CANN Toolkit（本机 8.5.1）与 torch_npu 已安装（系统 site-packages 可见）
#   - 若 github.com 不可达，脚本走 codeload 下载源码（实测可用）
# =============================================================================
set -euo pipefail

VENV_DIR=${1:-/workspace/lmcache-venv}
SRC_DIR=${2:-/workspace/lmcache-ascend-src}
LMCACHE_ASCEND_REF=${LMCACHE_ASCEND_REF:-e05a7570962a5c76cd32ec0bab86aeda1a3a4057}
LMCACHE_ASCEND_REPO=${LMCACHE_ASCEND_REPO:-https://github.com/LMCache/LMCache-Ascend}
HCOMM_COMMIT=4ca1db912ce02a5f5075849a3fa3faaf731bdd60
KVCACHE_OPS_COMMIT=de43ed5d5fa4f25e87c7a86272b4759dd409af03
HCOMM_REPO=${HCOMM_REPO:-https://gitcode.com/cann/hcomm.git}
KVCACHE_OPS_REPO=${KVCACHE_OPS_REPO:-https://atomgit.com/openeuler/kvcache-ops.git}
PATCH_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

echo "[1/6] 创建隔离 venv: $VENV_DIR"
python3 -m venv --system-site-packages "$VENV_DIR"
"$VENV_DIR/bin/pip" install -q setuptools_scm wheel pybind11

echo "[2/6] 安装 lmcache 0.4.3（源码构建，无 aarch64 wheel）与最小运行依赖"
NO_CUDA_EXT=1 "$VENV_DIR/bin/pip" install -q --no-deps lmcache==0.4.3
"$VENV_DIR/bin/pip" install -q sortedcontainers aiofiles aiofile blake3 pyyaml psutil \
  py-cpuinfo msgspec safetensors cachetools fastapi uvicorn httptools httpx aiohttp cryptography

echo "[3/6] 下载 LMCache-Ascend: ref=$LMCACHE_ASCEND_REF"
rm -rf "$SRC_DIR"
mkdir -p "$SRC_DIR"
if [[ "$LMCACHE_ASCEND_REPO" == *"github.com"* ]]; then
  CODELOAD="https://codeload.github.com/LMCache/LMCache-Ascend/tar.gz/$LMCACHE_ASCEND_REF"
  curl -fsSL -o /tmp/lmcache-ascend.tar.gz "$CODELOAD"
  tar -xzf /tmp/lmcache-ascend.tar.gz -C "$SRC_DIR" --strip-components=1
else
  git clone -c http.version=HTTP/1.1 "$LMCACHE_ASCEND_REPO" "$SRC_DIR"
  git -C "$SRC_DIR" checkout "$LMCACHE_ASCEND_REF"
fi

echo "[4/6] 准备子模块: hcomm@${HCOMM_COMMIT:0:8} / kvcache-ops@${KVCACHE_OPS_COMMIT:0:8}"
mkdir -p "$SRC_DIR/third_party"
if [ ! -d "$SRC_DIR/third_party/hcomm/.git" ]; then
  git -c http.version=HTTP/1.1 clone -q --filter=blob:none --no-checkout \
    "$HCOMM_REPO" "$SRC_DIR/third_party/hcomm"
fi
git -C "$SRC_DIR/third_party/hcomm" fetch -q origin "$HCOMM_COMMIT"
git -C "$SRC_DIR/third_party/hcomm" checkout -q "$HCOMM_COMMIT"
if [ ! -d "$SRC_DIR/third_party/kvcache-ops/.git" ]; then
  git -c http.version=HTTP/1.1 clone -q "$KVCACHE_OPS_REPO" \
    "$SRC_DIR/third_party/kvcache-ops"
fi
if ! git -C "$SRC_DIR/third_party/kvcache-ops" checkout -q "$KVCACHE_OPS_COMMIT" 2>/dev/null; then
  git -C "$SRC_DIR/third_party/kvcache-ops" fetch -q origin "$KVCACHE_OPS_COMMIT"
  git -C "$SRC_DIR/third_party/kvcache-ops" checkout -q "$KVCACHE_OPS_COMMIT"
fi

echo "[5/6] 应用 CANN 8.5.1 hixl include 补丁"
cd "$SRC_DIR"
if git apply --check "$PATCH_DIR/cmake-hixl-profiling.patch" 2>/dev/null; then
  git apply "$PATCH_DIR/cmake-hixl-profiling.patch"
else
  patch -p1 < "$PATCH_DIR/cmake-hixl-profiling.patch"
fi

echo "[6/6] 编译安装 LMCache-Ascend"
if [ -z "${ASCEND_HOME_PATH:-}" ] && [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  set -u
fi
SETUPTOOLS_SCM_PRETEND_VERSION=0.4.4 \
  "$VENV_DIR/bin/pip" install --no-build-isolation --no-deps "$SRC_DIR"

echo "完成。验证:"
"$VENV_DIR/bin/python" - <<'PY'
import lmcache  # noqa: F401
import lmcache_ascend  # noqa: F401
print("lmcache 0.4.3 + lmcache_ascend OK")
PY
