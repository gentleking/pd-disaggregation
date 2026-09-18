#!/bin/bash
# =============================================================================
# PD 分离统一环境脚本（本机容器环境专用）
# 用法: source env.sh
#
# 依赖项:
#   - CANN Toolkit / Driver / nnal-atb: /usr/local/Ascend
#   - Python 3.11 环境: /usr/local/python3.11.13
#     * vllm 0.11.0rc3        -> /vllm-workspace/vllm
#     * vllm-ascend 0.11.0rc0 -> /vllm-workspace/vllm-ascend
#     * lmcache 0.3.12        -> /vllm-workspace/lmcache
#     * lmcache-ascend 0.3.12 -> /vllm-workspace/lmcache-ascend
#     * mooncake-transfer-engine-npu -> 通过 pip 安装（site-packages）
# =============================================================================

# 1) 默认 Python 环境（3.11）
export PATH=/usr/local/python3.11.14/bin:$PATH

# 2) Ascend driver 动态库（common + driver）
#    缺少会导致: npu-smi 报 libdrvdsmi_host.so 找不到；
#    torch_npu import 报 libascend_hal.so 找不到。
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}

# 3) CANN Toolkit 与 nnal(atb) 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null

# 4) 分布式/多进程环境变量（PD 分离使用）
#    HCCL 已在本机验证通过（双卡 all_reduce OK）。
export HCCL_CONNECT_TIMEOUT=120
export HCCL_EXEC_TIMEOUT=204

# 5) 显示已加载版本，便于确认
echo "[env] $(python --version 2>/dev/null)"
echo "[env] LD_LIBRARY_PATH 已包含 Ascend driver lib64"
