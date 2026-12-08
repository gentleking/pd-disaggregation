#!/bin/bash
# =============================================================================
# 启动自定义 HCCL PD 分离 - 1P1D 代理 (HTTP 9100)
# =============================================================================
set -x
source /root/pd-disaggregation/env.sh

python /root/pd-disaggregation/scripts/disagg_proxy_1p1d.py \
  --prefill-addr 127.0.0.1:7100 \
  --decode-addr 127.0.0.1:7200 \
  --port 9100 \
  --host 0.0.0.0 \
  > /root/pd-disaggregation/logs/proxy.log 2>&1
