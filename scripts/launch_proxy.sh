#!/bin/bash
# =============================================================================
# 启动 LMCache PD 分离 - 协调代理（HTTP 9100 / PD 协调 7500）
# =============================================================================
set -x
source /workspace/pd-disaggregation/env.sh

python /vllm-workspace/lmcache/examples/disagg_prefill/disagg_proxy_server.py \
  --host localhost \
  --port 9100 \
  --prefiller-host localhost \
  --prefiller-port 7100 \
  --num-prefillers 1 \
  --decoder-host localhost \
  --decoder-port 7200 \
  --decoder-init-port "7300" \
  --decoder-alloc-port "7400" \
  --proxy-host localhost \
  --proxy-port 7500 \
  --num-decoders 1 \
  > /workspace/pd-disaggregation/logs/proxy.log 2>&1
