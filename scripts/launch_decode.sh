#!/bin/bash
# =============================================================================
# 启动 LMCache PD 分离 - Decode 实例（NPU 1, TP=1, port 7200, kv_consumer）
# =============================================================================
set -x
source /workspace/pd-disaggregation/env.sh

export MODEL=/model/Qwen2.5-7B-Instruct
export LMCACHE_CONFIG_FILE=/workspace/pd-disaggregation/configs/lmcache/lmcache-decoder-config.yaml

export ASCEND_RT_VISIBLE_DEVICES=1
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONHASHSEED=0

python -m vllm.entrypoints.openai.api_server \
  --host 0.0.0.0 \
  --port 7200 \
  --model "$MODEL" \
  --enforce-eager \
  --no-enable-prefix-caching \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --disable-log-requests \
  --block-size 128 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9 \
  --kv-transfer-config '{"kv_connector":"LMCacheAscendConnectorV1Dynamic","kv_role":"kv_consumer","kv_connector_module_path":"lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1","kv_connector_extra_config":{"discard_partial_chunks":false,"lmcache_rpc_port":"consumer1","skip_last_n_tokens":1}}' \
  > /workspace/pd-disaggregation/logs/decode.log 2>&1
