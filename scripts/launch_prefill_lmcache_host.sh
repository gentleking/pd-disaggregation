#!/bin/bash
# =============================================================================
# LMCache host staging - Prefill (NPU0, :7100, kv_producer)
# 数据面: KV -> CPU DRAM (LMCache remote store lm://127.0.0.1:6800, TCP)
# =============================================================================
set -x
source /workspace/pd-disaggregation/env.sh
export PYTHONPATH=/workspace/pd-disaggregation:$PYTHONPATH

export MODEL=${MODEL:-/model/Qwen2.5-7B-Instruct-nodca}

export ASCEND_RT_VISIBLE_DEVICES=0
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONHASHSEED=0
export LMCACHE_CONFIG_FILE=/workspace/pd-disaggregation/configs/lmcache/host/lmcache-prefiller-host.yaml

/workspace/lmcache-venv/bin/python -m vllm.entrypoints.openai.api_server \
  --host 0.0.0.0 \
  --port 7100 \
  --model "$MODEL" \
  --enforce-eager \
  --no-enable-prefix-caching \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --block-size 128 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9 \
  --kv-transfer-config '{"kv_connector":"LMCacheAscendConnector","kv_role":"kv_producer","kv_connector_extra_config":{"discard_partial_chunks":false,"lmcache_rpc_port":"producer1"}}' \
  > /workspace/pd-disaggregation/logs/prefill_lmcache.log 2>&1
