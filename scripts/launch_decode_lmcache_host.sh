#!/bin/bash
# =============================================================================
# LMCache host staging - Decode (NPU1, :7200, kv_consumer)
# 数据面: 从 LMCache remote store (lm://127.0.0.1:6800, CPU DRAM, TCP) 加载 KV
# skip_last_n_tokens=1: 最后一个 prompt token 本地计算, 与代理 max_tokens=1 配合
# =============================================================================
set -x
source /workspace/pd-disaggregation/env.sh
export PYTHONPATH=/workspace/pd-disaggregation:$PYTHONPATH

export MODEL=${MODEL:-/model/Qwen2.5-7B-Instruct-nodca}

export ASCEND_RT_VISIBLE_DEVICES=1
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONHASHSEED=0
export LMCACHE_CONFIG_FILE=/workspace/pd-disaggregation/configs/lmcache/host/lmcache-decoder-host.yaml

/workspace/lmcache-venv/bin/python -m vllm.entrypoints.openai.api_server \
  --host 0.0.0.0 \
  --port 7200 \
  --model "$MODEL" \
  --enforce-eager \
  --no-enable-prefix-caching \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --block-size 128 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9 \
  --kv-transfer-config '{"kv_connector":"LMCacheAscendConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"discard_partial_chunks":false,"lmcache_rpc_port":"consumer1"}}' \
  > /workspace/pd-disaggregation/logs/decode_lmcache.log 2>&1
