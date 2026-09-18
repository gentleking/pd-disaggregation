#!/bin/bash
# =============================================================================
# host_shm 数据面 - Prefill (NPU0, :7100, kv_producer)
# KV: D2H 到 /dev/shm 共享内存, consumer 直接 H2D; 控制面 ZMQ(TCP)
# =============================================================================
set -x
source /workspace/pd-disaggregation/env.sh
export PYTHONPATH=/workspace/pd-disaggregation:$PYTHONPATH

export MODEL=${MODEL:-/model/Qwen2.5-7B-Instruct-nodca}

export ASCEND_RT_VISIBLE_DEVICES=0
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

python -m vllm.entrypoints.openai.api_server \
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
  --kv-transfer-config '{"kv_connector":"HcclPDConnector","kv_role":"kv_producer","kv_ip":"0.0.0.0","kv_port":"14579","kv_connector_module_path":"pd_hccl_connector.hccl_pd_connector","kv_connector_extra_config":{"peer_host":"127.0.0.1","peer_port":"14580","transport":"host_shm","shm_size":"134217728"}}' \
  > /workspace/pd-disaggregation/logs/prefill_shm.log 2>&1
