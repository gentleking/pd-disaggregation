#!/bin/bash
# =============================================================================
# 启动自定义 HCCL PD 分离 - Prefill (NPU 0, port 7100, kv_producer, rank0)
# 依赖: pd_hccl_connector (自定义 HCCL P2P connector)
# =============================================================================
set -x
source /root/pd-disaggregation/env.sh
export PYTHONPATH=/root/pd-disaggregation:$PYTHONPATH

export MODEL=/root/models/Qwen2.5-7B-Instruct

export ASCEND_RT_VISIBLE_DEVICES=0
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1

CRYPTO_MODE="${KV_CRYPTO_MODE:-none}"
CRYPTO_KEY_ID="${KV_CRYPTO_KEY_ID:-}"
KVCONFIG='{"kv_connector":"HcclPDConnector","kv_role":"kv_producer","kv_ip":"0.0.0.0","kv_port":"14579","kv_connector_module_path":"pd_hccl_connector.hccl_pd_connector","kv_connector_extra_config":{"peer_host":"127.0.0.1","peer_port":"14580","enable_host_cache":true,"host_cache_bytes":107374182400,"crypto_mode":"'"$CRYPTO_MODE"'","crypto_key_id":"'"$CRYPTO_KEY_ID"'"}}'

# producer: bind kv_port 14579; peer_* 仅供记录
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
  --kv-transfer-config "$KVCONFIG" \
  > /root/pd-disaggregation/logs/prefill.log 2>&1
