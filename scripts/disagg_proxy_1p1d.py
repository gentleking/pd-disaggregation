# SPDX-License-Identifier: Apache-2.0
# 简化版 PD 分离代理 (1P1D): prefill 先算(max_tokens=1), decode 生成
# 用法: python3 disagg_proxy_1p1d.py --prefill-addr host:port --decode-addr host:port --port 9100
import argparse
import os
import uuid

import aiohttp
from quart import Quart, make_response, request

app = Quart(__name__)
AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=3600)

args = None


def random_uuid() -> str:
    return str(uuid.uuid4().hex)


async def forward_request(url, data, request_id):
    async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
        headers = {"X-Request-Id": request_id}
        async with session.post(url=url, json=data,
                                headers=headers) as response:
            if response.status == 200:
                async for chunk_bytes in response.content.iter_chunked(1024):
                    yield chunk_bytes
            else:
                body = await response.text()
                yield body.encode()


@app.route("/v1/completions", methods=["POST"])
@app.route("/v1/chat/completions", methods=["POST"])
async def handle_request():
    try:
        original_request_data = await request.get_json()

        prefill_request = original_request_data.copy()
        prefill_request["max_tokens"] = 1
        if "max_completion_tokens" in prefill_request:
            prefill_request["max_completion_tokens"] = 1

        request_id = f"pd-{random_uuid()}"

        # 先 prefill (只算 KV, 不生成)
        async for _ in forward_request(
                f"http://{args.prefill_addr}{request.path}",
                prefill_request, request_id):
            continue

        # 再 decode (完整生成)
        generator = forward_request(
            f"http://{args.decode_addr}{request.path}",
            original_request_data, request_id)
        response = await make_response(generator)
        response.timeout = None
        return response
    except Exception:
        import sys
        import traceback
        print("Error in disagg proxy")
        print("".join(traceback.format_exception(*sys.exc_info())))
        return "Internal Server Error", 500


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefill-addr", required=True,
                        help="prefill vllm http addr, e.g. 127.0.0.1:7100")
    parser.add_argument("--decode-addr", required=True,
                        help="decode vllm http addr, e.g. 127.0.0.1:7200")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port)
