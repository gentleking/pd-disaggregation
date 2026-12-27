import json
import math
import os
from html import escape

MODE_ORDER = ["baseline", "xor", "orthogonal", "aes_ctr", "aes_gcm"]
MODE_COLORS = {
    "baseline": "#4C78A8",
    "xor": "#F58518",
    "orthogonal": "#E45756",
    "aes_ctr": "#54A24B",
    "aes_gcm": "#B279A2",
}
SERIES_COLORS = [
    "#4C78A8", "#F58518", "#E45756", "#54A24B", "#B279A2",
    "#72B7B2", "#EECA3B", "#9D755D",
]
OP_ORDER = [
    "hccl_send", "hccl_recv", "hostcache_put", "hostcache_load",
    "transform_encode", "transform_decode",
]
OP_COLORS = {
    "hccl_send": "#4C78A8",
    "hccl_recv": "#72B7B2",
    "hostcache_put": "#F58518",
    "hostcache_load": "#EECA3B",
    "transform_encode": "#E45756",
    "transform_decode": "#54A24B",
}
FONT = "DejaVu Sans, Arial, sans-serif"


class SvgCanvas:
    def __init__(self, width, height, background="#FFFFFF"):
        self.width = width
        self.height = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">',
            '<defs>'
            '<marker id="arrow" markerWidth="10" markerHeight="10" '
            'refX="8" refY="3" orient="auto" markerUnits="strokeWidth">'
            '<path d="M0,0 L0,6 L9,3 z" fill="#444"/>'
            '</marker>'
            '</defs>',
            f'<rect width="{width}" height="{height}" fill="{background}"/>',
        ]

    def add(self, element: str):
        self.parts.append(element)

    def text(self, x, y, text, size=12, fill="#222", anchor="middle",
             weight="normal", rotate=None, family=FONT):
        transform = f' transform="rotate({rotate} {x} {y})"' if rotate else ""
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" '
            f'font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{transform}>{escape(str(text))}</text>')

    def rect(self, x, y, w, h, fill="none", stroke="#333", rx=0, opacity=1,
             stroke_width=1.2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" '
            f'height="{h:.1f}" rx="{rx}" fill="{fill}" '
            f'fill-opacity="{opacity}" stroke="{stroke}" '
            f'stroke-width="{stroke_width}"{d}/>')

    def line(self, x1, y1, x2, y2, stroke="#444", width=1.2, dash=None,
             marker_end=False):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = ' marker-end="url(#arrow)"' if marker_end else ""
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" '
            f'y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"'
            f'{d}{m}/>')

    def circle(self, cx, cy, r, fill="#333", stroke="#333", opacity=1):
        self.add(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" '
            f'fill="{fill}" fill-opacity="{opacity}" stroke="{stroke}"/>')

    def path(self, d, fill="none", stroke="#444", width=1.2, dash=None,
             marker_end=False, opacity=1):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        ma = ' marker-end="url(#arrow)"' if marker_end else ""
        self.add(
            f'<path d="{d}" fill="{fill}" fill-opacity="{opacity}" '
            f'stroke="{stroke}" stroke-width="{width}"{da}{ma}/>')

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.parts + ["</svg>"]) + "\n")


def nice_ticks(max_value, count=5):
    if max_value is None or max_value <= 0:
        max_value = 1.0
    raw = max_value / count
    mag = 10 ** math.floor(math.log10(raw))
    for mult in (1, 2, 2.5, 5, 10):
        step = mult * mag
        if step >= raw:
            break
    top = math.ceil(max_value / step) * step
    ticks = []
    v = 0.0
    while v <= top + step * 0.5:
        ticks.append(v)
        v += step
    return top, ticks


def draw_legend(canvas, x, y, items, max_width=1100):
    cur_x = x
    for name, color in items:
        if cur_x > x + max_width:
            cur_x = x
            y += 18
        canvas.rect(cur_x, y - 9, 12, 12, fill=color, stroke="none", rx=2,
                    opacity=0.9)
        canvas.text(cur_x + 17, y + 1, name, size=11, anchor="start")
        cur_x += 30 + max(70, len(name) * 6.3)


def draw_bar_panel(canvas, x0, y0, width, height, title, categories,
                   series, y_label, fmt="{:.1f}", legend=True,
                   show_values=None):
    left, right, top, bottom = 72, 18, 62, 62
    if legend:
        top = 84
    plot_x = x0 + left
    plot_y = y0 + top
    plot_w = width - left - right
    plot_h = height - top - bottom
    canvas.text(x0 + width / 2, y0 + 24, title, size=15, weight="bold")
    if legend:
        draw_legend(canvas, x0 + left, y0 + 48,
                    [(s["name"], s.get("color", SERIES_COLORS[i % len(SERIES_COLORS)]))
                     for i, s in enumerate(series)],
                    max_width=width - left - right)
    max_val = 0.0
    for s in series:
        for v in s["values"]:
            if v is not None and v > max_val:
                max_val = float(v)
    top_val, ticks = nice_ticks(max_val * 1.08)
    for t in ticks:
        yy = plot_y + plot_h * (1 - t / top_val)
        canvas.line(plot_x, yy, plot_x + plot_w, yy, stroke="#E3E3E3",
                    width=1)
        canvas.text(plot_x - 8, yy + 4, f"{t:g}", size=10, anchor="end",
                    fill="#555")
    canvas.line(plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h,
                stroke="#555")
    canvas.line(plot_x, plot_y, plot_x, plot_y + plot_h, stroke="#555")
    canvas.text(plot_x - 52, plot_y + plot_h / 2, y_label, size=11,
                rotate=-90)
    n_cat = max(len(categories), 1)
    group_w = plot_w / n_cat
    n_ser = max(len(series), 1)
    bar_total_w = group_w * 0.72
    bar_w = bar_total_w / n_ser
    if show_values is None:
        show_values = (n_ser <= 2 and n_cat <= 6)
    for ci, cat in enumerate(categories):
        gx = plot_x + ci * group_w + (group_w - bar_total_w) / 2
        for si, s in enumerate(series):
            v = s["values"][ci] if ci < len(s["values"]) else None
            if v is None:
                continue
            bh = plot_h * float(v) / top_val if top_val > 0 else 0
            bx = gx + si * bar_w
            by = plot_y + plot_h - bh
            color = s.get("color", SERIES_COLORS[si % len(SERIES_COLORS)])
            canvas.rect(bx + 1, by, max(bar_w - 2, 1), bh, fill=color,
                        stroke="#FFFFFF", stroke_width=0.5, rx=1,
                        opacity=0.9)
            if show_values and v is not None:
                canvas.text(bx + bar_w / 2, by - 4, fmt.format(v), size=9,
                            fill="#333")
        canvas.text(plot_x + ci * group_w + group_w / 2,
                    plot_y + plot_h + 18, cat, size=11, rotate=-18,
                    anchor="end") if len(cat) > 10 else canvas.text(
            plot_x + ci * group_w + group_w / 2,
            plot_y + plot_h + 18, cat, size=11)


def grouped_bar_chart(path, title, categories, series, y_label,
                      width=1000, height=520, fmt="{:.1f}", show_values=None):
    canvas = SvgCanvas(width, height)
    draw_bar_panel(canvas, 0, 0, width, height, title, categories, series,
                   y_label, fmt=fmt, legend=len(series) > 1,
                   show_values=show_values)
    canvas.save(path)


def multi_bar_chart(path, title, panels, width=1400, height=460,
                    columns=None, fmt="{:.1f}"):
    n = len(panels)
    if columns is None:
        columns = n
    rows = math.ceil(n / columns)
    canvas = SvgCanvas(width, height * rows)
    canvas.text(width / 2, 24, title, size=16, weight="bold")
    gap = 16
    panel_w = (width - gap * (columns + 1)) / columns
    per_row_h = height
    for idx, panel in enumerate(panels):
        r = idx // columns
        c = idx % columns
        px = gap + c * (panel_w + gap)
        py = 36 + r * per_row_h
        draw_bar_panel(
            canvas, px, py, panel_w, per_row_h - 36,
            panel["title"], panel["categories"],
            panel.get("series", panel.get("series_list")),
            panel.get("y_label", ""),
            fmt=panel.get("fmt", fmt),
            legend=panel.get("legend", len(
                panel.get("series", panel.get("series_list", []))) > 1),
            show_values=panel.get("show_values", None))
    canvas.save(path)


def line_chart(path, title, x_values, x_labels, series, y_label,
               width=1000, height=520, fmt="{:.1f}"):
    canvas = SvgCanvas(width, height)
    left, right, top, bottom = 76, 30, 84, 62
    plot_x, plot_y = left, top
    plot_w = width - left - right
    plot_h = height - top - bottom
    canvas.text(width / 2, 26, title, size=16, weight="bold")
    draw_legend(canvas, left, 54,
                [(s["name"], s.get("color", SERIES_COLORS[i % len(SERIES_COLORS)]))
                 for i, s in enumerate(series)])
    max_val = max((v for s in series for v in s["values"]
                   if v is not None), default=1.0)
    top_val, ticks = nice_ticks(max_val * 1.1)
    for t in ticks:
        yy = plot_y + plot_h * (1 - t / top_val)
        canvas.line(plot_x, yy, plot_x + plot_w, yy, stroke="#E3E3E3",
                    width=1)
        canvas.text(plot_x - 8, yy + 4, f"{t:g}", size=10, anchor="end",
                    fill="#555")
    canvas.line(plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h,
                stroke="#555")
    canvas.line(plot_x, plot_y, plot_x, plot_y + plot_h, stroke="#555")
    canvas.text(plot_x - 54, plot_y + plot_h / 2, y_label, size=11,
                rotate=-90)
    n = max(len(x_values), 1)
    if n == 1:
        xs = [plot_x + plot_w / 2]
    else:
        xs = [plot_x + plot_w * i / (n - 1) for i in range(n)]
    for i, xv in enumerate(x_values):
        canvas.text(xs[i], plot_y + plot_h + 22, str(x_labels[i]), size=11)
    canvas.text(plot_x + plot_w / 2, height - 16, "输入长度 (tokens)", size=11)
    for si, s in enumerate(series):
        color = s.get("color", SERIES_COLORS[si % len(SERIES_COLORS)])
        pts = []
        for i, v in enumerate(s["values"]):
            if v is None:
                continue
            yy = plot_y + plot_h * (1 - v / top_val)
            pts.append((xs[i], yy, v))
        for i in range(len(pts) - 1):
            canvas.line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
                        stroke=color, width=2.2)
        for (px, py, v) in pts:
            canvas.circle(px, py, 4.5, fill=color, stroke="#FFFFFF")
            canvas.text(px, py - 10, fmt.format(v), size=9, fill=color)
    canvas.save(path)


def draw_diagram_box(canvas, x, y, w, h, title, lines, fill="#F7F9FC",
                     stroke="#4C78A8", title_color="#1F3A5F"):
    canvas.rect(x, y, w, h, fill=fill, stroke=stroke, rx=10,
                stroke_width=1.8)
    canvas.text(x + w / 2, y + 24, title, size=14, weight="bold",
                fill=title_color)
    for i, line in enumerate(lines):
        canvas.text(x + 12, y + 46 + i * 18, line, size=11, anchor="start",
                    fill="#333")


def draw_arrow_label(canvas, x1, y1, x2, y2, label, color="#444",
                     dash=None, offset=0):
    canvas.line(x1, y1, x2, y2, stroke=color, width=1.8, dash=dash,
                marker_end=True)
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + offset
    canvas.text(mx, my, label, size=11, fill=color)


def diagram_architecture(path):
    c = SvgCanvas(1280, 680)
    c.text(640, 32, "PD 分离总体架构（1P1D，单机 2× Ascend 910B2）", size=18,
           weight="bold")
    draw_diagram_box(c, 430, 60, 420, 92, "Proxy (:9100) Quartz",
                     ["请求转发：prefill max_tokens=1 → decode 流式输出",
                      "X-Request-Id 贯穿两实例；客户端只看到 decode 输出"])
    draw_diagram_box(c, 70, 230, 380, 230, "Prefill（producer，NPU0）",
                     ["HTTP :7100 / kv_port 14579 / rank 0",
                      "HcclPDConnector",
                      "· host cache：CPU DRAM block 前缀缓存（LRU）",
                      "· KV transform：xor / orthogonal / aes_ctr / aes_gcm",
                      "· encode 后同时用于 HCCL 发送与 host cache 写入"],
                     fill="#F3F8FF")
    draw_diagram_box(c, 830, 230, 380, 230, "Decode（consumer，NPU1）",
                     ["HTTP :7200 / kv_port 14580 / rank 1",
                      "HcclPDConnector",
                      "· recv_tensor_with_meta 接收密文 + crypto meta",
                      "· decode 校验/还原后注入 KV buffer",
                      "· 逐 token 生成并流式返回"],
                     fill="#F4FBF4", stroke="#54A24B",
                     title_color="#265C26")
    draw_diagram_box(c, 180, 520, 420, 112, "HcclPDEngine（数据面/控制面）",
                     ["控制面：ZMQ ROUTER/DEALER（ROOT / META / ACK / PING）",
                      "数据面：libhccl HcclSend/HcclRecv（当前 PCIe/SYS 拓扑可用）",
                      "每个 (layer, k/v) 张量同步发送；consumer 后台线程 recv 入队"],
                     fill="#FFF9ED", stroke="#F58518",
                     title_color="#8A4B00")
    draw_diagram_box(c, 680, 520, 420, 112, "KV 变换与元数据",
                     ["AES-GCM：每 block nonce 12B + tag 16B + AAD(key_id/seed/layer/kv)",
                      "META[\"crypto\"] / HostKVCache 保存 mode/alg/key_id/nonce/tag",
                      "host cache 命中：取出密文/混洗结果 → decode → 注入 KV buffer"],
                     fill="#FCF4FF", stroke="#B279A2",
                     title_color="#5A2A56")
    draw_arrow_label(c, 430, 106, 260, 230, "POST prefill", color="#4C78A8",
                     offset=-8)
    draw_arrow_label(c, 850, 106, 1010, 230, "POST decode", color="#54A24B",
                     offset=-8)
    draw_arrow_label(c, 260, 230, 430, 106, "prefill 完成", color="#4C78A8",
                     dash="5,4", offset=16)
    draw_arrow_label(c, 450, 346, 830, 346, "ZMQ META/ACK（控制面）", color="#F58518",
                     offset=-10)
    draw_arrow_label(c, 450, 398, 830, 398, "HcclSend / HcclRecv（KV 数据）", color="#E45756",
                     offset=18)
    c.line(450, 346, 450, 520, stroke="#F58518", width=1.4, dash="4,3")
    c.line(830, 346, 830, 520, stroke="#F58518", width=1.4, dash="4,3")
    c.line(450, 398, 450, 520, stroke="#E45756", width=1.4, dash="4,3")
    c.line(830, 398, 830, 520, stroke="#E45756", width=1.4, dash="4,3")
    c.save(path)


def diagram_sequence(path):
    c = SvgCanvas(1280, 760)
    c.text(640, 30, "一次 PD 请求的时序（含 KV 传输与 host cache）", size=18,
           weight="bold")
    xs = {"client": 100, "proxy": 340, "prefill": 660, "decode": 1040}
    labels = {
        "client": "Client",
        "proxy": "Proxy :9100",
        "prefill": "Prefill :7100\n(producer)",
        "decode": "Decode :7200\n(consumer)",
    }
    top = 70
    bottom = 700
    for k, x in xs.items():
        c.rect(x - 78, top, 156, 46, fill="#EEF3FA", stroke="#4C78A8", rx=8)
        for i, line in enumerate(labels[k].split("\n")):
            c.text(x, top + 20 + i * 16, line, size=12, weight="bold")
        c.line(x, top + 48, x, bottom, stroke="#8899AA", dash="5,5",
               width=1.2)
    steps = [
        ("client", "proxy", 145, "POST /v1/completions", "#4C78A8"),
        ("proxy", "prefill", 190, "POST prefill (max_tokens=1, X-Request-Id)", "#4C78A8"),
        ("prefill", "prefill", 235, "HCCL root info 握手 / 启动等待", "#999999"),
        ("prefill", "prefill", 282, "forward 计算 prompt KV；提取 block 张量", "#999999"),
        ("prefill", "prefill", 329, "encode(每 block)：XOR/正交/AES-CTR/AES-GCM", "#999999"),
        ("prefill", "decode", 378, "ZMQ META(layer,k/v,shape,dtype[,crypto])", "#F58518"),
        ("decode", "prefill", 414, "ZMQ ACK（consumer 即将 post HcclRecv）", "#F58518"),
        ("prefill", "decode", 452, "HcclSend(KV) / HcclRecv(KV)（同步）", "#E45756"),
        ("prefill", "prefill", 490, "host cache put(密文+meta, block_hash, LRU)", "#999999"),
        ("prefill", "proxy", 530, "prefill 完成", "#4C78A8"),
        ("proxy", "decode", 574, "POST decode（原始请求）", "#54A24B"),
        ("decode", "decode", 618, "start_load_kv：recv + decode 校验 + inject", "#999999"),
        ("decode", "client", 666, "流式 token 响应", "#54A24B"),
    ]
    for a, b, y, text, color in steps:
        x1, x2 = xs[a], xs[b]
        if a == b:
            c.path(f"M {x1-65:.0f} {y-8:.0f} h 130 v 26 h -130",
                   stroke=color, width=1.5, marker_end=True)
            c.text(x1, y - 14, text, size=11, fill=color)
        else:
            direction = 1 if x2 > x1 else -1
            c.line(x1 + direction * 4, y, x2 - direction * 4, y,
                   stroke=color, width=1.6, marker_end=True)
            c.text((x1 + x2) / 2, y - 7, text, size=11, fill=color)
    c.save(path)


def diagram_hostcache(path):
    c = SvgCanvas(1240, 650)
    c.text(620, 30, "CPU DRAM 前缀缓存（producer 侧）流程", size=18,
           weight="bold")
    draw_diagram_box(c, 60, 80, 360, 120, "请求到达 producer",
                     ["prompt_token_ids → compute_block_hashes()",
                      "链式 SHA-256，block_size=128",
                      "至少保留 1 block 参与计算"], fill="#EEF3FA")
    draw_diagram_box(c, 520, 80, 300, 120, "HostKVCache（CPU DRAM）",
                     ["OrderedDict + LRU（默认 100GB）",
                      "按 block_hash 存每层 k/v (+crypto meta)",
                      "模块级单例：scheduler/worker 同进程共享"],
                     fill="#FFF9ED", stroke="#F58518")
    draw_diagram_box(c, 900, 80, 280, 120, "命中判定",
                     ["整段前缀连续命中 block 数 n",
                      "n = min(命中数, (len-1)//128)",
                      "返回 n*128 个 external tokens"],
                     fill="#F4FBF4", stroke="#54A24B")
    draw_diagram_box(c, 60, 290, 360, 150, "cache 命中（warm）",
                     ["start_load_kv → _load_prefix_from_host_cache",
                      "取 CPU 密文/混淆结果 + meta",
                      "GCM：CPU 解密校验 tag/AAD；其余：确定性逆变换",
                      "H2D 注入 producer KV buffer（明文）"],
                     fill="#F4FBF4", stroke="#54A24B")
    draw_diagram_box(c, 520, 290, 300, 150, "forward 计算剩余 token",
                     ["只计算未命中的 suffix",
                      "save_kv_layer extract 请求 block 张量",
                      "encode：逐 block 变换（GCM 新 nonce/tag）"],
                     fill="#F3F8FF")
    draw_diagram_box(c, 900, 290, 280, 150, "发送 & 写缓存",
                     ["HCCL send_tensor(encoded + crypto meta)",
                      "host_cache.put_layer(block_hash, encoded_k/v, meta)",
                      "跨卡 HCCL 仍全量发送 prompt KV"],
                     fill="#FCF4FF", stroke="#B279A2")
    draw_diagram_box(c, 340, 510, 560, 96, "cache 未命中（cold）",
                     ["正常 prefill 计算全部 prompt KV",
                      "save_kv_layer encode → HCCL send + host cache put",
                      "同 prompt 下一次请求进入 warm 路径"],
                     fill="#EEF3FA")
    draw_arrow_label(c, 420, 140, 520, 140, "查询", color="#4C78A8", offset=-8)
    draw_arrow_label(c, 820, 140, 900, 140, "命中块数", color="#4C78A8", offset=-8)
    draw_arrow_label(c, 1040, 200, 1040, 290, "hit", color="#54A24B", offset=12)
    draw_arrow_label(c, 900, 365, 820, 365, "命中 prefix", color="#54A24B", offset=-8)
    draw_arrow_label(c, 820, 365, 520, 365, "注入明文 KV", color="#54A24B", offset=12)
    draw_arrow_label(c, 520, 365, 420, 365, "save_kv_layer", color="#4C78A8", offset=-8)
    draw_arrow_label(c, 520, 240, 420, 290, "miss → cold", color="#F58518", offset=4)
    draw_arrow_label(c, 620, 510, 620, 440, "cold 路径写缓存", color="#B279A2", offset=10)
    c.save(path)


def diagram_crypto_flow(path):
    c = SvgCanvas(1280, 680)
    c.text(640, 30, "KV 加解密/混淆与 host cache / HCCL 联动", size=18,
           weight="bold")
    draw_diagram_box(c, 40, 70, 360, 130, "① producer 明文 KV",
                     ["prompt forward 得到 per-layer KV buffer",
                      "[k, v] 列表，block shape [128,4,128] bf16",
                      "按 request.block_ids 提取每个 block 原始张量"],
                     fill="#F3F8FF")
    draw_diagram_box(c, 470, 70, 380, 130, "② encode（每 block 独立）",
                     ["xor：base_mask XOR per-block tweak",
                      "orthogonal：X @ Q^T（Q 每层/kv 缓存；密文 fp32）",
                      "aes_ctr：逐块派生 key + 异步 NPU 算子",
                      "aes_gcm：CPU 算子，随机 nonce + AAD + 16B tag"],
                     fill="#FCF4FF", stroke="#B279A2")
    draw_diagram_box(c, 920, 70, 320, 130, "③ 密文/混洗结果",
                     ["shape 与原 KV 相同（orth 为 fp32）",
                      "aes_gcm 携带 BlockCryptoMeta(mode/alg/key_id/nonce/tag)",
                      "原明文 not stored in host cache"],
                     fill="#FFF9ED", stroke="#F58518")
    draw_diagram_box(c, 40, 300, 360, 150, "④ 双路径写入",
                     ["HCCL send_tensor(encoded, crypto_meta)",
                      "META = request_id/layer/shape/dtype/numel + crypto",
                      "host_cache.put_layer(block_hash, encoded_k/v, meta)"],
                     fill="#F4FBF4", stroke="#54A24B")
    draw_diagram_box(c, 470, 300, 380, 150, "⑤ consumer / cache load 校验",
                     ["consumer recv_tensor_with_meta() 得密文+meta",
                      "按 seed/layer/kv/block_index/key_id 重建 AAD",
                      "aes_gcm decrypt 校验 tag（失败抛错拒绝注入）",
                      "其他模式按确定性参数逆变换"],
                     fill="#F4FBF4", stroke="#54A24B")
    draw_diagram_box(c, 920, 300, 320, 150, "⑥ 明文注入",
                     ["write back 到 producer/decoder KV buffer",
                      "producer warm：CPU cache 解密后 H2D",
                      "consumer：解码后 H2D 注入 start_load_kv"],
                     fill="#F3F8FF")
    draw_diagram_box(c, 300, 520, 680, 100, "安全边界（当前阶段）",
                     ["主密钥：KV_CRYPTO_KEY / crypto_key（假设握手后已确认，带外配置）",
                      "META/ACK 控制面尚未加密；GCM tag 提供每 block 完整性但不防重放",
                      "后续：NPU AES-GCM 算子替换、握手认证、nonce/counter 管理与轮换"],
                     fill="#FFF2F0", stroke="#E45756",
                     title_color="#8A1F1F")
    draw_arrow_label(c, 400, 135, 470, 135, "encode", color="#4C78A8", offset=-8)
    draw_arrow_label(c, 850, 135, 920, 135, "ciphertext+meta", color="#4C78A8", offset=-8)
    draw_arrow_label(c, 220, 200, 220, 300, "send/store", color="#54A24B", offset=12)
    draw_arrow_label(c, 760, 200, 660, 300, "META + HCCL KV", color="#E45756", offset=-6)
    draw_arrow_label(c, 850, 375, 920, 375, "解密后明文", color="#4C78A8", offset=-8)
    draw_arrow_label(c, 400, 375, 470, 375, "decode/verify", color="#54A24B", offset=-8)
    c.save(path)


def load_metrics(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def series_for_modes(mode_dict, metric_key, modes=None):
    modes = modes or MODE_ORDER
    return [{
        "name": m,
        "color": MODE_COLORS.get(m, SERIES_COLORS[i % len(SERIES_COLORS)]),
        "values": [mode_dict.get(m, {}).get(metric_key) for m in modes],
    } for i, m in enumerate(modes)]


def build_charts(metrics_path: str, out_dir: str):
    m = load_metrics(metrics_path)
    os.makedirs(out_dir, exist_ok=True)
    diagram_architecture(os.path.join(out_dir, "architecture_overall.svg"))
    diagram_sequence(os.path.join(out_dir, "sequence_request.svg"))
    diagram_hostcache(os.path.join(out_dir, "flow_hostcache.svg"))
    diagram_crypto_flow(os.path.join(out_dir, "flow_crypto_hostcache.svg"))

    # micro charts
    for key, label in (("768tok_6blk", "6 blocks / 768 tokens"),
                       ("2048tok_16blk", "16 blocks / 2048 tokens")):
        data = m["micro"].get(key, {})
        modes = [x for x in MODE_ORDER if x in data]
        if not modes:
            continue
        lat_series = [
            {"name": "encode", "color": "#4C78A8",
             "values": [data[x].get("encode_median_s") for x in modes]},
            {"name": "decode", "color": "#F58518",
             "values": [data[x].get("decode_median_s") for x in modes]},
        ]
        grouped_bar_chart(
            os.path.join(out_dir, f"micro_{key}_latency.svg"),
            f"变换算子微基准（{label}）：encode/decode 延迟",
            modes, lat_series, "时间 (s)", fmt="{:.3f}", show_values=True)
        tput_series = [
            {"name": "encode 明文 MiB/s", "color": "#4C78A8",
             "values": [data[x].get("encode_plaintext_mib_s") for x in modes]},
            {"name": "decode 明文 MiB/s", "color": "#72B7B2",
             "values": [data[x].get("decode_plaintext_mib_s") for x in modes]},
            {"name": "encode 密文 MiB/s", "color": "#E45756",
             "values": [data[x].get("encode_encoded_mib_s") for x in modes]},
            {"name": "decode 密文 MiB/s", "color": "#54A24B",
             "values": [data[x].get("decode_encoded_mib_s") for x in modes]},
        ]
        grouped_bar_chart(
            os.path.join(out_dir, f"micro_{key}_throughput.svg"),
            f"变换算子微基准（{label}）：吞吐（明文/密文字节）",
            modes, tput_series, "吞吐 (MiB/s)", fmt="{:.0f}")

    # repeated 660 prefix cache
    rep = m["repeated"]
    rmodes = [x for x in MODE_ORDER if x in rep]

    def rep_vals(kind, metric):
        return [rep[x].get(kind, {}).get(metric) for x in rmodes]

    grouped_bar_chart(
        os.path.join(out_dir, "prefix_660_cold_warm_latency.svg"),
        "重复前缀 host cache（660 tokens）：cold/warm 延迟",
        rmodes,
        [
            {"name": "cold TTFT (s)", "color": "#4C78A8",
             "values": rep_vals("cold", "ttft_median_s")},
            {"name": "cold 总耗时 (s)", "color": "#72B7B2",
             "values": rep_vals("cold", "total_median_s")},
            {"name": "warm TTFT (s)", "color": "#F58518",
             "values": rep_vals("warm", "ttft_median_s")},
            {"name": "warm 总耗时 (s)", "color": "#E45756",
             "values": rep_vals("warm", "total_median_s")},
        ], "时间 (s)", width=1160, height=560, fmt="{:.2f}")
    grouped_bar_chart(
        os.path.join(out_dir, "prefix_660_tok_s.svg"),
        "重复前缀 host cache（660 tokens）：输出 tok/s",
        rmodes,
        [
            {"name": "cold overall tok/s", "color": "#4C78A8",
             "values": rep_vals("cold", "overall_tok_s_median")},
            {"name": "warm overall tok/s", "color": "#72B7B2",
             "values": rep_vals("warm", "overall_tok_s_median")},
            {"name": "cold generation tok/s", "color": "#F58518",
             "values": rep_vals("cold", "generation_tok_s_median")},
            {"name": "warm generation tok/s", "color": "#E45756",
             "values": rep_vals("warm", "generation_tok_s_median")},
        ], "输出 token 吞吐 (tok/s)", width=1160, height=560, fmt="{:.2f}")
    grouped_bar_chart(
        os.path.join(out_dir, "prefix_660_kv_throughput.svg"),
        "重复前缀 host cache（660 tokens）：有效 KV 字节吞吐",
        rmodes,
        [
            {"name": "cold KV@TTFT (MiB/s)", "color": "#4C78A8",
             "values": rep_vals("cold", "effective_kv_mib_s_ttft_median")},
            {"name": "warm KV@TTFT (MiB/s)", "color": "#72B7B2",
             "values": rep_vals("warm", "effective_kv_mib_s_ttft_median")},
            {"name": "cold KV@total (MiB/s)", "color": "#F58518",
             "values": rep_vals("cold", "effective_kv_mib_s_total_median")},
            {"name": "warm KV@total (MiB/s)", "color": "#E45756",
             "values": rep_vals("warm", "effective_kv_mib_s_total_median")},
        ], "有效 KV 吞吐 (MiB/s)", width=1160, height=560, fmt="{:.1f}")

    # bench short/long per input length
    for inlen in ("128", "2048"):
        b = m["bench"].get(inlen, {})
        modes = [x for x in MODE_ORDER if x in b]
        if not modes:
            continue
        rows = {mode: b[mode]["median_of_3_runs"] for mode in modes}
        grouped_bar_chart(
            os.path.join(out_dir, f"bench_{inlen}_latency.svg"),
            f"vllm bench serve（输入 {inlen} tokens）：TTFT / TPOT",
            modes,
            [
                {"name": "Mean TTFT (ms)", "color": "#4C78A8",
                 "values": [rows[x]["mean_ttft_ms"] for x in modes]},
                {"name": "P99 TTFT (ms)", "color": "#F58518",
                 "values": [rows[x]["p99_ttft_ms"] for x in modes]},
                {"name": "Mean TPOT (ms)", "color": "#54A24B",
                 "values": [rows[x]["mean_tpot_ms"] for x in modes]},
            ], "时间 (ms)", fmt="{:.1f}")
        multi_bar_chart(
            os.path.join(out_dir, f"bench_{inlen}_token_throughput.svg"),
            f"vllm bench serve（输入 {inlen} tokens）：token / request 吞吐",
            [
                {"title": "Output token throughput",
                 "categories": modes,
                 "series": [
                     {"name": "output tok/s", "color": "#4C78A8",
                      "values": [rows[x]["output_throughput"] for x in modes]}],
                 "y_label": "tok/s", "fmt": "{:.2f}"},
                {"title": "Total token throughput",
                 "categories": modes,
                 "series": [
                     {"name": "total tok/s", "color": "#54A24B",
                      "values": [rows[x]["total_token_throughput"] for x in modes]}],
                 "y_label": "tok/s", "fmt": "{:.1f}"},
                {"title": "Request throughput",
                 "categories": modes,
                 "series": [
                     {"name": "req/s", "color": "#F58518",
                      "values": [rows[x]["request_throughput"] for x in modes]}],
                 "y_label": "req/s", "fmt": "{:.3f}"},
            ], width=1500, height=430, columns=3)
        multi_bar_chart(
            os.path.join(out_dir, f"bench_{inlen}_kv_throughput.svg"),
            f"vllm bench serve（输入 {inlen} tokens）：KV 载荷与字节吞吐",
            [
                {"title": "KV payload / request",
                 "categories": modes,
                 "series": [
                     {"name": "MiB/request", "color": "#B279A2",
                      "values": [b[x]["kv_payload_mib"] for x in modes]}],
                 "y_label": "MiB/request", "fmt": "{:.1f}"},
                {"title": "Effective KV @ Mean TTFT",
                 "categories": modes,
                 "series": [
                     {"name": "MiB/s", "color": "#4C78A8",
                      "values": [rows[x]["effective_kv_mib_s_ttft"] for x in modes]}],
                 "y_label": "MiB/s", "fmt": "{:.1f}"},
                {"title": "Aggregate KV throughput (bench duration)",
                 "categories": modes,
                 "series": [
                     {"name": "MiB/s", "color": "#54A24B",
                      "values": [rows[x]["aggregate_kv_mib_s_bench"] for x in modes]}],
                 "y_label": "MiB/s", "fmt": "{:.2f}"},
            ], width=1500, height=430, columns=3)
        stage = m.get("stage", {})
        scenario = "short_128" if inlen == "128" else "long_2048"
        stage_series = []
        for op in OP_ORDER:
            vals = []
            any_val = False
            for mode in modes:
                v = (stage.get(mode, {}).get(scenario, {})
                     .get(op, {}).get("throughput_mib_s"))
                vals.append(v)
                if v is not None:
                    any_val = True
            if any_val:
                stage_series.append({
                    "name": op, "color": OP_COLORS.get(op, "#888888"),
                    "values": vals})
        if stage_series:
            grouped_bar_chart(
                os.path.join(out_dir, f"stage_{inlen}_throughput.svg"),
                f"运行期阶段吞吐（输入 {inlen} tokens）：各自数据字节 / 操作耗时",
                modes, stage_series, "吞吐 (MiB/s)", width=1160, height=540,
                fmt="{:.0f}")

    # length scaling line charts
    if "128" in m["bench"] and "2048" in m["bench"]:
        x_vals = [128, 2048]
        for fname, metric, title, y_label, fmt in (
            ("length_scaling_ttft.svg", "mean_ttft_ms",
             "输入长度扩展：Mean TTFT", "Mean TTFT (ms)", "{:.0f}"),
            ("length_scaling_output_tok_s.svg", "output_throughput",
             "输入长度扩展：输出 token 吞吐", "output tok/s", "{:.1f}"),
            ("length_scaling_kv_throughput.svg", "effective_kv_mib_s_ttft",
             "输入长度扩展：有效 KV 字节吞吐 (@TTFT)", "MiB/s", "{:.1f}"),
        ):
            series = []
            for mode in MODE_ORDER:
                if mode not in m["bench"]["128"]:
                    continue
                vals = [
                    m["bench"]["128"][mode]["median_of_3_runs"][metric],
                    m["bench"]["2048"][mode]["median_of_3_runs"][metric],
                ]
                series.append({
                    "name": mode, "color": MODE_COLORS[mode],
                    "values": vals})
            line_chart(os.path.join(out_dir, fname), title, x_vals,
                       ["128 tokens (1 block)", "2048 tokens (16 blocks)"],
                       series, y_label, fmt=fmt)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="benchmarks/kv_crypto/metrics.json")
    ap.add_argument("--outdir", default="docs/figures/kv_crypto")
    args = ap.parse_args()
    build_charts(args.metrics, args.outdir)
    print("charts written to", args.outdir)
