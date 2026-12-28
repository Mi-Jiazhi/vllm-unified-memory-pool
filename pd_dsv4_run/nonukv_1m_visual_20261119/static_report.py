"""Embed readable tables and SVG charts before JavaScript enhancement."""

import html
import math
import re


def fmt(value, digits=2):
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:,.{digits}f}"


def table(headings, rows):
    head = "".join(f"<th>{html.escape(str(x))}</th>" for x in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def inject(document, element_id, content):
    pattern = (
        rf'(<(?P<tag>[\w-]+)\b[^>]*\bid="{re.escape(element_id)}"[^>]*>)'
        rf"[\s\S]*?(</(?P=tag)\s*>)"
    )
    result, count = re.subn(pattern, lambda m: m[1] + content + m[3], document)
    if count != 1:
        raise ValueError(f"Expected one element: {element_id}, found {count}")
    return result


def card(title, unit, content):
    return (
        '<div class="card"><h3>'
        + html.escape(title)
        + '</h3><div class="unit">'
        + html.escape(unit)
        + "</div>"
        + content
        + "</div>"
    )


def legend(series):
    return (
        '<div class="legend">'
        + "".join(
            '<span><i style="background:'
            + s["color"]
            + '"></i>'
            + html.escape(s["name"])
            + "</span>"
            for s in series
        )
        + "</div>"
    )


def chart(series, x_range=None, y_max=None, x_log=False, labels=None, events=()):
    points = [
        p
        for s in series
        for p in s["points"]
        if p[1] is not None and math.isfinite(p[1])
    ]
    if not points:
        return '<p class="missing">没有可用观测</p>'
    xmin, xmax = x_range or (min(p[0] for p in points), max(p[0] for p in points))
    if x_log:
        xmin = max(xmin, 0.01)
    xmax = max(xmax, xmin * 1.01 if x_log else xmin + 0.01)
    ymax = y_max or max(1, max(p[1] for p in points) * 1.1)
    width, height, left, right, top, bottom = 600, 270, 57, 15, 18, 35

    def x(value):
        if x_log:
            ratio = (math.log10(max(value, xmin)) - math.log10(xmin)) / (
                math.log10(xmax) - math.log10(xmin)
            )
        else:
            ratio = (value - xmin) / (xmax - xmin)
        return left + ratio * (width - left - right)

    def y(value):
        return top + (1 - value / ymax) * (height - top - bottom)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 270" '
        'role="img" aria-label="内嵌静态数据图">'
    ]
    for i in range(5):
        value = ymax * i / 4
        svg.append(
            f'<line x1="{left}" x2="585" y1="{y(value):.2f}" '
            f'y2="{y(value):.2f}" stroke="#e9edf3"/>'
        )
        label = fmt(value / 1000, 1) + "k" if value >= 1000 else fmt(value, 1)
        svg.append(
            f'<text x="50" y="{y(value) + 4:.2f}" text-anchor="end" '
            f'font-size="10" fill="#7a8796">{label}</text>'
        )
    ticks = (
        list(labels)
        if labels
        else (
            [
                10 ** (math.log10(xmin) + i * (math.log10(xmax) - math.log10(xmin)) / 4)
                for i in range(5)
            ]
            if x_log
            else [xmin + i * (xmax - xmin) / 5 for i in range(6)]
        )
    )
    for value in ticks:
        text = (
            labels[value]
            if labels
            else (fmt(value / 1000, 1) + "k" if value >= 1000 else fmt(value, 1))
        )
        svg.append(
            f'<text x="{x(value):.2f}" y="257" text-anchor="middle" '
            f'font-size="10" fill="#7a8796">{html.escape(text)}</text>'
        )
    for s in series:
        path = []
        connected = False
        for a, b in s["points"]:
            if b is None or not math.isfinite(b) or not xmin <= a <= xmax:
                connected = False
                continue
            path.append(f"{'L' if connected else 'M'}{x(a):.2f},{y(b):.2f}")
            connected = True
            if len(s["points"]) <= 6:
                svg.append(
                    f'<circle cx="{x(a):.2f}" cy="{y(b):.2f}" '
                    f'r="3.5" fill="{s["color"]}"><title>'
                    f"{html.escape(s['name'])}: {fmt(b)}</title></circle>"
                )
        svg.append(
            f'<path d="{" ".join(path)}" fill="none" '
            f'stroke="{s["color"]}" stroke-width="1.9"/>'
        )
    for event in events:
        value = event["minute"]
        if xmin <= value <= xmax:
            svg.append(
                f'<line x1="{x(value):.2f}" x2="{x(value):.2f}" '
                'y1="18" y2="235" stroke="#d65a52" '
                'stroke-dasharray="4 3"><title>'
                + html.escape(event["instance"] + " 崩溃")
                + "</title></line>"
            )
    svg.append("</svg>")
    return legend(series) + "".join(svg)


def populate_static_report(document, data):
    runs = data["runs"]
    by_key = {r["key"]: r for r in runs}
    selected = by_key["p320"]
    window = "tail"

    def w(run):
        return run["windows"][window]

    def total(run, role, key):
        return sum(v[key] or 0 for n, v in run["peaks"].items() if n[0] == role)

    def peak(run):
        return max(v["kv"] or 0 for n, v in run["peaks"].items() if n[0] == "d")

    def comparisons(getter):
        return [
            {
                "name": "双修复趋势",
                "color": "#99a8b7",
                "points": [(r["concurrency"], getter(r)) for r in runs if r["fixed"]],
            },
            *[
                {
                    "name": r["name"],
                    "color": r["color"],
                    "points": [(r["concurrency"], getter(r))],
                }
                for r in runs
            ],
        ]

    content = {
        "total-good": fmt(
            sum(r["counts"]["success_records"] for r in runs if r["fixed"]), 0
        ),
        "window-note": "后半窗口 [900,1800) · 静态默认视图",
        "generated-at": html.escape("汇总生成：" + data["generated"]),
        "range-text": "0.00–30.00 min · 静态默认视图",
    }
    content["headline-table"] = table(
        [
            "运行",
            "成功",
            "错误 / 取消",
            "全窗 tok/s",
            "后半 tok/s",
            "TTFT mean / p50 s",
            "D / P累计抢占",
            "状态",
        ],
        [
            [
                r["name"],
                r["counts"]["success_records"],
                (
                    f"{r['counts']['error_records']} / "
                    f"{r['counts']['final_requests_cancelled']}"
                ),
                fmt(r["windows"]["full"]["throughput_official"]),
                fmt(w(r)["throughput_est"]),
                (
                    f"{fmt(r['overall']['ttft']['mean'])} / "
                    f"{fmt(r['overall']['ttft']['p50'])}"
                ),
                f"{total(r, 'd', 'preempt'):g} / {total(r, 'p', 'preempt'):g}",
                "完成 / 零客户端错误" if r["fixed"] else "编排完成 / d1、d3崩溃",
            ]
            for r in runs
        ],
    )
    content["window-table"] = table(
        [
            "运行",
            "覆盖时段 s",
            "吞吐 tok/s",
            "发起 / 成功",
            "完成成功 / 错误",
            "TTFT mean / p99 s",
            "ITL mean ms",
            "D覆盖率",
        ],
        [
            [
                r["name"],
                f"{w(r)['a']:.0f}–{w(r)['b']:.0f}",
                fmt(w(r)["throughput_est"]),
                f"{w(r)['started']} / {w(r)['success']}",
                f"{w(r)['done_success']} / {w(r)['done_errors']}",
                (
                    f"{fmt(w(r)['stats']['ttft']['mean'])} / "
                    f"{fmt(w(r)['stats']['ttft']['p99'])}"
                ),
                fmt(w(r)["stats"]["itl"]["mean"]),
                fmt(w(r)["d"]["coverage_mean"] * 100, 1) + "%",
            ]
            for r in runs
        ],
    )
    trend_defs = [
        ("输出吞吐", "tok/s · 后半窗口", lambda r: w(r)["throughput_est"], None),
        (
            "每卡输出吞吐",
            "tok/s/GPU · 64卡",
            lambda r: w(r)["throughput_est"] / 64,
            None,
        ),
        (
            "TTFT 均值",
            "秒 · 后半窗口发起成功请求",
            lambda r: w(r)["stats"]["ttft"]["mean"],
            None,
        ),
        ("ITL 均值", "毫秒 · 成功请求", lambda r: w(r)["stats"]["itl"]["mean"], None),
        ("D KV全周期峰值", "% · 全采样期间", peak, 100),
        ("P全周期累计抢占", "次", lambda r: total(r, "p", "preempt"), None),
        (
            "D观测累计生成速率",
            "tok/s · counter增量/窗口",
            lambda r: w(r)["d"]["counters"]["generated"] / 900,
            None,
        ),
        (
            "MTP平均接受长度",
            "1 + accepted/drafts",
            lambda r: 1
            + w(r)["d"]["counters"]["accepted"] / w(r)["d"]["counters"]["drafts"]
            if w(r)["d"]["counters"]["drafts"]
            else None,
            None,
        ),
    ]
    content["trend-grid"] = "".join(
        card(
            title,
            unit,
            chart(
                comparisons(getter),
                labels={128: "P128", 256: "P256", 320: "P320"},
                y_max=limit,
            ),
        )
        for title, unit, getter, limit in trend_defs
    )
    content["five-chart"] = chart(
        [
            {
                "name": r["name"],
                "color": r["color"],
                "points": [
                    ((b["a"] + b["b"]) / 2, b["throughput_est"]) for b in r["five"]
                ],
            }
            for r in runs
        ],
        x_range=(0, 30),
        events=runs[0]["fatal_events"],
    )
    content["timeline-info"] = (
        "双修复 P320 · 10秒时序静态视图 · D抢占0 / P抢占57 · D KV峰值92.11%"
    )
    timeline_defs = [
        (
            "输出吞吐",
            "tok/s · 客户端区间估算 / 服务端counter",
            [("thr", "客户端估算", "#3276bf"), ("server_thr", "D观测生成", "#168879")],
            None,
        ),
        (
            "P/D运行与排队",
            "请求",
            [
                ("prun", "P运行", "#d65a52"),
                ("pwait", "P等待", "#db9b40"),
                ("drun", "D运行", "#3276bf"),
                ("dwait", "D等待", "#7b61a8"),
            ],
            None,
        ),
        (
            "各D KV使用率",
            "% · 10秒均值",
            [
                (f"inst.d{i}.kv", f"d{i}", color)
                for i, color in enumerate(("#3276bf", "#168879", "#7b61a8", "#db9b40"))
            ],
            100,
        ),
        (
            "P/D GPU利用率",
            "% · 实例八卡均值",
            [("pgpu", "P GPU", "#d65a52"), ("dgpu", "D GPU", "#3276bf")],
            100,
        ),
        (
            "每10秒抢占增量",
            "次",
            [("ppre", "P", "#d65a52"), ("dpre", "D", "#3276bf")],
            None,
        ),
        ("成功请求TTFT", "秒", [("ttft", "TTFT", "#d65a52")], None),
        ("成功请求ITL", "毫秒", [("itl", "ITL", "#3276bf")], None),
        (
            "容量 / Deferred队列",
            "请求",
            [
                ("pcapacity", "P容量等待", "#db9b40"),
                ("pdeferred", "P deferred", "#d65a52"),
                ("dcapacity", "D容量等待", "#3276bf"),
                ("ddeferred", "D deferred", "#7b61a8"),
            ],
            None,
        ),
        ("D遥测响应实例数", "完整响应为4", [("dhealthy", "D响应", "#168879")], 4),
        ("错误记录完成数", "请求 / 10秒", [("errors", "错误", "#d65a52")], None),
    ]
    timeline_cards = []
    for title, unit, definitions, limit in timeline_defs:
        series = []
        for key, name, color in definitions:
            points = []
            for row in selected["timeline"]:
                value = row
                for part in key.split("."):
                    value = value.get(part) if isinstance(value, dict) else None
                points.append((row["t"], value))
            series.append({"name": name, "color": color, "points": points})
        timeline_cards.append(
            card(title, unit, chart(series, x_range=(0, 30), y_max=limit))
        )
    content["timeline-grid"] = "".join(timeline_cards)
    heat_rows = []
    for r in runs:
        row = [r["name"]]
        for i in range(15):
            values = [
                v["kv"]
                for b in r["timeline"]
                if i * 2 <= b["t"] < (i + 1) * 2
                for n, v in b["inst"].items()
                if n[0] == "d" and v["kv"] is not None
            ]
            row.append(fmt(max(values), 1) if values else "缺测")
        heat_rows.append(row)
    content["heat-table"] = table(
        ["运行", *[f"{i * 2}–{i * 2 + 2}m" for i in range(15)]], heat_rows
    )
    phases = [
        ("P排队", "p", "request_queue_time", "#db9b40"),
        ("P预填充", "p", "request_prefill_time", "#d65a52"),
        ("D排队", "d", "request_queue_time", "#3276bf"),
        ("D解码", "d", "request_decode_time", "#168879"),
    ]
    phase_series = [
        {
            "name": name,
            "color": color,
            "points": [(i, w(r)[role][key][phase]) for i, r in enumerate(runs)],
        }
        for name, role, phase, color in phases
        for key in ["phases"]
    ]
    run_labels = {i: r["name"] for i, r in enumerate(runs)}
    handoff_series = [
        {
            "name": r["name"],
            "color": r["color"],
            "points": [
                (i, r["handoff"][key]["mean"])
                for i, key in enumerate(("p_response", "after_p", "d_stream"))
            ],
        }
        for r in runs
    ]
    content["latency-grid"] = card(
        "服务端阶段均值",
        "秒 · 后半窗口histogram完成请求，非客户端E2E人群",
        chart(phase_series, labels=run_labels),
    ) + card(
        "代理交接时刻",
        "秒 · P返回200且有D首块的代理交集",
        chart(handoff_series, labels={0: "P返回", 1: "P后首块", 2: "D流区间"}),
    )
    content["phase-note"] = (
        "后半窗口 P256→P320：P排队12.06→25.47s，D排队8.15→18.05s；"
        "D decode33.96→34.39s。主要变化在等待，不能仅据此定位某层kernel。"
    )
    content["handoff-table"] = table(
        [
            "运行",
            "时刻匹配数",
            "P返回mean s",
            "P后首块mean / p99 s",
            "D流区间mean s",
            "代理接收 / 客户端成功",
        ],
        [
            [
                r["name"],
                r["handoff"]["after_p"]["count"],
                fmt(r["handoff"]["p_response"]["mean"]),
                (
                    f"{fmt(r['handoff']['after_p']['mean'])} / "
                    f"{fmt(r['handoff']['after_p']['p99'])}"
                ),
                fmt(r["handoff"]["d_stream"]["mean"]),
                f"{sum(r['routes']['p'].values())} / {r['counts']['success_records']}",
            ]
            for r in runs
        ],
    )
    content["cdf-grid"] = "".join(
        card(
            title,
            unit + " · 横轴对数 / 纵轴百分位",
            chart(
                [
                    {"name": r["name"], "color": r["color"], "points": r["cdfs"][key]}
                    for r in runs
                ],
                x_log=True,
                y_max=100,
            ),
        )
        for key, title, unit in (
            ("ttft", "TTFT CDF", "s"),
            ("itl", "ITL CDF", "ms"),
            ("input", "输入长度 CDF", "tokens"),
            ("e2e", "E2E CDF", "s"),
        )
    )
    groups = selected["length_groups"]
    content["length-table"] = table(
        ["输入桶", "成功数", "TTFT mean / p99 s", "ITL mean ms", "E2E mean s"],
        [
            [
                g["label"],
                g["count"],
                f"{fmt(g['ttft']['mean'])} / {fmt(g['ttft']['p99'])}",
                fmt(g["itl"]["mean"]),
                fmt(g["e2e"]["mean"]),
            ]
            for g in groups
        ],
    )
    content["length-note"] = "双修复P320：5939条成功记录均有输入长度计数。"
    labels = {i: g["label"] for i, g in enumerate(groups)}
    content["length-grid"] = "".join(
        card(
            title,
            unit,
            chart(
                [
                    {
                        "name": selected["name"],
                        "color": selected["color"],
                        "points": [
                            (i, g["count"] if key == "count" else g["ttft"]["mean"])
                            for i, g in enumerate(groups)
                        ],
                    }
                ],
                labels=labels,
            ),
        )
        for key, title, unit in (
            ("count", "成功输入长度分布", "请求数"),
            ("ttft", "输入桶TTFT", "秒 · 均值"),
        )
    )
    sources = [
        ("local_cache_hit", "P本地KV", "#3276bf"),
        ("external_kv_transfer", "P外部KV", "#168879"),
        ("local_compute", "P新计算", "#db9b40"),
    ]
    source_series = [
        {
            "name": name,
            "color": color,
            "points": [
                (
                    i,
                    100
                    * w(r)["p"]["sources"][key]
                    / max(1, sum(w(r)["p"]["sources"].values())),
                )
                for i, r in enumerate(runs)
            ],
        }
        for key, name, color in sources
    ]
    content["cache-grid"] = card(
        "P前缀来源",
        "% · 后半窗口token来源",
        chart(source_series, labels=run_labels, y_max=100),
    ) + card(
        "MTP draft token接受率",
        "% · accepted / draft_tokens",
        chart(
            comparisons(
                lambda r: 100
                * w(r)["d"]["counters"]["accepted"]
                / w(r)["d"]["counters"]["draft_tokens"]
                if w(r)["d"]["counters"]["draft_tokens"]
                else None
            ),
            labels={128: "P128", 256: "P256", 320: "P320"},
            y_max=100,
        ),
    )
    cache_rows = []
    for r in runs:
        p, d = w(r)["p"]["counters"], w(r)["d"]["counters"]
        cache_rows.append(
            [
                r["name"],
                (
                    f"{fmt(p['store_load_get_count'], 0)} / "
                    f"{fmt(p['store_load_get_bytes'] / 1e9, 1)}"
                ),
                fmt(1000 * p["store_load_get_seconds"] / p["store_load_get_count"])
                if p["store_load_get_count"]
                else "—",
                fmt(p["store_save_put_bytes"] / 1e9, 1),
                f"{fmt(d['nixl_count'], 0)} / {fmt(d['nixl_bytes'] / 1e9, 1)}",
                fmt(1000 * d["nixl_time"] / d["nixl_count"])
                if d["nixl_count"]
                else "—",
                fmt(1 + d["accepted"] / d["drafts"]) if d["drafts"] else "—",
            ]
        )
    content["cache-table"] = table(
        [
            "运行",
            "P get次 / GB",
            "get均值ms",
            "P put GB",
            "D NIXL次数 / GB",
            "xfer均值ms",
            "MTP接受长度",
        ],
        cache_rows,
    )
    instance_rows = []
    for n, value in w(selected)["instances"].items():
        gauges, counters = value["gauges"], value["counters"]
        capacity = selected["startup"][n]["kv_tokens_min"]
        instance_rows.append(
            [
                n,
                " + ".join(value["hosts"]) + " / " + value["gpus"],
                fmt(capacity / 1e6 if capacity else None),
                f"{fmt(gauges['run']['mean'], 1)} / {fmt(gauges['run']['max'], 0)}",
                (
                    f"{fmt(gauges['capacity']['mean'], 1)} / "
                    f"{fmt(gauges['deferred']['mean'], 1)}"
                ),
                f"{fmt(gauges['kv']['mean'], 1)} / {fmt(gauges['kv']['max'], 1)}",
                fmt(gauges["gpu"]["mean"], 1),
                fmt(counters["preempt"], 1),
                fmt(selected["peaks"][n]["preempt"], 0),
                *[
                    fmt(value["phases"][p])
                    for p in (
                        "request_queue_time",
                        "request_prefill_time",
                        "request_decode_time",
                    )
                ],
                fmt(counters["store_load_get_bytes"] / 1e9, 1),
                fmt(counters["generated"] / 900, 1),
                fmt(value["coverage"] * 100, 1) + "%",
            ]
        )
    content["instance-table"] = table(
        [
            "实例",
            "主机 / GPUs",
            "逻辑KV(M)",
            "run均值 / 峰值",
            "capacity / deferred均值",
            "KV均值 / 峰值%",
            "GPU均值%",
            "窗口抢占",
            "全周期抢占",
            "排队s",
            "prefill s",
            "decode s",
            "Store get GB",
            "生成tok/s",
            "覆盖率",
        ],
        instance_rows,
    )
    content["instance-note"] = (
        "双修复P320 · 后半窗口；逻辑KV为布局派生容量，阶段均值为histogram完成请求。"
    )
    content["route-table"] = table(
        ["角色", "实例0", "实例1", "实例2", "实例3", "代理接收总数"],
        [
            [
                role.upper(),
                *[selected["routes"][role].get(str(i), 0) for i in range(4)],
                sum(selected["routes"][role].values()),
            ]
            for role in ("p", "d")
        ],
    )
    a, b = by_key["p256"], selected
    compare_defs = [
        ("后半窗口吞吐tok/s", lambda r: w(r)["throughput_est"]),
        ("TTFT均值s", lambda r: w(r)["stats"]["ttft"]["mean"]),
        ("TTFT p99 s", lambda r: w(r)["stats"]["ttft"]["p99"]),
        ("ITL均值ms", lambda r: w(r)["stats"]["itl"]["mean"]),
        ("全阶段成功", lambda r: r["counts"]["success_records"]),
        ("全阶段错误", lambda r: r["counts"]["error_records"]),
        ("全阶段取消", lambda r: r["counts"]["final_requests_cancelled"]),
        ("D累计抢占", lambda r: total(r, "d", "preempt")),
        ("P累计抢占", lambda r: total(r, "p", "preempt")),
        ("D KV峰值%", peak),
    ]
    content["compare-table"] = table(
        ["指标", a["name"], b["name"], "B−A", "相对变化"],
        [
            [
                name,
                fmt(get(a)),
                fmt(get(b)),
                fmt(get(b) - get(a)),
                fmt((get(b) - get(a)) / get(a) * 100, 1) + "%"
                if get(a)
                else "—（基线为0）",
            ]
            for name, get in compare_defs
        ],
    )
    content["failure-log"] = html.escape(
        "\n\n".join(x["line"] for x in runs[0]["failure_lines"])
    )
    content["topology"] = "".join(
        '<div class="pair"><b>PAIR '
        + str(i)
        + " · PP2×TP4</b><div>"
        + "<br>".join(w(selected)["instances"][f"p{i}"]["hosts"])
        + '</div><div class="role">'
        + f'P{i} · GPU0–3 / 两台</div><div class="role d">D{i} · GPU4–7 / 两台</div>'
        + '<div class="small">A机Store450GB × 8NIC</div></div>'
        for i in range(4)
    )
    content["config-table"] = table(
        ["维度", "共同配置"],
        [
            ["模型", "DeepSeek-V4-Pro · 原生1M · YaRN16"],
            ["引擎", "hg15独立修复树 · V1 · NonUKV"],
            ["并行 / 算子", "64卡4P4D PP2×TP4 · Humming W4A8 Indexed"],
            ["投机 / 图", "MTP k2 probabilistic · FULL_AND_PIECEWISE · layout启用"],
            ["显存 / 批", "P/D u90 · P8192/128seq · D2048/256seq"],
            ["传输 / Store", "NIXL Pull · 4×450GB Store · 每池8NIC"],
            ["水位", "双修复D0.08 / P0.0 · fullISL准入开启"],
            ["数据 / 时长", "393完整traces · seed42 · 1800s发压+600s grace"],
            [
                "图池补丁SHA",
                "0d4dec892f415c8575e146fb1d2d758e3cb4f8669071fc467d55ad83b6f5fc3d",
            ],
        ],
    )
    content["archive-table"] = table(
        [
            "运行",
            "warmup开始",
            "warmup秒",
            "profiling开始",
            "发压结束",
            "排空结束",
            "拆机完成",
        ],
        [
            [
                r["name"],
                r["time"]["warmup"],
                fmt(r["time"]["warmup_seconds"], 0),
                r["time"]["profiling"],
                r["time"]["send_end"],
                r["time"]["end"],
                r["time"]["teardown"],
            ]
            for r in runs
        ],
    )
    for element_id, value in content.items():
        document = inject(document, element_id, value)
    for element_id in (
        "case-select",
        "length-case",
        "detail-case",
        "compare-a",
        "compare-b",
    ):
        selected_key = "p256" if element_id == "compare-a" else "p320"
        options = "".join(
            '<option value="'
            + r["key"]
            + '"'
            + (" selected" if r["key"] == selected_key else "")
            + ">"
            + html.escape(r["name"])
            + "</option>"
            for r in runs
        )
        document = inject(document, element_id, options)
    document = re.sub(r"<(select|button|input)\b", r"<\1 disabled", document)
    return document
