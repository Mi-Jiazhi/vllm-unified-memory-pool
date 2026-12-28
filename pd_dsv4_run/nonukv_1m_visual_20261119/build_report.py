#!/usr/bin/env python
"""Render the standalone 1M AgentX experiment analysis report."""

import argparse
import json
from pathlib import Path

from static_report import populate_static_report

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE / "data.json")
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE.parent / "report_nonukv_e8m_1m_full_agentx_detail_20261119.html",
    )
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    assert len(data["runs"]) == 4
    expected = {"original": 2625, "p128": 5598, "p256": 6083, "p320": 5939}
    for run in data["runs"]:
        assert run["counts"]["success_records"] == expected[run["key"]]
    library = (
        HERE.parent / "agentx_12node_20261103/report_main_detail/charts_lib.js"
    ).read_text()
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    payload = payload.replace("</", "<\\/")
    html = populate_static_report((HERE / "report.html").read_text(), data)
    assert html.count("__REPORT_DATA__") == html.count("__CHARTS_LIBRARY__") == 1
    html = html.replace("__REPORT_DATA__", payload).replace(
        "__CHARTS_LIBRARY__", library
    )
    args.output.write_text(html)
    print("Wrote", args.output, args.output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
