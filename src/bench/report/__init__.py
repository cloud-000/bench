"""Report generation and visualization package for bench.

Completely decoupled from benchmark loading, model execution, and scoring.
"""

from __future__ import annotations

from pathlib import Path

from bench.report.collector import RunData, collect_run_data, serialize_run_data
from bench.report.renderer import render_html_report


def generate_html_report(
    run_dir: str | Path,
    output_path: str | Path | None = None,
    baseline: str | Path | dict | None = None,
) -> Path:
    """Collect data from run_dir and write an interactive HTML report."""
    run_path = Path(run_dir).expanduser().resolve()
    if output_path is None:
        target = run_path / "report.html"
    else:
        target = Path(output_path).expanduser().resolve()

    data: RunData = collect_run_data(run_path, baseline=baseline)
    html_content = render_html_report(data)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html_content, encoding="utf-8")
    return target


__all__ = [
    "RunData",
    "collect_run_data",
    "generate_html_report",
    "render_html_report",
    "serialize_run_data",
]
