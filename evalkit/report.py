"""Write run results to results.json and a self-contained HTML report.

The HTML is one file with inline CSS — no external assets, no JS framework — so it
opens anywhere and is email-shareable, per the PRD success criteria.
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from evalkit.models import RunResult

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def _score_buckets(run: RunResult) -> list[int]:
    """Histogram of evaluator scores into 10 buckets [0.0-0.1) .. [0.9-1.0]."""
    buckets = [0] * 10
    for case in run.cases:
        for r in case.results:
            if r.score is None:
                continue
            idx = min(9, max(0, int(r.score * 10)))
            buckets[idx] += 1
    return buckets


def render_html(run: RunResult) -> str:
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "jinja"]),
    )
    template = env.get_template("report.html.jinja")
    buckets = _score_buckets(run)
    return template.render(
        run=run,
        stats=run.stats,
        buckets=buckets,
        max_bucket=max(buckets) if any(buckets) else 1,
        failed_cases=[c for c in run.cases if not c.passed],
    )


def write_report(run: RunResult, out_dir: str | Path = "evalkit-report") -> Path:
    """Write results.json + index.html into out_dir. Returns the HTML path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        run.model_dump_json(indent=2), encoding="utf-8"
    )
    html_path = out / "index.html"
    html_path.write_text(render_html(run), encoding="utf-8")
    return html_path
