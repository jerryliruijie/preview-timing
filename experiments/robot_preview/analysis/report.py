"""Self-contained HTML with all runtime text escaped at the display boundary."""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

from .paired import METRICS, RESOURCES, STATUSES, analyze_paired_results


LABELS = dict(zip(METRICS, ("Task success", "First target correct", "Evidence covered")))
STYLE = """
body{background:#f4f6f8;color:#15293e;margin:auto;padding:3vw;max-width:1150px;
     font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3{line-height:1.2} h2{margin:2rem 0 .6rem} h3{font-size:1rem}
header{overflow-wrap:anywhere} strong{color:#04665e;letter-spacing:.05em}
ul{padding:1rem 2rem;border-left:4px solid #ac6211;background:#fff6df}
.scroll{overflow:auto} table{width:100%;background:white;border-collapse:collapse;
  white-space:nowrap;font-size:.92rem}
th,td{padding:.48rem .68rem;text-align:right;border-bottom:1px solid #d8e1e9}
th{background:#193550;color:white} td:first-child,th:first-child{text-align:left}
tr:hover{background:#e6f3f6} p{color:#42556a} summary{cursor:pointer;font-weight:600}
details{margin:1rem 0} .plots{display:grid;gap:.8rem;
  grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr))}
figure{background:white;margin:0;text-align:center;padding:.7rem}
svg{display:block;margin:auto;width:100%;max-width:480px;font:13px system-ui;fill:#294059}
"""


def _table(headers, rows):
    def cells(tag, row):
        return "<tr>" + "".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in row) + "</tr>"
    return ('<div class="scroll"><table><thead>' + cells("th", headers)
            + "</thead><tbody>" + "".join(cells("td", row) for row in rows)
            + "</tbody></table></div>")


def _percent(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def _rate(item):
    return (f"{_percent(item['rate'])} ({item['positive']}/{item['n']})"
            if item["n"] else "—")


def _mean(item):
    return f"{item['mean']:.2f} ({item['n']})" if item["n"] else "—"


def _recall(item):
    return f"{_percent(item['mean'])} (n={item['n']})" if item["n"] else "—"


def _effect(item):
    if not item["n"]:
        return "— (n=0)"
    lo, hi = item["ci95_pp"]
    return f"{item['estimate_pp']:+.1f} [{lo:.1f}, {hi:.1f}] · n={item['n']}"


def _chart(curves, metric):
    if not any(point[metric]["n"] for series in curves.values() for point in series):
        return ""
    label = LABELS[metric]
    parts = [f'<figure><figcaption>{label}</figcaption>'
             f'<svg role="img" aria-label="{label} by delay and capacity" viewBox="0 0 340 230">']
    for p in (0, 25, 50, 75, 100):
        y = 170 - 1.5 * p
        parts.append(f'<path d="M48 {y}h268" stroke="#dce6ee"/>'
                     f'<text x="42" y="{y+4}" text-anchor="end">{p}%</text>')
    for delay in range(5):
        parts.append(f'<text x="{48+67*delay}" y="190" text-anchor="middle">{delay}</text>')
    for capacity, color in (("1", "#1566ae"), ("2", "#b3440d")):
        if capacity not in curves:
            continue
        parts.append(f'<text x="{145 if capacity == "1" else 221}" y="217" fill="{color}" '
                     f'text-anchor="middle">{"●" if capacity == "1" else "■"} K={capacity}</text>')
        previous = None
        for point in curves[capacity]:
            item, delay = point[metric], point["delay"]
            if not item["n"]:
                previous = None
                continue
            x, y = 48 + 67 * delay, 170 - 150 * item["rate"]
            # d=4 is two intervals past d=2. Do not interpolate missing delays.
            if previous and previous[0] == delay - 1:
                parts.append(f'<path d="M{previous[1]} {previous[2]}L{x} {y}" '
                             f'stroke="{color}" stroke-width="2"/>')
            previous = (delay, x, y)
            parts.append(f'<g fill="{color}"><title>{point["condition"]} · '
                         f'd={delay} · {_rate(item)}</title>')
            if capacity == "1":
                parts.append(f'<circle cx="{x}" cy="{y}" r="6"/>')
            else:
                parts.append(f'<rect x="{x-3.5}" y="{y-3.5}" width="7" height="7"/>')
            parts.append("</g>")
    return "".join(parts) + "</svg></figure>"


def _pair_tables(pairs):
    yield "<h2>Selection overlap</h2><details><summary>All frame comparisons</summary>"
    yield ("<p>Shared counts include failed and skipped runs. Frame comparisons require "
           "known indices on both sides. Jaccard averages intersection over union by episode.</p>")
    yield _table(("Pair", "Shared", "Compared", "Identical", "Same rate", "Mean Jaccard"),
                 ((key, pair["n_shared"], s["n"], s["same"], _percent(s["same_rate"]),
                   _percent(s["mean_jaccard"])) for key, pair in pairs.items()
                  for s in [pair["selection"]]))
    yield "</details><h2>Paired outcomes</h2>"
    yield ("<p>Wins count episodes where only the left condition succeeded. "
           "Ties include both successes and both failures.</p>")
    for metric in METRICS:
        if not any(p[metric]["n"] for p in pairs.values()):
            continue
        yield f'<details><summary>{LABELS[metric]}</summary>'
        yield _table(("Pair", "Valid", "Wins", "Losses", "Ties", "Both true", "Both false",
                      "Difference in pp [95% CI]"),
                     ((key, v["n"], v["wins"], v["losses"], v["ties"], v["both_success"],
                       v["both_failure"], _effect(v))
                      for key, p in pairs.items() for v in [p[metric]]))
        yield "</details>"


def _trace(example):
    def steps():
        for r in example["steps"]:
            due = ", ".join(f'{x["index"]} → {x["score"]:.5f}' for x in r["released"])
            actions = []
            for name in ("G", "K"):
                event = r[name]
                locked = event["locked"]
                actions.extend([event["survivors"] or "—", event["evicted"] or "—",
                                locked if locked is not None else "—"])
            yield (r["t"], due or "—", *actions)

    return ("<h2>One decision at a time</h2><p>First block where G and K selected "
            "different frames at delay 2, in episode order. This example was chosen "
            "without looking at outcomes.</p><details><summary>"
            + escape(f'Episode {example["episode_id"]} · block {example["block"]} · '
                     f'G locked frame {example["G"]}, K locked frame {example["K"]}')
            + "</summary><p>Frame and block IDs start at zero. A released score can refer "
              "to a frame that has already been evicted.</p>"
            + _table(("t", "Frame → score", "G kept", "G evicted", "G locked",
                      "K kept", "K evicted", "K locked"), steps()) + "</details>")


def _html(summary):
    config, conditions = summary["config"], summary["conditions"]
    source = escape(str(config["source"]))
    heading = escape(str(config["experiment_id"]))
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             f'<title>{heading} · {source}</title><style>{STYLE}</style><body>',
             f'<header><strong>{source.upper()} · {summary["n_episodes"]} episodes · '
             f'{summary["n_records"]} records</strong><h1>{heading}</h1>',
             " · ".join(f"{k} = {escape(str(v))}" for k, v in config.items()
                        if k not in ("source", "experiment_id") and v is not None),
             "</header><ul>", *(f"<li>{escape(w)}</li>" for w in summary["warnings"]),
             "</ul><h2>Observed rates</h2>",
             "<p>Numbers in parentheses show positive / observed. Task and first-target "
             "scores require completed runs. Evidence uses known selections even if execution "
             "failed or was skipped. Recall averages the fraction of annotated frames retained "
             "within each episode. A dash means unavailable.</p>",
             _table(("Condition", "Mode", "K", "Delay", *LABELS.values(), "Mean evidence recall"),
                    ((c, r["sampling_mode"], r["candidate_capacity"] or "—",
                      r["preview_delay"] if r["preview_delay"] is not None else "—",
                      *(_rate(r[m]) for m in METRICS), _recall(r["evidence_recall"]))
                     for c, r in conditions.items()))]
    plots = "".join(_chart(summary["curves"], m) for m in METRICS)
    if plots:
        parts.extend(("<h2>Preview delay and candidate capacity</h2>",
                      "<p>Horizontal axis shows delay in frame intervals. Lines connect "
                      "consecutive delays only. Each point uses its own observed episodes.</p>",
                      f'<div class="plots">{plots}</div>'))
    checks = summary["timing_checks"]
    if checks["first_capacity_example"]:
        parts.append(_trace(checks["first_capacity_example"]))
    if checks["all_low"]:
        parts.extend(("<h2>Does the signal change selection?</h2>",
                      "<p>Compare each selection to the same schedule with every preview low. "
                      "An unknown frame outranks a low one, so timing alone can move the chosen index. "
                      "This check compares indices only.</p>",
                      _table(("Condition", "Episodes", "Any high score", "Same as all-low"),
                             ((c, r["n"], r["any_high_score"], r["same_as_all_low"])
                              for c, r in checks["all_low"].items()))))
    if checks["equal_input_checks"]:
        parts.extend(("<p>At delays zero and one the two capacities must select the same frames. "
                      "Different outcomes flag possible model or reset variation.</p>",
                      _table(("Pair", "Different indices", "Scored pairs", "Different outcomes"),
                             ((c, r["different_indices"], r["paired_outcomes"], r["different_outcomes"])
                              for c, r in checks["equal_input_checks"].items()))))
    if summary["pairs"]:
        parts.extend(("<h2>Paired differences</h2>",
                      "<p>Each formula uses episodes observed in every term for that metric. "
                      "Differences are in percentage points (pp). "
                      + escape(summary["interval"]) + "</p>"))
        if summary["contrasts"]:
            parts.append(_table(("Contrast", *LABELS.values()),
                                ((key if key == r["formula"] else f'{key} = {r["formula"]}',
                                  *(_effect(r[m]) for m in METRICS))
                                 for key, r in summary["contrasts"].items())))
    parts.extend(("<h2>Execution audit</h2>",
                  "<p>Missing counts refer to absent records among observed episode IDs. "
                  "Normal failures are completed runs with a negative task outcome.</p>",
                  _table(("Condition", "Missing", *STATUSES, "Normal failures", "Unscored completions"),
                         ((c, r["missing"], *(r["execution_status"][s] for s in STATUSES),
                           r["task_success"]["negative"],
                           r["execution_status"]["completed"] - r["task_success"]["n"])
                          for c, r in conditions.items())),
                  "<h2>Budgets and resource measurements</h2>",
                  "<p>Means with sample counts. Step, latency and memory averages use "
                  "completed runs only. Wall time covers execute_episode only. "
                  "Unknown official frame counts are excluded.</p>",
                  _table(("Condition", "Frames", "History tokens", "Steps", "Latency (ms)",
                          "Peak GPU (MB)", "Rollout (ms)"),
                         ((c, *(_mean(r[k]) for k in ("history_budget", "effective_history_tokens",
                                                      *RESOURCES))) for c, r in conditions.items()))))
    if summary["pairs"]:
        parts.extend(_pair_tables(summary["pairs"]))
    return "\n".join(parts) + "</body></html>\n"


def write_report(records: list[dict], output_dir: Path) -> dict:
    """Write a UTF-8 report and the exact machine-readable summary behind it."""
    summary = analyze_paired_results(records)
    data = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)
    html = _html(summary)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(data + "\n", encoding="utf-8")
    (output_dir / "report.html").write_text(html, encoding="utf-8")
    return summary
