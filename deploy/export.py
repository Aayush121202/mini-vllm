"""Export one time window of the monitoring stack: raw Prometheus series and Grafana PNGs.

For every query on the dashboard, saves Prometheus ``query_range`` JSON over the window.
With ``--screenshots``, also renders the whole dashboard and each panel as PNGs through
Grafana's image renderer (the compose "screenshots" profile). Standard library only, so
it runs on the host next to the stack:

    python deploy/export.py --start 1767090000 --end 1767090300 --out results/sweep1 \\
        --screenshots
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

DASHBOARD = Path(__file__).resolve().parent / "grafana" / "dashboards" / "mini-vllm.json"


def dashboard_targets(dashboard: dict) -> list[dict]:
    """One entry per query: panel id, panel title, refId, PromQL."""
    out = []
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            out.append({"panel": panel["id"], "title": panel["title"],
                        "ref": target["refId"], "expr": target["expr"]})
    return out


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def query_range_url(prometheus: str, expr: str, start: float, end: float, step: float) -> str:
    params = urllib.parse.urlencode({"query": expr, "start": start, "end": end, "step": step})
    return f"{prometheus}/api/v1/query_range?{params}"


def render_url(grafana: str, uid: str, start: float, end: float, *, panel: int | None = None,
               width: int = 1600, height: int = 2400) -> str:
    """Grafana's render API takes milliseconds; a panel uses the d-solo route."""
    params = {"from": int(start * 1000), "to": int(end * 1000), "width": width,
              "height": height, "tz": "UTC"}
    if panel is None:
        params["kiosk"] = "true"
        return f"{grafana}/render/d/{uid}/{uid}?{urllib.parse.urlencode(params)}"
    params["panelId"] = panel
    return f"{grafana}/render/d-solo/{uid}/{uid}?{urllib.parse.urlencode(params)}"


def fetch(url: str, timeout: float) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def export(args) -> dict:
    dashboard = json.loads(args.dashboard.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"start": args.start, "end": args.end, "series": [], "screenshots": [], "errors": []}
    for t in dashboard_targets(dashboard):
        name = f"panel{t['panel']:02d}_{slug(t['title'])}_{t['ref']}.json"
        try:
            body = fetch(query_range_url(args.prometheus, t["expr"], args.start, args.end,
                                         args.step), args.timeout)
            data = json.loads(body)
            (args.out / name).write_text(json.dumps({**t, "result": data.get("data")}))
            report["series"].append(name)
        except Exception as exc:  # noqa: BLE001 - record and go on with the rest
            report["errors"].append(f"{name}: {exc}")
    if args.screenshots:
        uid = dashboard["uid"]
        shots = [("dashboard.png", render_url(args.grafana, uid, args.start, args.end))]
        shots += [
            (f"panel{p['id']:02d}_{slug(p['title'])}.png",
             render_url(args.grafana, uid, args.start, args.end, panel=p["id"],
                        width=1000, height=500))
            for p in dashboard["panels"]
        ]
        for name, url in shots:
            try:
                png = fetch(url, args.timeout)
                if not png.startswith(b"\x89PNG"):
                    raise ValueError(f"not a PNG ({png[:60]!r})")
                (args.out / name).write_bytes(png)
                report["screenshots"].append(name)
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(f"{name}: {exc}")
    (args.out / "export.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prometheus", default="http://127.0.0.1:9090")
    p.add_argument("--grafana", default="http://127.0.0.1:3000")
    p.add_argument("--dashboard", type=Path, default=DASHBOARD)
    p.add_argument("--start", type=float, required=True, help="unix seconds")
    p.add_argument("--end", type=float, required=True, help="unix seconds")
    p.add_argument("--step", type=float, default=1.0)
    p.add_argument("--screenshots", action="store_true")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--out", type=Path, required=True)
    report = export(p.parse_args())
    print(f"{len(report['series'])} series, {len(report['screenshots'])} screenshots, "
          f"{len(report['errors'])} errors")
    for error in report["errors"]:
        print("  " + error)


if __name__ == "__main__":
    main()
