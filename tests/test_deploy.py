"""deploy/: the compose files parse, and the dashboard asks only for metrics that exist."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from prometheus_client.parser import text_string_to_metric_families
from test_server_fast import CharTokenizer, tiny_model  # noqa: F401 - fixture

from mini_vllm.engine import LLMEngine
from mini_vllm.server import build_app

DEPLOY = Path(__file__).resolve().parent.parent / "deploy"
SUFFIXES = ("_bucket", "_count", "_sum", "_total")


class _Loader(yaml.SafeLoader):
    """Compose's YAML tags (!reset) are not plain YAML."""


_Loader.add_constructor("!reset", lambda loader, node: None)


def load_yaml(name: str):
    return yaml.load((DEPLOY / name).read_text(), Loader=_Loader)


def exported_families(model) -> set[str]:
    from fastapi.testclient import TestClient

    engine = LLMEngine(model, device="cpu", dtype="float32", num_blocks=16, block_size=4,
                       max_num_seqs=4)
    engine.tokenizer = CharTokenizer()
    with TestClient(build_app(engine, "tiny")) as client:
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3}
        assert client.post("/v1/chat/completions", json=body).status_code == 200
        text = client.get("/metrics").text
    # Families with no samples yet (labelled histograms) still appear via # TYPE.
    names = {f.name for f in text_string_to_metric_families(text)}
    names |= set(re.findall(r"^# TYPE (\S+)", text, flags=re.MULTILINE))
    return names


def base_name(metric: str) -> str:
    for suffix in SUFFIXES:
        if metric.endswith(suffix):
            return metric[: -len(suffix)]
    return metric


def test_every_dashboard_metric_is_exported(tiny_model):  # noqa: F811
    dashboard = json.loads((DEPLOY / "grafana" / "dashboards" / "mini-vllm.json").read_text())
    exprs = [t["expr"] for p in dashboard["panels"] for t in p["targets"]]
    used = {m for e in exprs for m in re.findall(r"mini_vllm_[a-z0-9_]+", e)}
    assert len(used) >= 12
    exported = exported_families(tiny_model)
    missing = sorted(m for m in used if base_name(m) not in exported and m not in exported)
    assert not missing, missing
    assert len({p["id"] for p in dashboard["panels"]}) == len(dashboard["panels"])


def test_prometheus_scrapes_the_compose_server():
    prom = load_yaml("prometheus.yml")
    compose = load_yaml("docker-compose.yml")
    (target,) = prom["scrape_configs"][0]["static_configs"][0]["targets"]
    host, port = target.split(":")
    assert host in compose["services"]
    assert prom["scrape_configs"][0]["metrics_path"] == "/metrics"
    assert any(p.endswith(f":{port}:{port}") for p in compose["services"][host]["ports"])


def test_ports_bind_to_localhost_only():
    compose = load_yaml("docker-compose.yml")
    for name, service in compose["services"].items():
        for port in service.get("ports", []):
            assert port.startswith("127.0.0.1:"), (name, port)


def blocks_flag(command: str) -> int:
    return int(re.search(r"--num-blocks (\d+)", command).group(1))


def seqs_flag(command: str) -> int:
    return int(re.search(r"--max-num-seqs (\d+)", command).group(1))


@pytest.mark.parametrize(
    ("files", "max_in", "max_out"),
    [(("docker-compose.yml",), 3072, 1024),
     (("docker-compose.yml", "docker-compose.cpu.yml"), 512, 128)],
)
def test_num_blocks_holds_every_request_at_loadgen_limits(files, max_in, max_out):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "loadgen_for_deploy", DEPLOY.parent / "bench" / "loadgen.py"
    )
    lg = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = lg
    spec.loader.exec_module(lg)

    command = load_yaml(files[-1])["services"]["server"]["command"]
    # The GPU defaults match loadgen's own default limits; the CPU override passes its own.
    if len(files) == 2:
        entry = load_yaml(files[-1])["services"]["loadgen"]["entrypoint"]
        assert entry[entry.index("--max-input-tokens") + 1] == str(max_in)
        assert entry[entry.index("--max-output-tokens") + 1] == str(max_out)
    else:
        assert "--cuda-graphs" in command
    assert blocks_flag(command) == lg.blocks_for(seqs_flag(command), max_in, max_out, 16)


def test_cpu_override_drops_the_gpu_and_builds_for_cpu():
    cpu = load_yaml("docker-compose.cpu.yml")["services"]["server"]
    assert cpu["deploy"] is None  # !reset
    assert cpu["build"]["args"]["TORCH_INDEX"].endswith("/whl/cpu")
    assert "--device cpu" in cpu["command"]
    gpu = load_yaml("docker-compose.yml")["services"]["server"]
    assert gpu["deploy"]["resources"]["reservations"]["devices"][0]["driver"] == "nvidia"


def test_gpu_image_has_what_the_paged_kernel_build_needs():
    dockerfile = (DEPLOY.parent / "Dockerfile").read_text()
    assert re.search(r"^ARG BASE=nvidia/cuda:13\.2\.\d+-devel-", dockerfile, flags=re.MULTILINE)
    for package in ("g++", "python3-dev"):
        assert package in dockerfile
    # cuda brings ninja; structured (xgrammar) is named, not left to dev to pull in.
    assert '".[serving,structured,cuda,dev]"' in dockerfile
    assert "TORCH_VERSION=2.16.0" in dockerfile


def test_loadgen_is_opt_in_and_not_health_checked():
    loadgen = load_yaml("docker-compose.yml")["services"]["loadgen"]
    assert loadgen["profiles"] == ["load"]
    assert loadgen["healthcheck"] == {"disable": True}
    assert loadgen["depends_on"]["server"]["condition"] == "service_healthy"


# ----------------------------------------------------------------- deploy/export.py


@pytest.fixture(scope="module")
def exporter():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("deploy_export", DEPLOY / "export.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_export_urls(exporter):
    from urllib.parse import parse_qs, urlparse

    u = urlparse(exporter.query_range_url("http://p:9090", 'rate(x{a="b"}[15s])', 10, 20, 1))
    assert u.path == "/api/v1/query_range"
    assert parse_qs(u.query) == {"query": ['rate(x{a="b"}[15s])'], "start": ["10"],
                                 "end": ["20"], "step": ["1"]}
    d = urlparse(exporter.render_url("http://g:3000", "mini-vllm", 10.5, 20))
    assert d.path == "/render/d/mini-vllm/mini-vllm"
    assert parse_qs(d.query)["from"] == ["10500"] and parse_qs(d.query)["to"] == ["20000"]
    s = urlparse(exporter.render_url("http://g:3000", "mini-vllm", 10, 20, panel=3))
    assert s.path == "/render/d-solo/mini-vllm/mini-vllm" and parse_qs(s.query)["panelId"] == ["3"]


def test_export_writes_every_series_and_screenshot(exporter, tmp_path):
    import argparse
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen = []

    class Fake(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            if self.path.startswith("/api/v1/query_range"):
                body, kind = json.dumps({"status": "success", "data": {"result": []}}).encode(), "json"
            else:
                body, kind = b"\x89PNG\r\n\x1a\nfake", "png"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        report = exporter.export(argparse.Namespace(
            prometheus=url, grafana=url, dashboard=exporter.DASHBOARD, start=100.0, end=200.0,
            step=1.0, screenshots=True, timeout=10.0, out=tmp_path,
        ))
    finally:
        server.shutdown()

    dashboard = json.loads(exporter.DASHBOARD.read_text())
    n_targets = sum(len(p["targets"]) for p in dashboard["panels"])
    assert report["errors"] == []
    assert len(report["series"]) == n_targets
    assert len(report["screenshots"]) == 1 + len(dashboard["panels"])
    assert (tmp_path / "dashboard.png").read_bytes().startswith(b"\x89PNG")
    saved = json.loads((tmp_path / report["series"][0]).read_text())
    assert saved["expr"] and saved["result"] == {"result": []}
    assert sum(p.startswith("/render/") for p in seen) == 1 + len(dashboard["panels"])


def test_renderer_is_opt_in_and_grafana_knows_where_it_is():
    services = load_yaml("docker-compose.yml")["services"]
    assert services["renderer"]["profiles"] == ["screenshots"]
    env = services["grafana"]["environment"]
    assert env["GF_RENDERING_SERVER_URL"] == "http://renderer:8081/render"
    assert env["GF_RENDERING_CALLBACK_URL"] == "http://grafana:3000/"


def test_grafana_and_renderer_share_a_non_default_token():
    services = load_yaml("docker-compose.yml")["services"]
    grafana = services["grafana"]["environment"]["GF_RENDERING_RENDERER_TOKEN"]
    renderer = services["renderer"]["environment"]["AUTH_TOKEN"]
    assert grafana == renderer and grafana not in ("", "-")
