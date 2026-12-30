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
    assert '".[serving,cuda,dev]"' in dockerfile  # cuda extra brings ninja
    assert "TORCH_VERSION=2.16.0" in dockerfile


def test_loadgen_is_opt_in_and_not_health_checked():
    loadgen = load_yaml("docker-compose.yml")["services"]["loadgen"]
    assert loadgen["profiles"] == ["load"]
    assert loadgen["healthcheck"] == {"disable": True}
    assert loadgen["depends_on"]["server"]["condition"] == "service_healthy"
