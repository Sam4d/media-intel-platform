from pathlib import Path

import yaml


def test_dockerfile_and_compose_define_supervised_services() -> None:
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "media_intel.api.app:app" in dockerfile
    assert "USER appuser" in dockerfile

    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    for name in ("api", "ingestion-worker", "enrichment-worker", "sentinel-scheduler"):
        assert name in services, f"Missing service {name}"
        svc = services[name]
        assert svc.get("restart") == "unless-stopped"
        assert "mem_limit" in svc
        assert svc["environment"]["OLLAMA_KEEP_ALIVE"] == "5m"
    assert "healthcheck" in services["api"]
