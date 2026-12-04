"""Phase 1 tests for FastAPI application setup, health endpoint, and template serving."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_test_settings(tmp_path: Path, ollama_url: str = "http://127.0.0.1:11434") -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        weights_path=tmp_path / "weights" / "best.onnx",
        database_path=tmp_path / "data" / "drugs.db",
        interactions_path=tmp_path / "data" / "interactions.json",
        reports_dir=tmp_path / "reports",
        ollama_base_url=ollama_url,
    )


def test_health_endpoint_reports_missing_model_and_db_honestly(tmp_path: Path) -> None:
    app = create_app(_make_test_settings(tmp_path))
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["app_name"] == "PillVision AI"
    assert payload["offline_only"] is True
    assert payload["status"] == "degraded"

    components = payload["components"]
    assert components["api"]["available"] is True
    assert components["vision_model"]["available"] is False
    assert components["vision_model"]["status"] == "missing"
    assert components["drug_database"]["available"] is True
    assert components["drug_database"]["status"] == "ready"


def test_health_endpoint_blocks_non_local_ollama_url(tmp_path: Path) -> None:
    app = create_app(_make_test_settings(tmp_path, ollama_url="https://example.com:11434"))
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["offline_only"] is False
    assert payload["components"]["ollama_slm"]["available"] is False
    assert "blocked" in payload["components"]["ollama_slm"]["detail"].lower()


def test_frontend_index_and_static_assets_served(tmp_path: Path) -> None:
    app = create_app(_make_test_settings(tmp_path))
    with TestClient(app) as client:
        index_res = client.get("/")
        css_res = client.get("/static/css/style.css")
        js_res = client.get("/static/js/app.js")

    assert index_res.status_code == 200
    assert "text/html" in index_res.headers.get("content-type", "")
    assert "PillVision AI" in index_res.text
    assert "/static/css/style.css" in index_res.text
    assert "/static/js/app.js" in index_res.text

    assert css_res.status_code == 200
    assert "text/css" in css_res.headers.get("content-type", "")

    assert js_res.status_code == 200
    assert "javascript" in js_res.headers.get("content-type", "")


def test_openapi_docs_available(tmp_path: Path) -> None:
    app = create_app(_make_test_settings(tmp_path))
    with TestClient(app) as client:
        docs_res = client.get("/docs")
        schema_res = client.get("/openapi.json")

    assert docs_res.status_code == 200
    assert schema_res.status_code == 200
    assert "/api/health" in schema_res.json()["paths"]
