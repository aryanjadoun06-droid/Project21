"""Health and local-readiness endpoint (GET /api/health)."""

from __future__ import annotations

from datetime import datetime, timezone
import sqlite3
from typing import Any

from fastapi import APIRouter, Depends
import requests

from app.config import Settings, get_settings
from app.models.schemas import ComponentStatus, HealthResponse

router = APIRouter()


def _check_detector_model(settings: Settings) -> ComponentStatus:
    """Check whether the YOLO ONNX weights file exists on disk."""
    if settings.weights_path.is_file() and settings.weights_path.stat().st_size > 0:
        return ComponentStatus(
            available=True,
            status="ready",
            detail=f"ONNX weights loaded from {settings.weights_path.name}.",
        )
    return ComponentStatus(
        available=False,
        status="missing",
        detail=(
            f"ONNX model weights not found at '{settings.weights_path}'. "
            "Supply a trained YOLO ONNX model (best.onnx) for live pill classification, "
            "or use Demo Segmentation Mode for UI testing."
        ),
    )


def _check_database(settings: Settings) -> ComponentStatus:
    """Check whether the local SQLite drug catalogue exists and is readable."""
    if not settings.database_path.is_file():
        return ComponentStatus(
            available=False,
            status="not_initialized",
            detail=f"Local SQLite database not initialized at '{settings.database_path}'.",
        )
    try:
        conn = sqlite3.connect(f"file:{settings.database_path}?mode=ro", uri=True)
        count = conn.execute("SELECT COUNT(*) FROM drugs").fetchone()[0]
        conn.close()
        return ComponentStatus(
            available=True,
            status="ready",
            detail=f"Local SQLite drug database ready ({count} medication records).",
        )
    except sqlite3.Error as exc:
        return ComponentStatus(
            available=False,
            status="unavailable",
            detail=f"SQLite database error: {exc}",
        )


def _check_interactions_store(settings: Settings) -> ComponentStatus:
    """Check whether the local structured interaction dataset exists."""
    if settings.interactions_path.is_file():
        return ComponentStatus(
            available=True,
            status="ready",
            detail="Local drug interaction dataset is loaded and active.",
        )
    return ComponentStatus(
        available=False,
        status="missing",
        detail=f"Local drug interaction dataset missing at '{settings.interactions_path}'.",
    )


def _check_ollama(settings: Settings) -> ComponentStatus:
    """Probe the local Ollama daemon without making any external network calls."""
    if not settings.is_ollama_local:
        return ComponentStatus(
            available=False,
            status="unavailable",
            detail="Ollama URL is non-local; external SLM endpoints are blocked by privacy policy.",
        )

    try:
        response = requests.get(
            f"{settings.ollama_base_url}/api/tags",
            timeout=0.6,
        )
        if response.status_code == 200:
            payload: dict[str, Any] = response.json()
            models = [m.get("name", "") for m in payload.get("models", []) if isinstance(m, dict)]
            has_preferred = any(settings.ollama_model in name for name in models)
            detail = (
                f"Local Ollama reachable; preferred model '{settings.ollama_model}' is installed."
                if has_preferred
                else (
                    f"Local Ollama reachable ({len(models)} model(s) installed), "
                    f"but '{settings.ollama_model}' was not found (fallback active)."
                )
            )
            return ComponentStatus(available=True, status="ready", detail=detail)
        return ComponentStatus(
            available=False,
            status="unavailable",
            detail=f"Local Ollama returned HTTP {response.status_code}.",
        )
    except requests.RequestException:
        return ComponentStatus(
            available=False,
            status="unavailable",
            detail="Local Ollama service is not running (deterministic fallback active).",
        )


@router.get("/health", response_model=HealthResponse, summary="Check local system readiness")
async def get_health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return application health, local-only privacy status, and subsystem readiness."""
    components = {
        "api": ComponentStatus(
            available=True,
            status="ready",
            detail="FastAPI backend server is running locally.",
        ),
        "vision_model": _check_detector_model(settings),
        "drug_database": _check_database(settings),
        "interaction_store": _check_interactions_store(settings),
        "ollama_slm": _check_ollama(settings),
    }

    all_ready = all(component.available for component in components.values())
    return HealthResponse(
        status="ok" if all_ready else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        timestamp_utc=datetime.now(timezone.utc),
        offline_only=settings.is_ollama_local,
        components=components,
    )
