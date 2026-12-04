"""Shared pytest fixtures for PillVision AI test suite."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest

from app.config import Settings
from app.main import create_app


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Create isolated per-test settings pointing to tmp_path and repo interactions.json."""
    repo_interactions = Path(__file__).resolve().parent.parent / "app" / "data" / "interactions.json"
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    target_interactions = data_dir / "interactions.json"
    target_interactions.write_text(repo_interactions.read_text(encoding="utf-8"), encoding="utf-8")

    return Settings(
        data_dir=data_dir,
        weights_path=tmp_path / "weights" / "best.onnx",
        database_path=data_dir / "drugs.db",
        interactions_path=target_interactions,
        reports_dir=tmp_path / "reports",
        retain_uploaded_images=False,
        ollama_base_url="http://127.0.0.1:11434",
        ollama_timeout_seconds=1.0,
    )


@pytest.fixture()
def client(test_settings: Settings) -> TestClient:
    """FastAPI TestClient backed by an isolated temporary database and report folder."""
    app = create_app(test_settings)
    with TestClient(app) as test_client:
        yield test_client


def make_pill_tray_png(pill_count: int = 3) -> bytes:
    """Render a clean synthetic image with distinct pill circles/ovals on a uniform tray."""
    img = Image.new("RGB", (640, 480), (235, 240, 245))
    draw = ImageDraw.Draw(img)
    positions = [
        (80, 120, 170, 210, (210, 140, 110)),
        (270, 160, 390, 240, (80, 130, 200)),
        (460, 220, 560, 320, (220, 180, 70)),
    ]
    for idx in range(min(pill_count, len(positions))):
        x1, y1, x2, y2, color = positions[idx]
        draw.ellipse((x1, y1, x2, y2), fill=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
