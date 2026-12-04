"""Application configuration loaded from environment variables (.env).

All paths resolve relative to the repository root so the server works
consistently regardless of the current working directory. On read-only
serverless hosts (e.g. Vercel where VERCEL=1), writable runtime paths
automatically route to /tmp/pillvision while read-only assets stay in BASE_DIR.
"""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import tempfile
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Repository root: <repo>/app/config.py -> parent.parent
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env if present (does not override already-set OS environment variables)
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def _resolve_path(raw_path: str) -> Path:
    """Resolve a relative path against BASE_DIR or return an absolute Path."""
    path = Path(raw_path)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse common truthy/falsy strings from environment variables."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _is_serverless_readonly() -> bool:
    """Detect Vercel serverless runtime where only /tmp is writable."""
    return bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))


class Settings(BaseModel):
    """Typed, immutable runtime settings for PillVision AI."""

    app_name: str = Field(default="PillVision AI")
    app_version: str = Field(default="0.1.0")
    app_env: str = Field(default="development")
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = Field(default="INFO")

    base_dir: Path = Field(default=BASE_DIR)
    templates_dir: Path = Field(default=BASE_DIR / "app" / "templates")
    static_dir: Path = Field(default=BASE_DIR / "app" / "static")
    data_dir: Path = Field(default=BASE_DIR / "app" / "data")
    weights_path: Path = Field(default=BASE_DIR / "app" / "weights" / "best.onnx")
    database_path: Path = Field(default=BASE_DIR / "app" / "data" / "drugs.db")
    interactions_path: Path = Field(default=BASE_DIR / "app" / "data" / "interactions.json")
    reports_dir: Path = Field(default=BASE_DIR / "reports")
    temp_dir: Path | None = Field(default=None)

    # Computer vision & image validation settings
    detection_confidence_threshold: float = Field(default=0.45, ge=0.05, le=0.99)
    detection_iou_threshold: float = Field(default=0.45, ge=0.05, le=0.99)
    image_max_size_mb: int = Field(default=10, ge=1, le=50)
    image_max_dimension: int = Field(default=1280, ge=320, le=4096)
    onnx_intra_op_threads: int = Field(default=4, ge=1, le=32)

    # Privacy defaults: never retain patient photos permanently unless explicitly opted in
    retain_uploaded_images: bool = Field(default=False)

    # Local Ollama settings (restricted to localhost for privacy)
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="qwen2.5:1.5b")
    ollama_fallback_model: str = Field(default="phi3:mini")
    ollama_timeout_seconds: float = Field(default=15.0, ge=1.0, le=120.0)

    @property
    def is_ollama_local(self) -> bool:
        """Verify that Ollama is configured strictly on loopback/localhost."""
        parsed = urlparse(self.ollama_base_url)
        return parsed.hostname in {"127.0.0.1", "localhost", "::1"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Create and cache the singleton Settings instance."""
    serverless = _is_serverless_readonly()
    runtime_tmp = Path(tempfile.gettempdir()) / "pillvision"

    default_db = (
        str(runtime_tmp / "drugs.db") if serverless else "app/data/drugs.db"
    )
    default_reports = str(runtime_tmp / "reports") if serverless else "reports"
    default_tmp = str(runtime_tmp / "tmp") if serverless else "app/data/tmp"

    return Settings(
        app_name=os.getenv("APP_NAME", "PillVision AI"),
        app_version=os.getenv("APP_VERSION", "0.1.0"),
        app_env=os.getenv("VERCEL_ENV") or os.getenv("APP_ENV", "development"),
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        data_dir=_resolve_path(os.getenv("DATA_DIR", "app/data")),
        weights_path=_resolve_path(os.getenv("WEIGHTS_PATH", "app/weights/best.onnx")),
        database_path=_resolve_path(os.getenv("DATABASE_PATH", default_db)),
        interactions_path=_resolve_path(
            os.getenv("INTERACTIONS_PATH", "app/data/interactions.json")
        ),
        reports_dir=_resolve_path(os.getenv("REPORTS_DIR", default_reports)),
        temp_dir=_resolve_path(os.getenv("TEMP_DIR", default_tmp)),
        detection_confidence_threshold=float(
            os.getenv("DETECTION_CONFIDENCE_THRESHOLD", "0.45")
        ),
        detection_iou_threshold=float(os.getenv("DETECTION_IOU_THRESHOLD", "0.45")),
        image_max_size_mb=int(os.getenv("IMAGE_MAX_SIZE_MB", "10")),
        image_max_dimension=int(os.getenv("IMAGE_MAX_DIMENSION", "1280")),
        onnx_intra_op_threads=int(os.getenv("ONNX_INTRA_OP_THREADS", "4")),
        retain_uploaded_images=_parse_bool(
            os.getenv("RETAIN_UPLOADED_IMAGES"), default=False
        ),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b"),
        ollama_fallback_model=os.getenv("OLLAMA_FALLBACK_MODEL", "phi3:mini"),
        ollama_timeout_seconds=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "15")),
    )
