"""Security, privacy, input sanitization, and local-only enforcement helpers."""

from __future__ import annotations

from pathlib import Path
import re
import secrets
import shutil
from urllib.parse import urlparse

from app.core.exceptions import ValidationError

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_IMAGE_MIME_TYPES = {"image/jpeg", "image/png", "image/jpg"}

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


def generate_scan_id() -> str:
    """Generate a URL-safe unique identifier for a scan or report."""
    return f"scan_{secrets.token_hex(8)}"


def generate_report_id() -> str:
    """Generate a URL-safe unique identifier for a PDF safety report."""
    return f"rep_{secrets.token_hex(8)}"


def validate_safe_identifier(value: str, label: str = "identifier") -> str:
    """Prevent path traversal by ensuring IDs contain only safe characters."""
    if not _SAFE_ID_RE.match(value):
        raise ValidationError(f"Invalid {label} format.")
    return value


def sanitize_untrusted_text(value: str, max_length: int = 240) -> str:
    """Strip control characters and bound length for untrusted text inputs."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", value or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) > max_length:
        return cleaned[:max_length].rstrip()
    return cleaned


def is_local_url(url: str) -> bool:
    """Return True only when the target URL resolves to loopback/localhost."""
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and parsed.hostname in {
        "127.0.0.1",
        "localhost",
        "::1",
    }


def validate_image_signature(data: bytes) -> str:
    """Verify JPEG/PNG magic bytes rather than trusting filenames alone."""
    if len(data) < 8:
        raise ValidationError("Uploaded file is too small to be a valid image.")
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    raise ValidationError(
        "Unsupported file signature. Only valid JPG, JPEG, and PNG images are accepted."
    )


def validate_upload_metadata(filename: str | None, content_type: str | None) -> None:
    """Validate uploaded filename extension and declared MIME type."""
    if not filename:
        raise ValidationError("Uploaded file is missing a filename.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValidationError(
            f"Unsupported image extension '{ext}'. Allowed formats: .jpg, .jpeg, .png."
        )
    if content_type and content_type.lower() not in ALLOWED_IMAGE_MIME_TYPES:
        raise ValidationError(
            f"Unsupported content type '{content_type}'. Allowed: image/jpeg, image/png."
        )


def cleanup_directory_safe(target: Path) -> None:
    """Remove temporary scan artifacts safely if they exist."""
    if target.exists() and target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
    elif target.exists() and target.is_file():
        target.unlink(missing_ok=True)
