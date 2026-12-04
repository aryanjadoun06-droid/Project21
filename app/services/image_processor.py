"""Image validation, normalization, EXIF cleanup, and ephemeral handling."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import Settings
from app.core.exceptions import ImageProcessingError, ValidationError
from app.core.security import (
    cleanup_directory_safe,
    validate_image_signature,
    validate_upload_metadata,
)


@dataclass
class ProcessedImage:
    """Validated and dimension-normalized BGR/RGB image ready for inference."""

    rgb_array: np.ndarray
    bgr_array: np.ndarray
    width: int
    height: int
    original_format: str
    temp_dir: Path | None = None


class ImageProcessor:
    """Validates uploaded images locally and strips metadata before inference."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.tmp_root = settings.temp_dir or (settings.data_dir / "tmp")

    def process_upload(
        self,
        *,
        raw_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        scan_id: str,
    ) -> ProcessedImage:
        """Validate size, extension, magic bytes, decode image, and normalize dimensions."""
        validate_upload_metadata(filename, content_type)

        max_bytes = self.settings.image_max_size_mb * 1024 * 1024
        if not raw_bytes:
            raise ValidationError("Uploaded file is empty.")
        if len(raw_bytes) > max_bytes:
            raise ValidationError(
                f"Image exceeds maximum allowed size of {self.settings.image_max_size_mb} MB."
            )

        detected_format = validate_image_signature(raw_bytes)

        try:
            with Image.open(io.BytesIO(raw_bytes)) as probe:
                probe.verify()
            with Image.open(io.BytesIO(raw_bytes)) as img:
                transposed = ImageOps.exif_transpose(img)
                rgb_image = transposed.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageProcessingError(
                "Uploaded file is corrupt or cannot be decoded as a valid image."
            ) from exc

        width, height = rgb_image.size
        if width < 32 or height < 32:
            raise ImageProcessingError("Image dimensions are too small (minimum 32x32 pixels).")

        # Resize proportionally if larger than IMAGE_MAX_DIMENSION to keep CPU inference fast
        max_dim = self.settings.image_max_dimension
        if max(width, height) > max_dim:
            scale = max_dim / float(max(width, height))
            new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
            rgb_image = rgb_image.resize(new_size, Image.Resampling.LANCZOS)
            width, height = rgb_image.size

        rgb_array = np.asarray(rgb_image, dtype=np.uint8)
        bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

        scan_tmp_dir: Path | None = None
        if self.settings.retain_uploaded_images:
            scan_tmp_dir = self.tmp_root / scan_id
            scan_tmp_dir.mkdir(parents=True, exist_ok=True)
            rgb_image.save(scan_tmp_dir / "normalized.png", format="PNG")

        return ProcessedImage(
            rgb_array=rgb_array,
            bgr_array=bgr_array,
            width=width,
            height=height,
            original_format=detected_format,
            temp_dir=scan_tmp_dir,
        )

    def encode_annotated_png_bytes(self, bgr_image: np.ndarray) -> bytes:
        """Encode an annotated BGR image to PNG bytes in memory."""
        success, buffer = cv2.imencode(".png", bgr_image)
        if not success:
            raise ImageProcessingError("Failed to encode annotated detection image.")
        return buffer.tobytes()

    def cleanup_scan(self, scan_id: str) -> None:
        """Remove any temporary files associated with a scan_id."""
        cleanup_directory_safe(self.tmp_root / scan_id)

    def purge_stale_temp_files(self, max_age_seconds: int = 3600) -> int:
        """Remove temporary scan directories older than max_age_seconds."""
        if not self.tmp_root.exists():
            return 0
        now = time.time()
        removed = 0
        for child in self.tmp_root.iterdir():
            if (now - child.stat().st_mtime) > max_age_seconds:
                cleanup_directory_safe(child)
                removed += 1
        return removed
