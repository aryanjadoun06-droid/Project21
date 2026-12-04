"""Structured application exceptions and FastAPI error handlers."""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse


class PillVisionError(Exception):
    """Base exception for domain and infrastructure errors in PillVision AI."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "internal_error",
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details or {}


class ValidationError(PillVisionError):
    """Raised when uploaded media or input payloads fail safety validation."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="validation_error",
            details=details,
        )


class ImageProcessingError(PillVisionError):
    """Raised when an uploaded image is corrupt, unsupported, or unreadable."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            status_code=422,
            error_code="invalid_image",
            details=details,
        )


class ModelUnavailableError(PillVisionError):
    """Raised when detection weights are missing and demo mode is not requested."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="model_unavailable",
            details=details,
        )


class ResourceNotFoundError(PillVisionError):
    """Raised when a requested drug, scan, or report record does not exist."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="not_found",
            details=details,
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach consistent JSON error responses to the FastAPI application."""

    @app.exception_handler(PillVisionError)
    async def handle_pillvision_error(
        _request: Request, exc: PillVisionError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.error_code,
                "message": exc.message,
                "details": exc.details,
            },
        )
