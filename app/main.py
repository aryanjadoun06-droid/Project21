"""FastAPI application entry point for PillVision AI."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.routes import api_router
from app.config import Settings, get_settings
from app.core.database import DatabaseManager
from app.core.exceptions import register_exception_handlers
from app.models.detector import YoloOnnxDetector
from app.repositories.interaction_repository import InteractionRepository
from app.services.detection_service import DetectionService
from app.services.drug_matching import DrugMatchingService
from app.services.image_processor import ImageProcessor
from app.services.interaction_checker import InteractionChecker
from app.services.report_service import ReportService
from app.services.schedule_checker import ScheduleChecker
from app.services.slm_service import SlmService
from app.services.voice_service import VoiceService

logger = logging.getLogger(__name__)


def _configure_logging(level: str) -> None:
    """Set up minimal, privacy-safe application logging."""
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance with singleton services."""
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    # Ensure writable runtime directories exist locally without failing on read-only app dirs
    for runtime_dir in (cfg.database_path.parent, cfg.reports_dir, cfg.temp_dir or (cfg.data_dir / "tmp")):
        runtime_dir.mkdir(parents=True, exist_ok=True)

    db_manager = DatabaseManager(cfg.database_path)
    interaction_repo = InteractionRepository(cfg.interactions_path)
    image_processor = ImageProcessor(cfg)
    detector = YoloOnnxDetector(
        weights_path=cfg.weights_path,
        confidence_threshold=cfg.detection_confidence_threshold,
        iou_threshold=cfg.detection_iou_threshold,
        intra_op_threads=cfg.onnx_intra_op_threads,
    )
    detection_service = DetectionService(
        settings=cfg,
        image_processor=image_processor,
        detector=detector,
    )
    drug_matching_service = DrugMatchingService(
        confidence_threshold=max(cfg.detection_confidence_threshold, 0.65)
    )
    interaction_checker = InteractionChecker(interaction_repo)
    schedule_checker = ScheduleChecker(interaction_repo)
    slm_service = SlmService(cfg)
    report_service = ReportService(cfg.reports_dir)
    voice_service = VoiceService(cfg.reports_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        db_manager.initialize(seed_if_empty=True)
        image_processor.purge_stale_temp_files()
        logger.info(
            "%s v%s ready (offline_only=%s, yolo_onnx=%s)",
            cfg.app_name,
            cfg.app_version,
            cfg.is_ollama_local,
            detector.is_available,
        )
        yield
        if not cfg.retain_uploaded_images:
            image_processor.purge_stale_temp_files(max_age_seconds=0)
        db_manager.engine.dispose()

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "On-Device Polypharmacy Multi-Pill Identification & Drug Interaction "
            "Safety Audit Engine (Offline-First)."
        ),
        lifespan=lifespan,
    )

    application.state.settings = cfg
    application.state.db_manager = db_manager
    application.state.interaction_repo = interaction_repo
    application.state.image_processor = image_processor
    application.state.detector = detector
    application.state.detection_service = detection_service
    application.state.drug_matching_service = drug_matching_service
    application.state.interaction_checker = interaction_checker
    application.state.schedule_checker = schedule_checker
    application.state.slm_service = slm_service
    application.state.report_service = report_service
    application.state.voice_service = voice_service

    application.dependency_overrides[get_settings] = lambda: cfg

    register_exception_handlers(application)
    application.include_router(api_router)

    if cfg.static_dir.exists():
        application.mount(
            "/static",
            StaticFiles(directory=str(cfg.static_dir)),
            name="static",
        )

    templates = Jinja2Templates(directory=str(cfg.templates_dir))

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "app_name": cfg.app_name,
                "app_version": cfg.app_version,
                "offline_only": cfg.is_ollama_local,
                "confidence_threshold": cfg.detection_confidence_threshold,
                "retain_images": cfg.retain_uploaded_images,
                "ollama_model": cfg.ollama_model,
            },
        )

    return application


app = create_app()
