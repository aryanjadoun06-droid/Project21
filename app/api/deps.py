"""FastAPI dependency helpers retrieving singleton services from app.state."""

from __future__ import annotations

from typing import Iterator

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.database import DatabaseManager
from app.repositories.drug_repository import DrugRepository
from app.repositories.interaction_repository import InteractionRepository
from app.repositories.scan_repository import ScanRepository
from app.services.detection_service import DetectionService
from app.services.drug_matching import DrugMatchingService
from app.services.interaction_checker import InteractionChecker
from app.services.report_service import ReportService
from app.services.schedule_checker import ScheduleChecker
from app.services.slm_service import SlmService
from app.services.voice_service import VoiceService


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_db_manager(request: Request) -> DatabaseManager:
    return request.app.state.db_manager


def get_db_session(db: DatabaseManager = Depends(get_db_manager)) -> Iterator[Session]:
    yield from db.get_session()


def get_drug_repo(session: Session = Depends(get_db_session)) -> DrugRepository:
    return DrugRepository(session)


def get_scan_repo(session: Session = Depends(get_db_session)) -> ScanRepository:
    return ScanRepository(session)


def get_interaction_repo(request: Request) -> InteractionRepository:
    return request.app.state.interaction_repo


def get_detection_service(request: Request) -> DetectionService:
    return request.app.state.detection_service


def get_drug_matching_service(request: Request) -> DrugMatchingService:
    return request.app.state.drug_matching_service


def get_interaction_checker(request: Request) -> InteractionChecker:
    return request.app.state.interaction_checker


def get_schedule_checker(request: Request) -> ScheduleChecker:
    return request.app.state.schedule_checker


def get_slm_service(request: Request) -> SlmService:
    return request.app.state.slm_service


def get_report_service(request: Request) -> ReportService:
    return request.app.state.report_service


def get_voice_service(request: Request) -> VoiceService:
    return request.app.state.voice_service
