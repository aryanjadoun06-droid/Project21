"""REST API route modules."""

from fastapi import APIRouter

from app.api.routes.audit import router as audit_router
from app.api.routes.detection import router as detection_router
from app.api.routes.drugs import router as drugs_router
from app.api.routes.health import router as health_router
from app.api.routes.reports import router as reports_router

api_router = APIRouter(prefix="/api")
api_router.include_router(health_router, tags=["System Health"])
api_router.include_router(detection_router, tags=["Pill Detection"])
api_router.include_router(drugs_router, tags=["Drug Catalogue & Matching"])
api_router.include_router(audit_router, tags=["Safety Audit & History"])
api_router.include_router(reports_router, tags=["Reports & Offline Voice"])
