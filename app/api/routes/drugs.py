"""Drug catalogue lookup and candidate matching API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_drug_matching_service, get_drug_repo
from app.core.exceptions import ResourceNotFoundError
from app.core.security import validate_safe_identifier
from app.models.schemas import DrugItem, DrugListResponse, DrugMatchRequest, DrugMatchResponse
from app.repositories.drug_repository import DrugRepository
from app.services.drug_matching import DrugMatchingService, to_drug_item

router = APIRouter()


@router.get("/drugs", response_model=DrugListResponse, summary="List or search local drug catalogue")
async def list_drugs(
    q: str | None = Query(default=None, max_length=80, description="Optional search filter"),
    limit: int = Query(default=100, ge=1, le=200),
    drug_repo: DrugRepository = Depends(get_drug_repo),
) -> DrugListResponse:
    """Return medication records stored in the local SQLite catalogue."""
    records = drug_repo.list_drugs(query=q, limit=limit)
    items = [to_drug_item(rec) for rec in records]
    return DrugListResponse(total=len(items), drugs=items)


@router.get("/drugs/{drug_id}", response_model=DrugItem, summary="Get drug record details")
async def get_drug_detail(
    drug_id: str,
    drug_repo: DrugRepository = Depends(get_drug_repo),
) -> DrugItem:
    """Fetch a single medication record by its canonical drug_id."""
    safe_id = validate_safe_identifier(drug_id, label="drug_id")
    record = drug_repo.get_by_drug_id(safe_id)
    if record is None:
        raise ResourceNotFoundError(f"Medication '{safe_id}' was not found in the local catalogue.")
    return to_drug_item(record)


@router.post("/drugs/match", response_model=DrugMatchResponse, summary="Match detections and apply manual confirmations")
async def match_drugs(
    payload: DrugMatchRequest,
    drug_repo: DrugRepository = Depends(get_drug_repo),
    matching_service: DrugMatchingService = Depends(get_drug_matching_service),
) -> DrugMatchResponse:
    """Resolve model predictions to candidates while keeping caregiver confirmation separate."""
    return matching_service.match_detections(payload, drug_repo)
