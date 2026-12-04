"""Tests for drug catalogue, matching, safety audit rules, and SLM guardrails."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
from app.services.slm_service import SlmService


def test_drug_catalogue_endpoints_and_unknown_drug(client: TestClient) -> None:
    list_res = client.get("/api/drugs")
    assert list_res.status_code == 200
    data = list_res.json()
    assert data["total"] >= 15

    search_res = client.get("/api/drugs?q=Warfarin")
    assert search_res.status_code == 200
    assert any(d["drug_id"] == "DRG-WARF-005" for d in search_res.json()["drugs"])

    detail_res = client.get("/api/drugs/DRG-WARF-005")
    assert detail_res.status_code == 200
    assert detail_res.json()["active_ingredient"] == "Warfarin"

    missing_res = client.get("/api/drugs/DRG-DOES-NOT-EXIST")
    assert missing_res.status_code == 404


def test_drug_matching_separates_model_prediction_from_confirmation(client: TestClient) -> None:
    res = client.post(
        "/api/drugs/match",
        json={
            "scan_id": "scan_test01",
            "detections": [
                {
                    "detection_id": "p1",
                    "predicted_class": "warfarin_5mg",
                    "confidence": 0.42,
                    "manual_drug_id": None,
                },
                {
                    "detection_id": "p2",
                    "predicted_class": "unidentified_pill",
                    "confidence": 0.50,
                    "manual_drug_id": "DRG-ASPR-081",
                },
            ],
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["confirmed_count"] == 1
    assert body["uncertain_count"] == 1

    p1, p2 = body["results"]
    assert p1["confirmed_drug_id"] is None
    assert p1["uncertain"] is True
    assert p1["candidates"][0]["drug_id"] == "DRG-WARF-005"

    assert p2["predicted_class"] == "unidentified_pill"
    assert p2["confirmed_drug_id"] == "DRG-ASPR-081"
    assert p2["matching_status"] == "caregiver_confirmed"
    assert p2["uncertain"] is False


def test_audit_detects_severe_and_unknown_interaction_pairs(client: TestClient) -> None:
    # Warfarin + Aspirin = Severe; Warfarin + Atorvastatin = Unknown / insufficient evidence
    res = client.post(
        "/api/audit",
        json={
            "medications": [
                {"drug_id": "DRG-WARF-005", "caregiver_confirmed": True, "schedule_slot": "morning"},
                {"drug_id": "DRG-ASPR-081", "caregiver_confirmed": True, "schedule_slot": "morning"},
                {"drug_id": "DRG-ATOR-020", "caregiver_confirmed": True, "schedule_slot": "evening"},
            ],
            "include_slm_explanation": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["overall_risk"] == "High"

    severe = [f for f in body["interaction_findings"] if f["severity"] == "Severe"]
    unknown = [f for f in body["interaction_findings"] if not f["known_pair"]]
    assert len(severe) == 1
    assert "bleeding" in severe[0]["description"].lower()
    assert len(unknown) >= 1
    assert "Interaction information unavailable" in unknown[0]["description"]


def test_audit_detects_duplicate_medications_and_duplicate_ingredients(client: TestClient) -> None:
    # Acetaminophen 500mg + Tylenol PM (Acetaminophen/Diphenhydramine) -> duplicate active ingredient
    # plus duplicate Metformin 500mg -> duplicate medication
    res = client.post(
        "/api/audit",
        json={
            "medications": [
                {"drug_id": "DRG-ACET-500", "caregiver_confirmed": True, "schedule_slot": "morning"},
                {"drug_id": "DRG-TYPM-500", "caregiver_confirmed": True, "schedule_slot": "bedtime"},
                {"drug_id": "DRG-METF-500", "caregiver_confirmed": True, "schedule_slot": "morning"},
                {"drug_id": "DRG-METF-500", "caregiver_confirmed": True, "schedule_slot": "evening"},
            ],
            "include_slm_explanation": False,
        },
    )
    assert res.status_code == 200
    dups = res.json()["duplicate_findings"]
    types = {d["finding_type"] for d in dups}
    assert "duplicate_medication" in types
    assert "duplicate_active_ingredient" in types


def test_audit_flags_schedule_conflict_and_missing_schedules(client: TestClient) -> None:
    res = client.post(
        "/api/audit",
        json={
            "medications": [
                {"drug_id": "DRG-LEVO-050", "caregiver_confirmed": True, "schedule_slot": "morning"},
                {"drug_id": "DRG-OMEP-020", "caregiver_confirmed": True, "schedule_slot": "morning"},
                {"drug_id": "DRG-AMLO-005", "caregiver_confirmed": False, "schedule_slot": "unspecified"},
            ],
            "include_slm_explanation": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["schedule_findings"]) >= 1
    assert any("morning" in s["message"] for s in body["schedule_findings"])
    assert body["unconfirmed_count"] == 1
    assert any("administration time slot" in m["message"] for m in body["missing_info_findings"])


def test_slm_falls_back_when_ollama_unavailable_or_invalid_json(
    test_settings: Settings, monkeypatch
) -> None:
    slm = SlmService(test_settings)

    # 1. Unavailable Ollama
    def _raise_conn(*_args, **_kwargs):
        import requests

        raise requests.ConnectionError("Connection refused")

    monkeypatch.setattr("app.services.slm_service.requests.post", _raise_conn)
    res_offline = slm.explain_audit(
        overall_risk="High",
        confirmed_med_names=["Warfarin Sodium (5 mg)", "Aspirin (81 mg)"],
        interaction_findings=[],
        duplicate_findings=[],
        schedule_findings=[],
        missing_info_findings=[],
        safety_checklist=["Confirm with pharmacist."],
        enable_slm=True,
    )
    assert res_offline.status == "deterministic_fallback"
    assert "Warfarin" in res_offline.explanation.summary or "High" in res_offline.explanation.summary

    # 2. Invalid JSON from Ollama
    class _FakeResp:
        def __init__(self, text: str) -> None:
            self.status_code = 200
            self._text = text

        def json(self):
            return {"response": self._text}

    monkeypatch.setattr(
        "app.services.slm_service.requests.post",
        lambda *_args, **_kwargs: _FakeResp("{not valid json"),
    )
    res_bad_json = slm.explain_audit(
        overall_risk="Moderate",
        confirmed_med_names=["Lisinopril (10 mg)"],
        interaction_findings=[],
        duplicate_findings=[],
        schedule_findings=[],
        missing_info_findings=[],
        safety_checklist=["Confirm with pharmacist."],
        enable_slm=True,
    )
    assert res_bad_json.status == "deterministic_fallback"

    # 3. Unsafe directive rejected by guardrail
    unsafe_json = (
        '{"summary": "You should stop taking warfarin immediately and take 10 mg aspirin instead.", '
        '"key_warnings": [], "caregiver_checklist": [], "questions_for_pharmacist": []}'
    )
    monkeypatch.setattr(
        "app.services.slm_service.requests.post",
        lambda *_args, **_kwargs: _FakeResp(unsafe_json),
    )
    res_unsafe = slm.explain_audit(
        overall_risk="High",
        confirmed_med_names=["Warfarin Sodium (5 mg)"],
        interaction_findings=[],
        duplicate_findings=[],
        schedule_findings=[],
        missing_info_findings=[],
        safety_checklist=["Confirm with pharmacist."],
        enable_slm=True,
    )
    assert res_unsafe.status == "deterministic_fallback"
    assert "guardrail" in (res_unsafe.fallback_reason or "").lower()
