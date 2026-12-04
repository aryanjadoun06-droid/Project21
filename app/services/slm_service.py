"""Local Ollama SLM explanation engine with strict Pydantic validation and deterministic fallback."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError as PydanticValidationError
import requests

from app.config import Settings
from app.core.security import sanitize_untrusted_text
from app.models.schemas import (
    DuplicateFinding,
    InteractionFinding,
    MissingInfoFinding,
    ScheduleFinding,
    SlmExplanationPayload,
    SlmExplanationResult,
)

# Guardrail phrases that must never appear as autonomous directives from the SLM
_UNSAFE_DIRECTIVE_PATTERN = re.compile(
    r"\b(stop taking|discontinue immediately|increase (?:your|the) dose|"
    r"decrease (?:your|the) dose|double (?:your|the) dose|prescribe|take \d+\s*mg)\b",
    re.IGNORECASE,
)


class SlmService:
    """Translates deterministic audit findings into caregiver-friendly JSON explanations."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def explain_audit(
        self,
        *,
        overall_risk: str,
        confirmed_med_names: list[str],
        interaction_findings: list[InteractionFinding],
        duplicate_findings: list[DuplicateFinding],
        schedule_findings: list[ScheduleFinding],
        missing_info_findings: list[MissingInfoFinding],
        safety_checklist: list[str],
        enable_slm: bool = True,
    ) -> SlmExplanationResult:
        """Use local Ollama if enabled and reachable; otherwise fall back deterministically."""
        deterministic = self._build_deterministic_payload(
            overall_risk=overall_risk,
            confirmed_med_names=confirmed_med_names,
            interaction_findings=interaction_findings,
            duplicate_findings=duplicate_findings,
            schedule_findings=schedule_findings,
            missing_info_findings=missing_info_findings,
            safety_checklist=safety_checklist,
        )

        if not enable_slm:
            return SlmExplanationResult(
                status="disabled",
                model_used=None,
                fallback_reason="SLM explanation disabled for this audit request.",
                explanation=deterministic,
            )

        if not self.settings.is_ollama_local:
            return SlmExplanationResult(
                status="deterministic_fallback",
                model_used=None,
                fallback_reason="Configured Ollama URL is non-local and blocked by privacy policy.",
                explanation=deterministic,
            )

        prompt_context = self._build_verified_prompt(
            overall_risk=overall_risk,
            confirmed_med_names=confirmed_med_names,
            interaction_findings=interaction_findings,
            duplicate_findings=duplicate_findings,
            schedule_findings=schedule_findings,
            missing_info_findings=missing_info_findings,
            safety_checklist=safety_checklist,
        )

        last_reason = "Local Ollama daemon is unavailable."
        for model_name in self._candidate_models():
            try:
                raw_json = self._invoke_ollama_json(model_name=model_name, prompt=prompt_context)
                validated = self._validate_slm_output(raw_json)
                return SlmExplanationResult(
                    status="ollama_verified",
                    model_used=model_name,
                    fallback_reason=None,
                    explanation=validated,
                )
            except (requests.RequestException, ValueError, PydanticValidationError) as exc:
                last_reason = f"{model_name}: {exc}"

        return SlmExplanationResult(
            status="deterministic_fallback",
            model_used=None,
            fallback_reason=last_reason,
            explanation=deterministic,
        )

    def _candidate_models(self) -> list[str]:
        models = [self.settings.ollama_model]
        if (
            self.settings.ollama_fallback_model
            and self.settings.ollama_fallback_model != self.settings.ollama_model
        ):
            models.append(self.settings.ollama_fallback_model)
        return models

    def _invoke_ollama_json(self, *, model_name: str, prompt: str) -> str:
        """Call local Ollama /api/generate with strict JSON format enabled."""
        response = requests.post(
            f"{self.settings.ollama_base_url}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 450,
                },
            },
            timeout=self.settings.ollama_timeout_seconds,
        )
        if response.status_code != 200:
            raise ValueError(f"HTTP {response.status_code} from Ollama")
        payload: dict[str, Any] = response.json()
        raw_text = payload.get("response", "")
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("Empty response from Ollama")
        return raw_text.strip()

    def _validate_slm_output(self, raw_json: str) -> SlmExplanationPayload:
        """Validate strict JSON schema and safety guardrails before returning SLM text."""
        parsed = json.loads(raw_json)
        validated = SlmExplanationPayload.model_validate(parsed)

        combined_text = " ".join(
            [
                validated.summary,
                *validated.key_warnings,
                *validated.caregiver_checklist,
                *validated.questions_for_pharmacist,
            ]
        )
        if _UNSAFE_DIRECTIVE_PATTERN.search(combined_text):
            raise ValueError(
                "SLM output failed safety guardrail (contained dose-change or prescription directive)."
            )
        return validated

    @staticmethod
    def _build_verified_prompt(
        *,
        overall_risk: str,
        confirmed_med_names: list[str],
        interaction_findings: list[InteractionFinding],
        duplicate_findings: list[DuplicateFinding],
        schedule_findings: list[ScheduleFinding],
        missing_info_findings: list[MissingInfoFinding],
        safety_checklist: list[str],
    ) -> str:
        """Construct a constrained prompt containing only verified deterministic facts."""
        verified_facts = {
            "overall_risk": sanitize_untrusted_text(overall_risk, 40),
            "confirmed_medications": [
                sanitize_untrusted_text(name, 120) for name in confirmed_med_names
            ],
            "known_interactions": [
                {
                    "pair": f"{f.drug_a} + {f.drug_b}",
                    "severity": f.severity,
                    "fact": sanitize_untrusted_text(f.description, 220),
                }
                for f in interaction_findings
                if f.known_pair
            ],
            "unknown_pairs_count": sum(1 for f in interaction_findings if not f.known_pair),
            "duplicates": [sanitize_untrusted_text(d.message, 200) for d in duplicate_findings],
            "schedule_conflicts": [sanitize_untrusted_text(s.message, 200) for s in schedule_findings],
            "missing_info_count": len(missing_info_findings),
            "checklist": [sanitize_untrusted_text(c, 180) for c in safety_checklist],
        }

        return (
            "You are a caregiver communication assistant for PillVision AI.\n"
            "STRICT RULES:\n"
            "1. Explain ONLY the verified findings provided in the JSON below in plain, calm language.\n"
            "2. NEVER invent new drug interactions, medical sources, or diagnoses.\n"
            "3. NEVER recommend changing doses, stopping medications, or prescribing drugs.\n"
            "4. Always advise confirming questions with a licensed pharmacist or physician.\n"
            "5. Output ONLY valid JSON matching keys: "
            '{"summary": str, "key_warnings": [str], "caregiver_checklist": [str], "questions_for_pharmacist": [str]}.\n\n'
            f"VERIFIED_FINDINGS:\n{json.dumps(verified_facts, ensure_ascii=False)}"
        )

    @staticmethod
    def _build_deterministic_payload(
        *,
        overall_risk: str,
        confirmed_med_names: list[str],
        interaction_findings: list[InteractionFinding],
        duplicate_findings: list[DuplicateFinding],
        schedule_findings: list[ScheduleFinding],
        missing_info_findings: list[MissingInfoFinding],
        safety_checklist: list[str],
    ) -> SlmExplanationPayload:
        """Rule-based caregiver explanation used when Ollama is offline or rejected."""
        known_severe = [f for f in interaction_findings if f.known_pair and f.severity == "Severe"]
        known_moderate = [f for f in interaction_findings if f.known_pair and f.severity == "Moderate"]
        unknown_pairs = [f for f in interaction_findings if not f.known_pair]

        summary_parts = [
            f"Reviewed {len(confirmed_med_names)} medication(s) with an overall safety status of '{overall_risk}'."
        ]
        if known_severe:
            summary_parts.append(
                f"Found {len(known_severe)} severe drug interaction alert(s) that require prompt pharmacist or physician verification."
            )
        if duplicate_findings:
            summary_parts.append(
                f"Detected {len(duplicate_findings)} duplicate medication or shared active-ingredient warning(s)."
            )
        if known_moderate:
            summary_parts.append(
                f"Found {len(known_moderate)} moderate interaction(s) to review with the care team."
            )
        if unknown_pairs:
            summary_parts.append(
                f"{len(unknown_pairs)} medication pair(s) have no entry in the local reference dataset and must be verified externally."
            )
        if not known_severe and not duplicate_findings and not known_moderate and not unknown_pairs:
            summary_parts.append(
                "No documented interactions or duplicates were found among the reviewed local records."
            )

        warnings: list[str] = []
        for f in known_severe + known_moderate:
            warnings.append(f"[{f.severity}] {f.drug_a} + {f.drug_b}: {f.description}")
        for d in duplicate_findings:
            warnings.append(f"[{d.severity} Duplicate] {d.message}")
        for s in schedule_findings:
            warnings.append(f"[Schedule] {s.message}")
        if not warnings and unknown_pairs:
            warnings.append(
                "Some medication pairs lack interaction records in the local reference dataset; confirm with a pharmacist."
            )

        questions = [
            "Please confirm that every pill in this group matches the patient's current prescription list.",
        ]
        if known_severe or duplicate_findings:
            questions.append(
                "Are these interacting or overlapping medications intended to be taken together, or was one discontinued?"
            )
        if schedule_findings or missing_info_findings:
            questions.append(
                "What exact spacing and timing instructions should be followed for each medication?"
            )

        return SlmExplanationPayload(
            summary=" ".join(summary_parts),
            key_warnings=warnings[:10],
            caregiver_checklist=safety_checklist[:10],
            questions_for_pharmacist=questions[:6],
        )
