"""Deterministic rule-based medication safety audit engine."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from app.core.database import DrugRecord
from app.models.schemas import (
    ConfirmedMedicationInput,
    DuplicateFinding,
    InteractionFinding,
    MissingInfoFinding,
)
from app.repositories.interaction_repository import InteractionRepository


@dataclass
class ResolvedMedication:
    """Confirmed or submitted medication paired with its SQLite record."""

    input_item: ConfirmedMedicationInput
    record: DrugRecord


class InteractionChecker:
    """Audits pairwise drug-drug interactions, duplicates, and missing records deterministically."""

    def __init__(self, interaction_repo: InteractionRepository) -> None:
        self.interaction_repo = interaction_repo

    @staticmethod
    def _normalize(value: str) -> str:
        return " ".join(value.strip().lower().split())

    def check_medications(
        self,
        *,
        submitted_items: list[ConfirmedMedicationInput],
        drug_records_by_id: dict[str, DrugRecord],
    ) -> tuple[
        list[ResolvedMedication],
        list[InteractionFinding],
        list[DuplicateFinding],
        list[MissingInfoFinding],
        list[str],
    ]:
        """Run all deterministic drug safety checks without inventing interaction data."""
        resolved: list[ResolvedMedication] = []
        missing_findings: list[MissingInfoFinding] = []
        evidence_refs: set[str] = set()

        for item in submitted_items:
            record = drug_records_by_id.get(item.drug_id)
            if record is None:
                missing_findings.append(
                    MissingInfoFinding(
                        severity="Moderate",
                        subject=item.drug_id,
                        message=(
                            f"Drug ID '{item.drug_id}' does not exist in the local catalogue; "
                            "it could not be included in interaction checking."
                        ),
                    )
                )
                continue

            resolved.append(ResolvedMedication(input_item=item, record=record))
            evidence_refs.add(record.database_source)
            evidence_refs.add(record.identification_reference)

            if not item.caregiver_confirmed:
                missing_findings.append(
                    MissingInfoFinding(
                        severity="Moderate",
                        subject=f"{record.generic_name} ({record.strength})",
                        message=(
                            "This medication entry was not explicitly confirmed by a caregiver. "
                            "Verify imprint and strength before administering."
                        ),
                    )
                )
            if item.confidence is not None and item.confidence < 0.65:
                missing_findings.append(
                    MissingInfoFinding(
                        severity="Info",
                        subject=f"{record.generic_name} ({record.strength})",
                        message=(
                            f"Model detection confidence was low ({item.confidence:.0%}); "
                            "rely on physical imprint verification."
                        ),
                    )
                )

        duplicate_findings = self._check_duplicates(resolved)
        interaction_findings, pair_refs = self._check_pairwise_interactions(resolved)
        evidence_refs.update(pair_refs)

        return (
            resolved,
            interaction_findings,
            duplicate_findings,
            missing_findings,
            sorted(evidence_refs),
        )

    def _check_duplicates(self, resolved: list[ResolvedMedication]) -> list[DuplicateFinding]:
        """Detect duplicate medication entries and shared active ingredients."""
        findings: list[DuplicateFinding] = []

        by_generic: dict[str, list[ResolvedMedication]] = defaultdict(list)
        by_ingredient: dict[str, list[ResolvedMedication]] = defaultdict(list)

        for entry in resolved:
            by_generic[self._normalize(entry.record.generic_name)].append(entry)
            # Support multi-ingredient entries separated by '/' or '+'
            for part in entry.record.active_ingredient.replace("+", "/").split("/"):
                norm_part = self._normalize(part)
                if norm_part:
                    by_ingredient[norm_part].append(entry)

        flagged_drug_sets: set[tuple[str, ...]] = set()
        for _gen_key, entries in by_generic.items():
            if len(entries) > 1:
                names = [f"{e.record.generic_name} ({e.record.strength})" for e in entries]
                flagged_drug_sets.add(tuple(sorted(e.record.drug_id for e in entries)))
                findings.append(
                    DuplicateFinding(
                        finding_type="duplicate_medication",
                        severity="Severe",
                        item_name=entries[0].record.generic_name,
                        involved_drugs=names,
                        message=(
                            f"Duplicate medication detected: {len(entries)} entries of "
                            f"{entries[0].record.generic_name}."
                        ),
                        recommended_action=(
                            "Confirm with the prescriber or pharmacist whether multiple doses "
                            "or duplicate tablets were placed together accidentally."
                        ),
                    )
                )

        for ing_key, entries in by_ingredient.items():
            if len(entries) > 1:
                unique_ids = tuple(sorted(e.record.drug_id for e in entries))
                # Avoid double-reporting if the exact same medication was already flagged as duplicate_medication
                if len(set(unique_ids)) == 1 and unique_ids in flagged_drug_sets:
                    continue
                names = [
                    f"{e.record.generic_name}"
                    + (f" [{e.record.brand_name}]" if e.record.brand_name else "")
                    + f" ({e.record.strength})"
                    for e in entries
                ]
                findings.append(
                    DuplicateFinding(
                        finding_type="duplicate_active_ingredient",
                        severity="Severe",
                        item_name=ing_key.title(),
                        involved_drugs=names,
                        message=(
                            f"Duplicate active ingredient '{ing_key.title()}' found across "
                            f"{len(entries)} medications ({', '.join(names)})."
                        ),
                        recommended_action=(
                            "Check total daily cumulative dose with a pharmacist to avoid "
                            "accidental overdose from overlapping products."
                        ),
                    )
                )

        return findings

    def _check_pairwise_interactions(
        self, resolved: list[ResolvedMedication]
    ) -> tuple[list[InteractionFinding], set[str]]:
        """Check every unique medication pair against the local interaction store."""
        findings: list[InteractionFinding] = []
        refs: set[str] = set()
        seen_pairs: set[tuple[str, str]] = set()

        for i in range(len(resolved)):
            for j in range(i + 1, len(resolved)):
                med_a = resolved[i].record
                med_b = resolved[j].record
                if med_a.drug_id == med_b.drug_id:
                    continue

                pair_key = tuple(sorted((med_a.drug_id, med_b.drug_id)))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                # Check across active ingredients (and generic names as fallback)
                match = self._lookup_pair(med_a, med_b)
                if match is not None:
                    refs.add(match.evidence_source)
                    findings.append(
                        InteractionFinding(
                            drug_a=f"{med_a.generic_name} ({med_a.strength})",
                            drug_b=f"{med_b.generic_name} ({med_b.strength})",
                            active_ingredient_a=med_a.active_ingredient,
                            active_ingredient_b=med_b.active_ingredient,
                            severity=match.severity,  # type: ignore[arg-type]
                            description=match.description,
                            evidence_source=match.evidence_source,
                            recommended_action=match.recommended_action,
                            known_pair=True,
                        )
                    )
                else:
                    refs.add(self.interaction_repo.dataset_source)
                    findings.append(
                        InteractionFinding(
                            drug_a=f"{med_a.generic_name} ({med_a.strength})",
                            drug_b=f"{med_b.generic_name} ({med_b.strength})",
                            active_ingredient_a=med_a.active_ingredient,
                            active_ingredient_b=med_b.active_ingredient,
                            severity="Unknown / insufficient evidence",
                            description=(
                                "Interaction information unavailable in the local reference "
                                "database for this medication pair. Absence of a record does "
                                "not guarantee safety."
                            ),
                            evidence_source=self.interaction_repo.dataset_source,
                            recommended_action=(
                                "Verify this combination with a licensed pharmacist or "
                                "official prescribing information."
                            ),
                            known_pair=False,
                        )
                    )

        # Sort Severe -> Moderate -> Minor -> Unknown
        order = {"Severe": 0, "Moderate": 1, "Minor": 2, "Unknown / insufficient evidence": 3}
        findings.sort(key=lambda f: order.get(f.severity, 9))
        return findings, refs

    def _lookup_pair(self, med_a: DrugRecord, med_b: DrugRecord):
        tokens_a = [
            t.strip()
            for t in (med_a.active_ingredient.replace("+", "/").split("/") + [med_a.generic_name])
            if t.strip()
        ]
        tokens_b = [
            t.strip()
            for t in (med_b.active_ingredient.replace("+", "/").split("/") + [med_b.generic_name])
            if t.strip()
        ]
        for ta in tokens_a:
            for tb in tokens_b:
                entry = self.interaction_repo.find_interaction(ta, tb)
                if entry is not None:
                    return entry
        return None
