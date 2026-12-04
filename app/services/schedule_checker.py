"""Rule-based medication schedule conflict checker.

Only evaluates conflicts that can be established directly from supplied schedule
entries and verified local timing rules. Never invents dosing intervals.
"""

from __future__ import annotations

from app.models.schemas import MissingInfoFinding, ScheduleFinding
from app.repositories.interaction_repository import InteractionRepository
from app.services.interaction_checker import ResolvedMedication


class ScheduleChecker:
    """Checks supplied medication schedules for missing timing or verified slot conflicts."""

    def __init__(self, interaction_repo: InteractionRepository) -> None:
        self.interaction_repo = interaction_repo

    def check_schedules(
        self, resolved: list[ResolvedMedication]
    ) -> tuple[list[ScheduleFinding], list[MissingInfoFinding]]:
        """Evaluate supplied slots without fabricating dosing regimens."""
        schedule_findings: list[ScheduleFinding] = []
        missing_schedule_findings: list[MissingInfoFinding] = []

        for entry in resolved:
            slot = entry.input_item.schedule_slot
            time_str = entry.input_item.schedule_time
            if slot == "unspecified" and not time_str:
                missing_schedule_findings.append(
                    MissingInfoFinding(
                        severity="Info",
                        subject=f"{entry.record.generic_name} ({entry.record.strength})",
                        message=(
                            "No prescribed administration time slot was supplied for this "
                            "medication; timing conflict checks are limited to supplied schedules."
                        ),
                    )
                )

        # Check pairs that share a supplied slot (or exact supplied time) and have verified timing rules
        for i in range(len(resolved)):
            for j in range(i + 1, len(resolved)):
                a = resolved[i]
                b = resolved[j]

                slot_a = a.input_item.schedule_slot
                slot_b = b.input_item.schedule_slot
                same_slot = slot_a != "unspecified" and slot_a == slot_b
                same_exact_time = (
                    bool(a.input_item.schedule_time)
                    and a.input_item.schedule_time == b.input_item.schedule_time
                )

                if not (same_slot or same_exact_time):
                    continue

                slot_label = (
                    a.input_item.schedule_time if same_exact_time else slot_a
                )

                # Same drug scheduled twice in the exact same slot
                if a.record.drug_id == b.record.drug_id:
                    schedule_findings.append(
                        ScheduleFinding(
                            severity="Moderate",
                            involved_drugs=[
                                f"{a.record.generic_name} ({a.record.strength})"
                            ],
                            message=(
                                f"Duplicate entries of {a.record.generic_name} are both "
                                f"assigned to the '{slot_label}' slot."
                            ),
                        )
                    )
                    continue

                # Verified timing interaction rule from local dataset
                rule = self.interaction_repo.find_interaction(
                    a.record.active_ingredient,
                    b.record.active_ingredient,
                )
                if rule is not None and rule.schedule_conflict:
                    schedule_findings.append(
                        ScheduleFinding(
                            severity="Moderate",
                            involved_drugs=[
                                f"{a.record.generic_name} ({a.record.strength})",
                                f"{b.record.generic_name} ({b.record.strength})",
                            ],
                            message=(
                                f"Both medications are scheduled for '{slot_label}': "
                                f"{rule.timing_rule or rule.description}"
                            ),
                            evidence_source=rule.evidence_source,
                        )
                    )

        return schedule_findings, missing_schedule_findings
