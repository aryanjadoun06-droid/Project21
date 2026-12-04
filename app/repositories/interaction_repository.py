"""Repository for loading and querying the local drug interaction JSON store."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class InteractionEntry:
    """Verified local drug-drug interaction record."""

    drug_a: str
    drug_b: str
    severity: str
    description: str
    evidence_source: str
    recommended_action: str
    schedule_conflict: bool = False
    timing_rule: str | None = None


class InteractionRepository:
    """Symmetric lookup repository over app/data/interactions.json."""

    def __init__(self, interactions_path: Path) -> None:
        self.interactions_path = interactions_path
        self._metadata: dict[str, str] = {}
        self._pair_index: dict[tuple[str, str], InteractionEntry] = {}
        self._loaded = False
        self.reload()

    @staticmethod
    def _normalize_key(name: str) -> str:
        return " ".join(name.strip().lower().split())

    def reload(self) -> None:
        """Load interaction records from disk if the file exists."""
        self._pair_index.clear()
        self._metadata = {}
        self._loaded = False

        if not self.interactions_path.is_file():
            return

        raw = json.loads(self.interactions_path.read_text(encoding="utf-8"))
        self._metadata = raw.get("metadata", {})
        for item in raw.get("interactions", []):
            entry = InteractionEntry(
                drug_a=item["drug_a"],
                drug_b=item["drug_b"],
                severity=item["severity"],
                description=item["description"],
                evidence_source=item["evidence_source"],
                recommended_action=item["recommended_action"],
                schedule_conflict=bool(item.get("schedule_conflict", False)),
                timing_rule=item.get("timing_rule"),
            )
            key = self._pair_key(entry.drug_a, entry.drug_b)
            self._pair_index[key] = entry
        self._loaded = True

    @classmethod
    def _pair_key(cls, name_a: str, name_b: str) -> tuple[str, str]:
        a = cls._normalize_key(name_a)
        b = cls._normalize_key(name_b)
        return (a, b) if a <= b else (b, a)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def dataset_source(self) -> str:
        return self._metadata.get(
            "dataset_name",
            "PillVision Local Reference Drug Interaction Dataset",
        )

    def find_interaction(self, ingredient_a: str, ingredient_b: str) -> InteractionEntry | None:
        """Look up a pair symmetrically; return None when pair is absent."""
        if not self._loaded:
            return None
        return self._pair_index.get(self._pair_key(ingredient_a, ingredient_b))
