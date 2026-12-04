"""Initialize and seed the local SQLite medication catalogue (app/data/drugs.db)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import func, select

from app.config import get_settings
from app.core.database import DatabaseManager, DrugRecord
from app.repositories.interaction_repository import InteractionRepository


def main() -> None:
    settings = get_settings()
    db = DatabaseManager(settings.database_path)
    db.initialize(seed_if_empty=True)

    with db.SessionLocal() as session:
        count = session.scalar(select(func.count(DrugRecord.id))) or 0

    interaction_repo = InteractionRepository(settings.interactions_path)
    print(f"Database initialized at: {settings.database_path}")
    print(f"Total drug records: {count}")
    print(f"Interaction dataset loaded: {interaction_repo.is_loaded} ({settings.interactions_path})")


if __name__ == "__main__":
    main()
