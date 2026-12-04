"""SQLite database schema, session factory, and reference drug catalogue seeding."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterator

from sqlalchemy import DateTime, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM models."""


class DrugRecord(Base):
    """Local reference catalogue entry for an oral medication."""

    __tablename__ = "drugs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    drug_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    yolo_class_label: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    generic_name: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    brand_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    active_ingredient: Mapped[str] = mapped_column(String(160), index=True, nullable=False)
    strength: Mapped[str] = mapped_column(String(64), nullable=False)
    pill_shape: Mapped[str] = mapped_column(String(64), nullable=False)
    pill_color: Mapped[str] = mapped_column(String(64), nullable=False)
    imprint: Mapped[str] = mapped_column(String(64), nullable=False)
    drug_class: Mapped[str] = mapped_column(String(120), nullable=False)
    identification_reference: Mapped[str] = mapped_column(String(200), nullable=False)
    database_source: Mapped[str] = mapped_column(String(160), nullable=False)
    timing_guidance: Mapped[str] = mapped_column(String(240), default="", nullable=False)


class ScanHistoryRecord(Base):
    """Minimal privacy-preserving metadata for scans and audits (no raw photos)."""

    __tablename__ = "scan_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scan_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    pill_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    confirmed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(32), default="Pending", nullable=False)
    alert_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    medications_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    report_id: Mapped[str | None] = mapped_column(String(64), nullable=True)


class AuditReportRecord(Base):
    """Stored metadata for generated PDF safety reports and audit payloads."""

    __tablename__ = "audit_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    scan_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    risk_level: Mapped[str] = mapped_column(String(32), nullable=False)
    pdf_filename: Mapped[str] = mapped_column(String(160), nullable=False)
    audit_payload_json: Mapped[str] = mapped_column(Text, nullable=False)


# Curated educational polypharmacy reference catalogue (DailyMed / FDA label reference)
SEED_DRUGS: list[dict[str, str | None]] = [
    {
        "drug_id": "DRG-WARF-005",
        "yolo_class_label": "warfarin_5mg",
        "generic_name": "Warfarin Sodium",
        "brand_name": "Coumadin",
        "active_ingredient": "Warfarin",
        "strength": "5 mg",
        "pill_shape": "Round",
        "pill_color": "Peach",
        "imprint": "TARO 5",
        "drug_class": "Vitamin K Antagonist Anticoagulant",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take once daily at the same time each day.",
    },
    {
        "drug_id": "DRG-ASPR-081",
        "yolo_class_label": "aspirin_81mg",
        "generic_name": "Aspirin",
        "brand_name": "Bayer Low Dose",
        "active_ingredient": "Acetylsalicylic Acid",
        "strength": "81 mg",
        "pill_shape": "Round",
        "pill_color": "Yellow",
        "imprint": "81",
        "drug_class": "Antiplatelet / NSAID",
        "identification_reference": "FDA DailyMed OTC Monograph Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take with food or water as directed.",
    },
    {
        "drug_id": "DRG-CLOP-075",
        "yolo_class_label": "clopidogrel_75mg",
        "generic_name": "Clopidogrel Bisulfate",
        "brand_name": "Plavix",
        "active_ingredient": "Clopidogrel",
        "strength": "75 mg",
        "pill_shape": "Round",
        "pill_color": "Pink",
        "imprint": "75",
        "drug_class": "P2Y12 Platelet Inhibitor",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take once daily with or without food.",
    },
    {
        "drug_id": "DRG-LISI-010",
        "yolo_class_label": "lisinopril_10mg",
        "generic_name": "Lisinopril",
        "brand_name": "Prinivil",
        "active_ingredient": "Lisinopril",
        "strength": "10 mg",
        "pill_shape": "Round",
        "pill_color": "Pink",
        "imprint": "LUPIN 10",
        "drug_class": "ACE Inhibitor",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take once daily at a consistent time.",
    },
    {
        "drug_id": "DRG-METF-500",
        "yolo_class_label": "metformin_500mg",
        "generic_name": "Metformin Hydrochloride",
        "brand_name": "Glucophage",
        "active_ingredient": "Metformin",
        "strength": "500 mg",
        "pill_shape": "Oval",
        "pill_color": "White",
        "imprint": "500",
        "drug_class": "Biguanide Antidiabetic",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take with meals to reduce gastrointestinal upset.",
    },
    {
        "drug_id": "DRG-ATOR-020",
        "yolo_class_label": "atorvastatin_20mg",
        "generic_name": "Atorvastatin Calcium",
        "brand_name": "Lipitor",
        "active_ingredient": "Atorvastatin",
        "strength": "20 mg",
        "pill_shape": "Oval",
        "pill_color": "White",
        "imprint": "PD 156",
        "drug_class": "HMG-CoA Reductase Inhibitor (Statin)",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take once daily at any consistent time of day.",
    },
    {
        "drug_id": "DRG-SIMV-020",
        "yolo_class_label": "simvastatin_20mg",
        "generic_name": "Simvastatin",
        "brand_name": "Zocor",
        "active_ingredient": "Simvastatin",
        "strength": "20 mg",
        "pill_shape": "Oval",
        "pill_color": "Tan",
        "imprint": "MSD 740",
        "drug_class": "HMG-CoA Reductase Inhibitor (Statin)",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Typically taken in the evening.",
    },
    {
        "drug_id": "DRG-AMLO-005",
        "yolo_class_label": "amlodipine_5mg",
        "generic_name": "Amlodipine Besylate",
        "brand_name": "Norvasc",
        "active_ingredient": "Amlodipine",
        "strength": "5 mg",
        "pill_shape": "Octagonal",
        "pill_color": "White",
        "imprint": "NORVASC 5",
        "drug_class": "Calcium Channel Blocker",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take once daily.",
    },
    {
        "drug_id": "DRG-OMEP-020",
        "yolo_class_label": "omeprazole_20mg",
        "generic_name": "Omeprazole",
        "brand_name": "Prilosec",
        "active_ingredient": "Omeprazole",
        "strength": "20 mg",
        "pill_shape": "Capsule",
        "pill_color": "Purple/Pink",
        "imprint": "OMEPRAZOLE 20",
        "drug_class": "Proton Pump Inhibitor (PPI)",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take before a meal, typically in the morning.",
    },
    {
        "drug_id": "DRG-IBUP-200",
        "yolo_class_label": "ibuprofen_200mg",
        "generic_name": "Ibuprofen",
        "brand_name": "Advil",
        "active_ingredient": "Ibuprofen",
        "strength": "200 mg",
        "pill_shape": "Round",
        "pill_color": "Brown",
        "imprint": "I-2",
        "drug_class": "NSAID",
        "identification_reference": "FDA DailyMed OTC Monograph Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take with food or milk if stomach upset occurs.",
    },
    {
        "drug_id": "DRG-FURO-040",
        "yolo_class_label": "furosemide_40mg",
        "generic_name": "Furosemide",
        "brand_name": "Lasix",
        "active_ingredient": "Furosemide",
        "strength": "40 mg",
        "pill_shape": "Round",
        "pill_color": "White",
        "imprint": "LASIX 40",
        "drug_class": "Loop Diuretic",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Usually taken in the morning to avoid nighttime urination.",
    },
    {
        "drug_id": "DRG-LEVO-050",
        "yolo_class_label": "levothyroxine_50mcg",
        "generic_name": "Levothyroxine Sodium",
        "brand_name": "Synthroid",
        "active_ingredient": "Levothyroxine",
        "strength": "50 mcg",
        "pill_shape": "Round",
        "pill_color": "White",
        "imprint": "SYNTHROID 50",
        "drug_class": "Thyroid Hormone",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take on an empty stomach 30-60 minutes before breakfast; separate from PPIs/calcium/iron.",
    },
    {
        "drug_id": "DRG-ACET-500",
        "yolo_class_label": "acetaminophen_500mg",
        "generic_name": "Acetaminophen",
        "brand_name": "Tylenol Extra Strength",
        "active_ingredient": "Acetaminophen",
        "strength": "500 mg",
        "pill_shape": "Capsule-shaped",
        "pill_color": "White",
        "imprint": "TYLENOL 500",
        "drug_class": "Analgesic / Antipyretic",
        "identification_reference": "FDA DailyMed OTC Monograph Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Do not combine with other acetaminophen-containing products.",
    },
    {
        "drug_id": "DRG-TYPM-500",
        "yolo_class_label": "acetaminophen_pm_500mg",
        "generic_name": "Acetaminophen / Diphenhydramine",
        "brand_name": "Tylenol PM",
        "active_ingredient": "Acetaminophen",
        "strength": "500 mg / 25 mg",
        "pill_shape": "Caplet",
        "pill_color": "Blue",
        "imprint": "TYLENOL PM",
        "drug_class": "Analgesic / Antihistamine Combination",
        "identification_reference": "FDA DailyMed OTC Monograph Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Bedtime only; contains Acetaminophen (watch duplicate active ingredient).",
    },
    {
        "drug_id": "DRG-DIGX-125",
        "yolo_class_label": "digoxin_125mcg",
        "generic_name": "Digoxin",
        "brand_name": "Lanoxin",
        "active_ingredient": "Digoxin",
        "strength": "0.125 mg",
        "pill_shape": "Round",
        "pill_color": "Yellow",
        "imprint": "LANOXIN Y3B",
        "drug_class": "Cardiac Glycoside",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Narrow therapeutic index; monitor closely with pharmacist/physician.",
    },
    {
        "drug_id": "DRG-AMIO-200",
        "yolo_class_label": "amiodarone_200mg",
        "generic_name": "Amiodarone Hydrochloride",
        "brand_name": "Pacerone",
        "active_ingredient": "Amiodarone",
        "strength": "200 mg",
        "pill_shape": "Round",
        "pill_color": "Pink",
        "imprint": "P 200",
        "drug_class": "Class III Antiarrhythmic",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take consistently with respect to meals.",
    },
    {
        "drug_id": "DRG-METO-050",
        "yolo_class_label": "metoprolol_50mg",
        "generic_name": "Metoprolol Tartrate",
        "brand_name": "Lopressor",
        "active_ingredient": "Metoprolol",
        "strength": "50 mg",
        "pill_shape": "Round",
        "pill_color": "Pink",
        "imprint": "51 51",
        "drug_class": "Beta-1 Selective Blocker",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take with or immediately after meals.",
    },
    {
        "drug_id": "DRG-CIPR-500",
        "yolo_class_label": "Cipro 500",
        "generic_name": "Ciprofloxacin Hydrochloride",
        "brand_name": "Cipro 500",
        "active_ingredient": "Ciprofloxacin",
        "strength": "500 mg",
        "pill_shape": "Oval",
        "pill_color": "White",
        "imprint": "CIPRO 500",
        "drug_class": "Fluoroquinolone Antibiotic",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take with plenty of water; separate by at least 2 hours from calcium, iron, or antacids.",
    },
    {
        "drug_id": "DRG-IBUP-600",
        "yolo_class_label": "Ibuphil 600 mg",
        "generic_name": "Ibuprofen",
        "brand_name": "Ibuphil 600 mg",
        "active_ingredient": "Ibuprofen",
        "strength": "600 mg",
        "pill_shape": "Caplet",
        "pill_color": "White",
        "imprint": "IBUPHIL 600",
        "drug_class": "NSAID",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Take with food or milk to reduce stomach irritation.",
    },
    {
        "drug_id": "DRG-IBCD-400",
        "yolo_class_label": "Ibuphil Cold 400-60",
        "generic_name": "Ibuprofen / Pseudoephedrine",
        "brand_name": "Ibuphil Cold 400-60",
        "active_ingredient": "Ibuprofen / Pseudoephedrine",
        "strength": "400 mg / 60 mg",
        "pill_shape": "Caplet",
        "pill_color": "White",
        "imprint": "IBUPHIL COLD",
        "drug_class": "NSAID / Decongestant Combination",
        "identification_reference": "Reference OTC Combination Monograph",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Contains Ibuprofen (watch duplicate NSAID use) and Pseudoephedrine.",
    },
    {
        "drug_id": "DRG-XYZL-005",
        "yolo_class_label": "Xyzall 5mg",
        "generic_name": "Levocetirizine Dihydrochloride",
        "brand_name": "Xyzal",
        "active_ingredient": "Levocetirizine",
        "strength": "5 mg",
        "pill_shape": "Oval",
        "pill_color": "White",
        "imprint": "Y",
        "drug_class": "Second-Generation Antihistamine",
        "identification_reference": "FDA DailyMed Oral Solid Dosage Reference",
        "database_source": "PillVision Local Reference Catalogue v1.0",
        "timing_guidance": "Typically taken once daily in the evening.",
    },
]


class DatabaseManager:
    """Manages SQLite engine, schema creation, and session lifecycle."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(
            f"sqlite:///{self.database_path}",
            connect_args={"check_same_thread": False},
            future=True,
        )
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    def initialize(self, seed_if_empty: bool = True) -> None:
        """Create tables if missing and insert any missing reference catalogue records."""
        Base.metadata.create_all(bind=self.engine)
        if not seed_if_empty:
            return
        with self.SessionLocal() as session:
            existing_ids = set(session.scalars(select(DrugRecord.drug_id)).all())
            added = False
            for entry in SEED_DRUGS:
                if entry["drug_id"] not in existing_ids:
                    session.add(DrugRecord(**entry))
                    added = True
            if added:
                session.commit()

    def get_session(self) -> Iterator[Session]:
        """Yield a database session and ensure closure."""
        session = self.SessionLocal()
        try:
            yield session
        finally:
            session.close()


def serialize_json(data: object) -> str:
    """Serialize structured audit metadata safely for SQLite storage."""
    return json.dumps(data, ensure_ascii=False, default=str)
