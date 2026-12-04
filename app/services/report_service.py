"""PDF safety report generation service using ReportLab."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.models.schemas import AuditResponse, ConfirmedMedicationInput


class ReportService:
    """Generates structured, printable caregiver PDF medication safety reports."""

    def __init__(self, reports_dir: Path) -> None:
        self.reports_dir = reports_dir
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate_pdf_report(
        self,
        *,
        report_id: str,
        audit: AuditResponse,
        submitted_inputs: list[ConfirmedMedicationInput],
        detected_pill_count: int,
    ) -> Path:
        """Render a complete safety audit PDF and return its file path."""
        pdf_path = self.reports_dir / f"{report_id}.pdf"
        doc = SimpleDocTemplate(
            str(pdf_path),
            pagesize=LETTER,
            rightMargin=0.65 * inch,
            leftMargin=0.65 * inch,
            topMargin=0.65 * inch,
            bottomMargin=0.65 * inch,
            title=f"PillVision AI Safety Report ({report_id})",
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "PVTitle",
            parent=styles["Heading1"],
            fontSize=18,
            textColor=colors.HexColor("#0f2942"),
            spaceAfter=6,
        )
        h2_style = ParagraphStyle(
            "PVH2",
            parent=styles["Heading2"],
            fontSize=12,
            textColor=colors.HexColor("#1d6fa5"),
            spaceBefore=12,
            spaceAfter=4,
        )
        body_style = ParagraphStyle(
            "PVBody",
            parent=styles["BodyText"],
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#1b2a38"),
        )
        disclaimer_style = ParagraphStyle(
            "PVDisclaimer",
            parent=styles["BodyText"],
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#5b6f82"),
        )

        story: list[object] = []
        story.append(Paragraph("PillVision AI — Medication Safety Audit Report", title_style))
        story.append(
            Paragraph(
                escape(
                    f"Report ID: {report_id} | Scan ID: {audit.scan_id} | "
                    f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}"
                ),
                body_style,
            )
        )
        story.append(
            Paragraph(
                escape(
                    f"Detected Pill Instances: {detected_pill_count} | "
                    f"Confirmed Medications: {len(audit.confirmed_medications) - audit.unconfirmed_count} | "
                    f"Unconfirmed Entries: {audit.unconfirmed_count} | "
                    f"Overall Safety Status: {audit.overall_risk}"
                ),
                body_style,
            )
        )
        story.append(Spacer(1, 10))

        # Section 1: Medication List (distinguishing model predictions vs caregiver confirmations)
        story.append(Paragraph("1. Reviewed Medications (Model Prediction vs. Caregiver Confirmation)", h2_style))
        med_by_id = {m.drug_id: m for m in audit.confirmed_medications}
        table_rows = [
            ["Medication & Strength", "Active Ingredient", "Model Prediction / Conf.", "Caregiver Status", "Schedule"]
        ]
        for sub in submitted_inputs:
            med = med_by_id.get(sub.drug_id)
            med_label = f"{med.generic_name} ({med.strength})" if med else sub.drug_id
            ing_label = med.active_ingredient if med else "Unknown record"
            pred_label = sub.predicted_class or "Manual Entry"
            if sub.confidence is not None:
                pred_label += f" ({sub.confidence:.0%})"
            conf_label = "Confirmed" if sub.caregiver_confirmed else "UNCONFIRMED"
            sched_label = sub.schedule_time or sub.schedule_slot
            table_rows.append(
                [
                    Paragraph(escape(med_label), body_style),
                    Paragraph(escape(ing_label), body_style),
                    Paragraph(escape(pred_label), body_style),
                    Paragraph(escape(conf_label), body_style),
                    Paragraph(escape(sched_label), body_style),
                ]
            )

        med_table = Table(table_rows, colWidths=[1.65 * inch, 1.3 * inch, 1.4 * inch, 1.15 * inch, 1.0 * inch])
        med_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf2fb")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0f2942")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd8e6")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(med_table)

        # Section 2: Uncertain / Missing Information Warnings
        story.append(Paragraph("2. Uncertain Identification & Missing Information Warnings", h2_style))
        if audit.missing_info_findings:
            for item in audit.missing_info_findings:
                story.append(
                    Paragraph(
                        escape(f"• [{item.severity}] {item.subject}: {item.message}"),
                        body_style,
                    )
                )
        else:
            story.append(Paragraph("No missing information or low-confidence warnings flagged.", body_style))

        # Section 3: Database-Verified Interaction Findings
        story.append(Paragraph("3. Database-Verified Drug Interaction Findings", h2_style))
        if audit.interaction_findings:
            for finding in audit.interaction_findings:
                story.append(
                    Paragraph(
                        escape(
                            f"• [{finding.severity}] {finding.drug_a} + {finding.drug_b}: "
                            f"{finding.description} Action: {finding.recommended_action} "
                            f"(Source: {finding.evidence_source})"
                        ),
                        body_style,
                    )
                )
        else:
            story.append(Paragraph("Fewer than two valid medications; no pairwise interactions evaluated.", body_style))

        # Section 4: Duplicate Medication Findings
        story.append(Paragraph("4. Duplicate Medication & Active Ingredient Findings", h2_style))
        if audit.duplicate_findings:
            for dup in audit.duplicate_findings:
                story.append(
                    Paragraph(
                        escape(f"• [{dup.severity}] {dup.message} {dup.recommended_action}"),
                        body_style,
                    )
                )
        else:
            story.append(Paragraph("No duplicate medications or duplicate active ingredients detected.", body_style))

        # Section 5: Schedule Findings
        story.append(Paragraph("5. Schedule-Related Findings", h2_style))
        if audit.schedule_findings:
            for sched in audit.schedule_findings:
                story.append(
                    Paragraph(escape(f"• [{sched.severity}] {sched.message}"), body_style)
                )
        else:
            story.append(Paragraph("No timing conflicts identified from supplied schedules.", body_style))

        # Section 6: Caregiver Explanation (AI vs Deterministic)
        source_label = (
            f"Local SLM ({audit.slm_explanation.model_used})"
            if audit.slm_explanation.status == "ollama_verified"
            else "Deterministic Rule-Based Summary"
        )
        story.append(Paragraph(f"6. Caregiver Explanation ({source_label})", h2_style))
        story.append(Paragraph(escape(audit.slm_explanation.explanation.summary), body_style))

        # Section 7: Safety Checklist
        story.append(Paragraph("7. Caregiver Safety Checklist", h2_style))
        for step in audit.safety_checklist:
            story.append(Paragraph(escape(f"☐ {step}"), body_style))

        # Section 8: Data-Source References & Disclaimer
        story.append(Paragraph("8. Data-Source References", h2_style))
        for ref in audit.evidence_references:
            story.append(Paragraph(escape(f"• {ref}"), body_style))

        story.append(Spacer(1, 10))
        story.append(Paragraph("9. Medical Disclaimer", h2_style))
        story.append(Paragraph(escape(audit.disclaimer), disclaimer_style))

        doc.build(story)
        return pdf_path
