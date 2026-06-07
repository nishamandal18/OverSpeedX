from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

from database.db_manager import create_report, get_all_violations, get_all_notices

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
except Exception:  # pragma: no cover
    colors = None
    A4 = None
    getSampleStyleSheet = None
    Paragraph = SimpleDocTemplate = Spacer = Table = TableStyle = None

BASE_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def _ensure_reportlab() -> None:
    if SimpleDocTemplate is None:
        raise RuntimeError("reportlab is not installed. Please run: pip install reportlab")


def generate_pdf_report(generated_by: int, from_date: Optional[str] = None, to_date: Optional[str] = None, camera_id: Optional[int] = None) -> str:
    _ensure_reportlab()
    out = REPORT_DIR / f"violations_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    violations = get_all_violations(limit=1000, camera_id=camera_id)
    if from_date:
        violations = [v for v in violations if str(v["violation_time"])[:10] >= from_date]
    if to_date:
        violations = [v for v in violations if str(v["violation_time"])[:10] <= to_date]
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(out), pagesize=A4)
    story: List = [Paragraph("OverSpeedX Violation Report", styles["Title"]), Spacer(1, 12)]
    story.append(Paragraph(f"Generated: {datetime.now().isoformat(sep=' ', timespec='seconds')}", styles["Normal"]))
    story.append(Paragraph(f"Rows: {len(violations)}", styles["Normal"]))
    if from_date or to_date:
        story.append(Paragraph(f"Range: {from_date or '-'} to {to_date or '-'}", styles["Normal"]))
    story.append(Spacer(1, 12))
    data = [["Violation ID", "Time", "Vehicle", "Plate", "Speed", "Limit", "Severity", "Location"]]
    for row in violations[:200]:
        data.append([
            row.get("violation_id"),
            str(row.get("violation_time", ""))[:19],
            row.get("vehicle_type", ""),
            row.get("plate_text") or row.get("plate_number") or "-",
            row.get("speed_value"),
            row.get("speed_limit"),
            row.get("severity_level"),
            row.get("location"),
        ])
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#f8fafc")]),
    ]))
    story.append(table)
    doc.build(story)
    create_report(generated_by=generated_by, report_type="custom", file_path=str(out), from_date=from_date, to_date=to_date, violation_ids=[row["violation_id"] for row in violations])
    return str(out)


def generate_challan_pdf(notice: dict) -> str:
    _ensure_reportlab()
    out = REPORT_DIR / f"challan_notice_{notice['notice_id']}.pdf"
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(out), pagesize=A4)
    story: List = [Paragraph("OverSpeedX Digital E-Challan", styles["Title"]), Spacer(1, 14)]
    fields = [
        ("Notice ID", notice.get("notice_id")),
        ("Issued At", notice.get("issued_at")),
        ("Registration", notice.get("registration") or ("Registered" if notice.get("owner_id") else "Unregistered")),
        ("Owner", notice.get("owner_name") or "—"),
        ("Owner Email", notice.get("owner_email") or "—"),
        ("Plate", notice.get("plate_number")),
        ("Vehicle Type", notice.get("vehicle_type")),
        ("Violation Time", notice.get("violation_time")),
        ("Location", notice.get("location")),
        ("Measured Speed", f"{notice.get('speed_value')} km/h"),
        ("Speed Limit", f"{notice.get('speed_limit')} km/h"),
        ("Offence Tier", str(notice.get("offense_tier", "first")).title()),
        ("Action Taken", str(notice.get("action_taken", "warning_fine")).replace("_", " ").title()),
        ("Licence Suspension", f"{notice.get('suspension_months', 0)} month(s)" if notice.get("suspension_months") else "—"),
        ("Base Fine", f"Rs. {float(notice.get('base_amount') or notice.get('amount') or 0):.2f}"),
        ("Late Fee", f"Rs. {float(notice.get('late_fee') or 0):.2f}"),
        ("Total Amount", f"Rs. {float(notice.get('amount') or 0) + float(notice.get('late_fee') or 0):.2f}"),
        ("Due Date", notice.get("due_date")),
        ("Payment Status", notice.get("payment_status")),
        ("Payment Method", notice.get("payment_method") or "—"),
        ("Notes", notice.get("notes") or "-"),
    ]
    data = [["Field", "Value"]] + [[k, str(v)] for k, v in fields]
    table = Table(data, colWidths=[140, 340])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111827")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.append(table)
    doc.build(story)
    return str(out)
