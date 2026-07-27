"""
Report Generator backend.

Builds a professional strategy report (Executive Summary, Methodology,
Opportunity Rankings, Charts, Trade-offs, Recommendations, Appendix,
References) in Word, PowerPoint, and PDF, straight from the final
CopilotState produced by agents.pipeline.run_pipeline().
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# --------------------------------------------------------------------- WORD
def build_docx_report(state: Dict[str, Any]) -> Path:
    from docx import Document
    from docx.shared import Pt, Inches

    doc = Document()
    doc.add_heading("Cipla Strategy Copilot — Cardiac Opportunity Report", level=0)
    doc.add_paragraph(f"Strategy mode: {state.get('strategy_name')}   |   Generated: {datetime.now().strftime('%d %b %Y %H:%M')}")

    strategy_out = state["agent_outputs"].get("gemini_strategy", {})

    doc.add_heading("Executive Summary", level=1)
    doc.add_paragraph(strategy_out.get("executive_summary", ""))

    doc.add_heading("Methodology", level=1)
    doc.add_paragraph(
        "Opportunity spaces (Cardiac sub-segments) are scored on five normalized 0-100 "
        "metrics — Growth Potential, Right to Win, Market Attractiveness, Competition, "
        "and Risk — combined using the active strategy's weights. Market metrics are "
        "grounded in internal MAT/QTY/pricing data; Disease, Innovation, Pricing, Policy "
        "and Macro signals are grounded in the Knowledge Base (RAG over uploaded resources) "
        "and synthesized by the Gemini Strategy Agent."
    )

    doc.add_heading("Opportunity Rankings", level=1)
    scored: pd.DataFrame = state["scored_table"]
    top10 = scored.head(10)
    table = doc.add_table(rows=1, cols=6)
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    headers = ["Opportunity Space", "Opportunity Score", "Growth", "Right to Win", "Market Attract.", "Confidence"]
    for i, h in enumerate(headers):
        hdr[i].text = h
    for _, row in top10.iterrows():
        cells = table.add_row().cells
        cells[0].text = str(row["Opportunity Space"])
        cells[1].text = f"{row['Opportunity Score']:.0f}"
        cells[2].text = f"{row['Growth Potential']:.0f}"
        cells[3].text = f"{row['Right to Win']:.0f}"
        cells[4].text = f"{row['Market Attractiveness']:.0f}"
        cells[5].text = f"{row['Confidence Score']:.0f}"

    doc.add_heading("Trade-offs", level=1)
    for t in state["agent_outputs"].get("opportunity_scoring", {}).get("trade_offs", []):
        doc.add_paragraph(f"{t['Opportunity Space']}: {'; '.join(t['trade_offs'])}", style="List Bullet")

    doc.add_heading("Recommendations", level=1)
    for r in strategy_out.get("investment_recommendations", []):
        doc.add_paragraph(r, style="List Bullet")

    doc.add_heading("Risk Analysis", level=1)
    for r in strategy_out.get("risk_analysis", []):
        doc.add_paragraph(r, style="List Bullet")

    doc.add_heading("Appendix: Full Ranked Table", level=1)
    doc.add_paragraph(f"{len(scored)} opportunity spaces scored in total. See attached data export for the complete table.")

    doc.add_heading("References", level=1)
    doc.add_paragraph("Internal: Cipla Cardiac MAT dataset (Ascend Season 4 case study).")
    doc.add_paragraph("External: sources listed per resource in Resource Manager (see source traceability log).")

    out_path = REPORTS_DIR / f"cipla_strategy_report_{_timestamp()}.docx"
    doc.save(out_path)
    return out_path


# ---------------------------------------------------------------------- PPTX
def build_pptx_report(state: Dict[str, Any]) -> Path:
    from pptx import Presentation
    from pptx.util import Inches, Pt

    prs = Presentation()
    strategy_out = state["agent_outputs"].get("gemini_strategy", {})
    scored: pd.DataFrame = state["scored_table"]

    # Title slide
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Cipla Strategy Copilot"
    slide.placeholders[1].text = f"Cardiac Opportunity Prioritization — {state.get('strategy_name')}"

    # Executive summary
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Executive Summary"
    slide.placeholders[1].text = strategy_out.get("executive_summary", "")

    # Top opportunities
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Top Opportunities"
    body = slide.placeholders[1].text_frame
    body.clear()
    top_opps = strategy_out.get("top_opportunities", [])
    for i, line in enumerate(top_opps[:6]):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = line
        p.level = 0

    # Rankings table
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Opportunity Rankings"
    top5 = scored.head(5)
    rows, cols = len(top5) + 1, 4
    table_shape = slide.shapes.add_table(rows, cols, Inches(0.5), Inches(1.5), Inches(9), Inches(3))
    table = table_shape.table
    for i, h in enumerate(["Opportunity Space", "Score", "Growth", "Right to Win"]):
        table.cell(0, i).text = h
    for r, (_, row) in enumerate(top5.iterrows(), start=1):
        table.cell(r, 0).text = str(row["Opportunity Space"])
        table.cell(r, 1).text = f"{row['Opportunity Score']:.0f}"
        table.cell(r, 2).text = f"{row['Growth Potential']:.0f}"
        table.cell(r, 3).text = f"{row['Right to Win']:.0f}"

    # Strategic implications
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Strategic Implications"
    body = slide.placeholders[1].text_frame
    body.clear()
    implications = strategy_out.get("strategic_implications", [])
    for i, line in enumerate(implications[:6]):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = line

    out_path = REPORTS_DIR / f"cipla_strategy_deck_{_timestamp()}.pptx"
    prs.save(out_path)
    return out_path


# ----------------------------------------------------------------------- PDF
def build_pdf_report(state: Dict[str, Any]) -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib import colors

    out_path = REPORTS_DIR / f"cipla_strategy_report_{_timestamp()}.pdf"
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(out_path), pagesize=A4)
    strategy_out = state["agent_outputs"].get("gemini_strategy", {})
    scored: pd.DataFrame = state["scored_table"]

    story = [
        Paragraph("Cipla Strategy Copilot — Cardiac Opportunity Report", styles["Title"]),
        Paragraph(f"Strategy mode: {state.get('strategy_name')}", styles["Normal"]),
        Spacer(1, 12),
        Paragraph("Executive Summary", styles["Heading1"]),
        Paragraph(strategy_out.get("executive_summary", ""), styles["Normal"]),
        Spacer(1, 12),
        Paragraph("Opportunity Rankings (Top 10)", styles["Heading1"]),
    ]

    top10 = scored.head(10)
    data = [["Opportunity Space", "Score", "Growth", "RTW", "Attractiveness", "Confidence"]]
    for _, row in top10.iterrows():
        data.append([
            str(row["Opportunity Space"]), f"{row['Opportunity Score']:.0f}", f"{row['Growth Potential']:.0f}",
            f"{row['Right to Win']:.0f}", f"{row['Market Attractiveness']:.0f}", f"{row['Confidence Score']:.0f}",
        ])
    tbl = Table(data, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#003D7C")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Recommendations", styles["Heading1"]))
    for r in strategy_out.get("investment_recommendations", []):
        story.append(Paragraph(f"• {r}", styles["Normal"]))

    story.append(Paragraph("Risk Analysis", styles["Heading1"]))
    for r in strategy_out.get("risk_analysis", []):
        story.append(Paragraph(f"• {r}", styles["Normal"]))

    story.append(Paragraph("References", styles["Heading1"]))
    story.append(Paragraph("Internal: Cipla Cardiac MAT dataset (Ascend Season 4 case study). External: see Resource Manager source log.", styles["Normal"]))

    doc.build(story)
    return out_path
