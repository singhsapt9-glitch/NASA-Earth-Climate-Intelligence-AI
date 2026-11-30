"""Downloadable English PDF research summary (Punjabi is shown in-app)."""
from __future__ import annotations

from io import BytesIO

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, KeepTogether
)


def create_pdf_report(
    annual: pd.DataFrame,
    metrics: pd.DataFrame | None = None,
    forecast: pd.DataFrame | None = None,
    selected_model: str | None = None,
    source_label: str = "NASA GISTEMP v4",
) -> bytes:
    """Build an English PDF; built-in PDF fonts do not reliably render Gurmukhi."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Earth Climate Intelligence AI - Research Summary",
        author="Educational research dashboard",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="SmallNote", parent=styles["BodyText"], fontSize=8,
        leading=11, textColor=colors.HexColor("#586174")
    ))
    styles.add(ParagraphStyle(
        name="CenterTitle", parent=styles["Title"], alignment=TA_CENTER,
        textColor=colors.HexColor("#123B5D"), spaceAfter=8
    ))

    story = [
        Paragraph("NASA Earth Climate Intelligence AI", styles["CenterTitle"]),
        Paragraph("Experimental annual global temperature-anomaly analysis", styles["Heading2"]),
        Spacer(1, 4 * mm),
        Paragraph(f"Data source: {source_label}", styles["BodyText"]),
        Paragraph(
            f"Coverage: {int(annual['year'].min())}–{int(annual['year'].max())} "
            f"({len(annual)} complete annual observations)",
            styles["BodyText"],
        ),
        Paragraph(
            "Values are temperature anomalies in degrees Celsius relative to "
            "the dataset's 1951–1980 reference period. They are not absolute "
            "global mean temperatures.",
            styles["BodyText"],
        ),
        Spacer(1, 5 * mm),
        Paragraph("Latest complete annual observation", styles["Heading2"]),
    ]

    latest = annual.iloc[-1]
    story.append(Paragraph(
        f"{int(latest['year'])}: {float(latest['anomaly']):+.3f} °C anomaly",
        styles["BodyText"],
    ))

    if metrics is not None and not metrics.empty:
        story.extend([Spacer(1, 5 * mm), Paragraph("Walk-forward model evaluation", styles["Heading2"])])
        table_data = [["Model", "MAE (°C)", "RMSE (°C)", "Bias (°C)"]]
        for _, row in metrics.iterrows():
            table_data.append([
                str(row["Model"]),
                f"{float(row['MAE']):.3f}",
                f"{float(row['RMSE']):.3f}",
                f"{float(row['Bias']):+.3f}",
            ])
        table = Table(table_data, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123B5D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CAD3DF")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(table)

    if forecast is not None and not forecast.empty:
        story.extend([Spacer(1, 5 * mm), Paragraph("Experimental forecast", styles["Heading2"])])
        if selected_model and selected_model in forecast.columns:
            rows = [["Year", "Selected model", "Anomaly (°C)"]]
            for _, row in forecast.iterrows():
                rows.append([str(int(row["year"])), selected_model, f"{float(row[selected_model]):+.3f}"])
            table = Table(rows, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123B5D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CAD3DF")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]))
            story.append(table)

    story.extend([
        Spacer(1, 7 * mm),
        Paragraph("Important limitations", styles["Heading2"]),
        Paragraph(
            "This dashboard is an educational statistical research tool. "
            "Its forecasts extrapolate historical annual anomalies and do not "
            "include a full climate-system model, greenhouse-gas emissions "
            "scenarios, ocean heat content, aerosols, volcanic forcing, solar "
            "variability or all relevant modes of climate variability. "
            "The illustrative forecast band is not a calibrated confidence "
            "interval. This report is not an official NASA forecast and NASA "
            "does not endorse this application.",
            styles["BodyText"],
        ),
        Spacer(1, 4 * mm),
        Paragraph(
            "Source: NASA GISS Surface Temperature Analysis (GISTEMP v4), "
            "global Land-Ocean Temperature Index monthly anomalies. "
            "Reference period: 1951–1980. Accessed when the app fetched the data.",
            styles["SmallNote"],
        ),
    ])
    doc.build(story)
    return buffer.getvalue()
