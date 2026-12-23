"""One-page PDF of a symptom check or an explained report, in English, Urdu or Roman Urdu."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Sequence

from fpdf import FPDF

FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
_URDU = re.compile(r"[\u0600-\u06FF]")
Section = tuple[str, Sequence[str]]  # heading, lines


class _Document(FPDF):
    def __init__(self) -> None:
        super().__init__(format="A4")
        self.set_auto_page_break(True, margin=18)
        self.add_font("Latin", fname=str(FONTS / "NotoSans.ttf"))
        self.add_font("Urdu", fname=str(FONTS / "NotoNaskhArabic.ttf"))
        self.set_fallback_fonts(["Urdu", "Latin"], exact_match=False)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Latin", size=8)
        self.set_text_color(110)
        self.cell(0, 6, f"General health information, not a diagnosis.  Page {self.page_no()}/{{nb}}", align="C")

    def write_line(self, text: str, size: float, color: tuple[int, int, int] = (25, 35, 30), bullet: bool = False) -> None:
        rtl = bool(_URDU.search(text))
        self.set_font("Urdu" if rtl else "Latin", size=size)
        self.set_text_shaping(True, direction="rtl" if rtl else "ltr")
        self.set_text_color(*color)
        self.multi_cell(0, size * (0.62 if rtl else 0.5), f"• {text}" if bullet else text,
                        align="R" if rtl else "L", new_x="LMARGIN", new_y="NEXT")


def build_pdf(title: str, sections: Sequence[Section], today: date | None = None, compact: bool = False) -> bytes:
    """compact: smaller letters, down to 8 points, when that puts everything on one page."""
    for scale in (1.0, 0.9, 0.82, 0.76) if compact else (1.0,):
        pdf = _layout(title, sections, today, scale)
        if pdf.page_no() == 1:
            break
    return bytes(pdf.output())


def _layout(title: str, sections: Sequence[Section], today: date | None, scale: float) -> _Document:
    pdf = _Document()
    pdf.set_title(title)
    pdf.add_page()
    pdf.write_line(title, 18, (14, 90, 107))
    pdf.write_line((today or date.today()).strftime("%d %B %Y"), 9, (110, 110, 110))
    pdf.ln(3)
    for heading, lines in sections:
        lines = [line.strip() for line in lines if line and line.strip()]
        if not lines:
            continue
        if pdf.get_y() > 255:  # keep a heading with its first line
            pdf.add_page()
        pdf.write_line(heading, 12.5 * scale, (14, 90, 107))
        for line in lines:
            pdf.write_line(line, 10.5 * scale, bullet=len(lines) > 1)
        pdf.ln(3 * scale)
    return pdf
