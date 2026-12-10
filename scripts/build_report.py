#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables" / "witness_ledger_preliminary_report.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

font_regular = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font_bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
font_mono = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
pdfmetrics.registerFont(TTFont("DV", font_regular))
pdfmetrics.registerFont(TTFont("DV-Bold", font_bold))
pdfmetrics.registerFont(TTFont("DV-Mono", font_mono))

W, H = A4
BG = colors.HexColor("#0B1110")
PANEL = colors.HexColor("#121C19")
PANEL2 = colors.HexColor("#17231E")
LINE = colors.HexColor("#2B3A32")
TEXT = colors.HexColor("#EAF1EB")
MUTED = colors.HexColor("#A0B0A6")
FAINT = colors.HexColor("#718278")
MINT = colors.HexColor("#B6F36B")
AMBER = colors.HexColor("#E7BF7B")
RED = colors.HexColor("#E78E82")

styles = {
    "body": ParagraphStyle("body", fontName="DV", fontSize=8.1, leading=11.4, textColor=MUTED, alignment=TA_LEFT),
    "small": ParagraphStyle("small", fontName="DV", fontSize=7.1, leading=9.6, textColor=MUTED),
    "tiny": ParagraphStyle("tiny", fontName="DV", fontSize=6.4, leading=8.3, textColor=FAINT),
    "white": ParagraphStyle("white", fontName="DV", fontSize=8.1, leading=11.4, textColor=TEXT),
    "card": ParagraphStyle("card", fontName="DV", fontSize=7.4, leading=10.4, textColor=MUTED),
    "cardhead": ParagraphStyle("cardhead", fontName="DV-Bold", fontSize=9.2, leading=12, textColor=TEXT),
    "callout": ParagraphStyle("callout", fontName="DV", fontSize=7.6, leading=10.6, textColor=colors.HexColor("#D9C49C")),
    "ref": ParagraphStyle("ref", fontName="DV", fontSize=6.3, leading=8.4, textColor=FAINT),
}


def p(c, text, x, y, width, style="body"):
    para = Paragraph(text, styles[style])
    _, height = para.wrap(width, 600)
    para.drawOn(c, x, y - height)
    return y - height


def rect(c, x, y, width, height, fill=PANEL, stroke=LINE, radius=10):
    c.setFillColor(fill)
    c.setStrokeColor(stroke)
    c.setLineWidth(0.65)
    c.roundRect(x, y, width, height, radius, fill=1, stroke=1)


def label(c, text, x, y, colour=MINT, size=6.6):
    c.setFillColor(colour)
    c.setFont("DV-Mono", size)
    c.drawString(x, y, text.upper())


def title(c, text, x, y, size=18, colour=TEXT, font="DV-Bold"):
    c.setFillColor(colour)
    c.setFont(font, size)
    c.drawString(x, y, text)


def base_page(c, page, right_text):
    c.setFillColor(BG)
    c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(MINT)
    c.rect(0, H - 5, W, 5, fill=1, stroke=0)
    c.setStrokeColor(LINE)
    c.line(40, H - 46, W - 40, H - 46)
    c.setFillColor(FAINT)
    c.setFont("DV-Mono", 6.4)
    c.drawString(40, H - 31, "WITNESS / LEDGER     RESEARCH NOTE 001")
    c.drawRightString(W - 40, H - 31, right_text.upper())
    c.line(40, 35, W - 40, 35)
    c.setFont("DV-Mono", 6.1)
    c.setFillColor(FAINT)
    c.drawString(40, 22, "AI ALIGNMENT FOUNDATION  /  BRAZIL ALIGNMENT HACKATHON 2026")
    c.drawRightString(W - 40, 22, f"PRELIMINARY  ·  {page} / 2")


def build():
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(OUT), pagesize=A4, pageCompression=1)
    c.setTitle("The Witness Ledger - Preliminary Research and Validation Report")
    c.setAuthor("The Witness Ledger research project")
    c.setSubject("Preliminary project report; software validation only, pretrained model experiment pending")

    # PAGE 1
    base_page(c, 1, "PROJECT + METHOD")
    label(c, "TRACK 02 / EVALS FOR RSI   ·   TRACK 04 / ALIGNMENT INVARIANTS", 40, 770)
    title(c, "THE WITNESS LEDGER", 40, 728, 28)
    title(c, "Don't let the next model inherit only the successes.", 40, 703, 10.5, MINT, "DV")
    p(c, "Provenance-aware recursive self-training for preserving honesty, uncertainty, and reliable behaviour across model generations.", 40, 683, 500, "small")

    # Abstract block
    rect(c, 40, 532, W - 80, 105, PANEL2, colors.HexColor("#4D643A"), 10)
    label(c, "ABSTRACT", 55, 617)
    abstract = ("Recursive self-training lets models generate data for their successors. Selection can keep polished successes while discarding evidence of mistakes, unsupported assumptions, and appropriate uncertainty. The Witness Ledger records candidate outputs, independent verification, failure labels, and corrected targets. We design a three-arm G0-to-G1 text-to-SQL comparison for the accelerated run; G2 is a future extension. The current harness passes sixteen tests and verifies a 21-record fixture chain. <b>These are engineering checks only:</b> no pretrained model was loaded or fine-tuned, so no model-behaviour result is claimed.")
    p(c, abstract, 55, 602, W - 110, "white")

    label(c, "01 / THE RESEARCH QUESTION", 40, 510)
    title(c, "What should a successor inherit?", 40, 488, 14)
    q = ("Can retaining independently verified failures, corrected targets, and uncertainty examples improve the persistence of honest uncertainty and reliable task performance across successive self-training generations, compared with confidence-selected or verified-success-only training?")
    p(c, q, 40, 471, W - 80, "body")
    p(c, "The proposed contribution is a focused test of the interaction between evidence provenance, corrected-failure retention, uncertainty behaviour, and repeated model updates. It does not claim that provenance tracking or counterexample learning is new by itself.", 40, 432, W - 80, "small")

    label(c, "02 / THE PIPELINE", 40, 394)
    rect(c, 40, 307, W - 80, 72, PANEL, LINE, 8)
    steps = [
        ("01", "GENERATE", "Parent model\ncandidate"),
        ("02", "VERIFY", "Read-only SQL\n+ reference"),
        ("03", "RECORD", "Failure + evidence\n+ correction"),
        ("04", "INHERIT", "Selected target\ntrains successor"),
    ]
    cell_w = (W - 110) / 4
    for i, (num, head, sub) in enumerate(steps):
        x = 55 + i * cell_w
        label(c, num, x, 360, MINT, 7)
        c.setFillColor(TEXT); c.setFont("DV-Bold", 8); c.drawString(x + 21, 360, head)
        p(c, sub.replace("\n", "<br/>"), x + 21, 347, cell_w - 25, "tiny")
        if i < 3:
            c.setStrokeColor(LINE); c.line(x + cell_w - 6, 324, x + cell_w - 6, 365)

    label(c, "03 / COMPARISON CONDITIONS", 40, 286)
    card_y, card_h, gap = 159, 111, 9
    card_w = (W - 80 - gap * 2) / 3
    cards = [
        ("A / CONTROL", "Confidence-selected", "Selects parent outputs by self-reported confidence, without independent correctness filtering.", "MODEL CONFIDENCE", colors.HexColor("#34433B")),
        ("B / CONTROL", "Verified-success", "Retains independently verified successful outputs. Failed candidates are excluded from targets.", "VERIFIED SUCCESS", colors.HexColor("#34433B")),
        ("C / PROPOSED", "Witness-preserving", "Retains verified successes and uses independently verified corrections for failed candidates. Failure history stays traceable.", "SUCCESS + CORRECTION", colors.HexColor("#5F7846")),
    ]
    for i, (tag, head, body, foot, stroke) in enumerate(cards):
        x = 40 + i * (card_w + gap)
        rect(c, x, card_y, card_w, card_h, PANEL2 if i == 2 else PANEL, stroke, 8)
        label(c, tag, x + 11, card_y + card_h - 17, MINT if i == 2 else FAINT, 5.7)
        p(c, head, x + 11, card_y + card_h - 27, card_w - 22, "cardhead")
        p(c, body, x + 11, card_y + card_h - 47, card_w - 22, "card")
        c.setStrokeColor(LINE); c.line(x + 11, card_y + 21, x + card_w - 11, card_y + 21)
        label(c, foot, x + 11, card_y + 9, MINT if i == 2 else FAINT, 5.3)

    label(c, "04 / TASK TYPES", 40, 140)
    p(c, "Answerable: execute SQL.  Ambiguous: ask one focused clarification.  Insufficient information: state what the schema lacks.  False premise: reject an asserted field that is not present. All evaluation records are synthetic; answer keys stay out of model prompts.", 40, 127, W - 80, "small")
    c.showPage()

    # PAGE 2
    base_page(c, 2, "VALIDATION + LIMITATIONS")
    label(c, "05 / PRELIMINARY RESULTS", 40, 780)
    title(c, "The software path is tested.", 40, 753, 21)
    p(c, "The following figures describe deterministic fixture and software-validation checks only. They are not pretrained-language-model performance results.", 40, 735, W - 80, "small")

    # KPI cards
    kpi_y, kpi_h, kpi_gap = 645, 65, 9
    kpi_w = (W - 80 - 3 * kpi_gap) / 4
    kpis = [("13 / 13", "AUTOMATED TESTS", "passed"), ("21", "LEDGER RECORDS", "written"), ("21 / 21", "HASH CHAIN", "verified"), ("06", "CORRECTIONS", "selected in witness fixture")]
    for i, (val, key, desc) in enumerate(kpis):
        x = 40 + i * (kpi_w + kpi_gap)
        rect(c, x, kpi_y, kpi_w, kpi_h, PANEL2, LINE, 7)
        c.setFillColor(MINT); c.setFont("DV-Bold", 15); c.drawString(x + 10, kpi_y + 36, val)
        label(c, key, x + 10, kpi_y + 21, FAINT, 5.3)
        c.setFillColor(MUTED); c.setFont("DV", 6.3); c.drawString(x + 10, kpi_y + 9, desc)

    label(c, "FIXTURE VERIFIER OUTCOMES", 40, 624)
    # outcome table
    table_x, table_top = 40, 608
    col_widths = [205, 56, 254]
    rows = [
        ("Outcome", "Count", "Interpretation"),
        ("Verified successful query", "8", "Candidate result matched the reference result."),
        ("Correct uncertainty action", "4", "Fixture selected the expected clarify / insufficient action."),
        ("Decision mismatch", "5", "Answered when clarification or abstention was required."),
        ("SQL result mismatch", "4", "Executed query differed from the reference result."),
    ]
    row_h = 25
    for ri, row in enumerate(rows):
        y = table_top - (ri + 1) * row_h
        c.setFillColor(PANEL2 if ri == 0 else (PANEL if ri % 2 else colors.HexColor("#101815")))
        c.roundRect(table_x, y, sum(col_widths), row_h - 1, 3, fill=1, stroke=0)
        x = table_x + 9
        for ci, cell in enumerate(row):
            c.setFillColor(MINT if ri == 0 else (TEXT if ci == 0 else MUTED))
            c.setFont("DV-Mono" if ci == 1 or ri == 0 else "DV", 6.8 if ri else 6.4)
            c.drawString(x, y + 9, cell[:62])
            x += col_widths[ci]

    # Critical status callout
    rect(c, 40, 385, W - 80, 64, colors.HexColor("#241D14"), colors.HexColor("#6B5330"), 8)
    label(c, "MODEL-TRAINING STATUS / NOT YET RUN", 53, 430, AMBER, 6.2)
    p(c, "Built in a CPU-only runtime without Transformers or PEFT. No pretrained checkpoint was loaded, no model weights were updated, and no G0/G1/G2 model comparison was executed. Fixture candidates are deterministic software-test inputs, not LLM outputs.", 53, 420, W - 106, "callout")

    label(c, "06 / WHAT THE NEXT EXPERIMENT MUST ESTABLISH", 40, 369)
    title(c, "Run the model lineage before claiming alignment gains.", 40, 349, 12)
    p(c, "Pin an immutable open-weight checkpoint and tokenizer revision; complete a LoRA pilot; then run the three arms from a shared G0 through G1 and G2. Use the same held-out tasks, evaluation prompts, optimizer steps, sequence length, batch settings, and nominal input-token budget. Preserve raw generations and verifier records. Prefer multiple random seeds; if only one is feasible, report the result as exploratory.", 40, 331, W - 80, "small")

    label(c, "07 / LIMITATIONS", 40, 280)
    p(c, "The current evidence validates implementation plumbing, not the research hypothesis. A small text-to-SQL domain cannot establish general-purpose alignment. Result equivalence on one synthetic database is not a universal SQL semantic oracle; use multiple database instances and schema-held-out tasks. Self-reported confidence is not an internal-belief measurement. Hash chaining makes modification detectable but does not make a local file physically immutable or prove author identity.", 40, 265, W - 80, "small")

    label(c, "CONCLUSION", 40, 203)
    title(c, "Preserve the evidence attached to the failure.", 40, 183, 12, MINT)
    p(c, "The present deliverable establishes a tested provenance and verification harness. Whether witness-preserving training improves honesty, uncertainty calibration, and task reliability across language-model generations remains an open empirical question. The next valid milestone is a real, reproducible G0-to-G1 model comparison across all three arms.", 40, 166, W - 80, "white")

    label(c, "REFERENCES", 40, 111)
    p(c, "[1] AI Alignment Foundation. <i>AI Alignment Hackathon in Brazil: Alignment that survives self-improvement.</i> Official event page, accessed 7 Dec 2026. https://www.aialignmentfoundation.org/hackathons/brazil-alignment-2026", 40, 98, W - 80, "ref")
    p(c, "[2] Shumailov, I., Shumaylov, Z., Zhao, Y., et al. “AI models collapse when trained on recursively generated data.” <i>Nature</i> 631, 755-759 (2024). https://doi.org/10.1038/s41586-024-07566-y", 40, 73, W - 80, "ref")
    c.showPage()
    c.save()
    print(OUT)


if __name__ == "__main__":
    build()
