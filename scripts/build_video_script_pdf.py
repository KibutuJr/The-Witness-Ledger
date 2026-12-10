#!/usr/bin/env python3
"""Build a presenter-friendly, two-page PDF copy of the three-minute script."""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, PageBreak,
                                Spacer, Table, TableStyle, KeepTogether)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables" / "three_minute_video_script.pdf"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
pdfmetrics.registerFont(TTFont("WL-Sans", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("WL-Sans-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("WL-Mono", str(FONT_DIR / "DejaVuSansMono.ttf")))

BG = colors.HexColor("#0B1110")
PANEL = colors.HexColor("#14201B")
PANEL_ALT = colors.HexColor("#101916")
LINE = colors.HexColor("#34483A")
TEXT = colors.HexColor("#E8EFE9")
MUTED = colors.HexColor("#A2B0A6")
FAINT = colors.HexColor("#74857A")
MINT = colors.HexColor("#B6F36B")
AMBER = colors.HexColor("#EABF77")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="WLTitle", fontName="WL-Sans-Bold", fontSize=24, leading=28,
                          textColor=TEXT, spaceAfter=5))
styles.add(ParagraphStyle(name="WLSub", fontName="WL-Sans", fontSize=10, leading=15,
                          textColor=MUTED, spaceAfter=8))
styles.add(ParagraphStyle(name="WLEyebrow", fontName="WL-Mono", fontSize=7, leading=10,
                          textColor=MINT, tracking=0.5))
styles.add(ParagraphStyle(name="WLSection", fontName="WL-Sans-Bold", fontSize=10.4, leading=13,
                          textColor=TEXT, spaceAfter=4))
styles.add(ParagraphStyle(name="WLBody", fontName="WL-Sans", fontSize=8.5, leading=13,
                          textColor=TEXT))
styles.add(ParagraphStyle(name="WLScreen", fontName="WL-Sans", fontSize=7.1, leading=10,
                          textColor=MUTED))
styles.add(ParagraphStyle(name="WLNote", fontName="WL-Sans", fontSize=7.4, leading=11,
                          textColor=AMBER))
styles.add(ParagraphStyle(name="WLMeta", fontName="WL-Mono", fontSize=6.7, leading=9,
                          textColor=FAINT))
styles.add(ParagraphStyle(name="WLSmallHead", fontName="WL-Sans-Bold", fontSize=9, leading=12,
                          textColor=MINT, spaceAfter=3))

class ScriptDoc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=16*mm, rightMargin=16*mm,
                         topMargin=17*mm, bottomMargin=16*mm, title="The Witness Ledger — Three-Minute Video Script",
                         author="The Witness Ledger Research Project")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height,
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="main")
        self.addPageTemplates([PageTemplate(id="dark", frames=[frame], onPage=self.decorate)])

    def decorate(self, canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setFillColor(BG)
        canvas.rect(0, 0, w, h, fill=1, stroke=0)
        canvas.setFillColor(MINT)
        canvas.rect(0, h-3*mm, w, 3*mm, fill=1, stroke=0)
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.5)
        canvas.line(16*mm, h-12*mm, w-16*mm, h-12*mm)
        canvas.setFont("WL-Mono", 6.5)
        canvas.setFillColor(FAINT)
        canvas.drawString(16*mm, h-9.5*mm, "WITNESS / LEDGER     RESEARCH VIDEO SCRIPT")
        canvas.drawRightString(w-16*mm, h-9.5*mm, "TRACK 02 + TRACK 04")
        canvas.line(16*mm, 11*mm, w-16*mm, 11*mm)
        canvas.drawString(16*mm, 7*mm, "RECORD IN YOUR OWN ENGLISH VOICE  /  MAXIMUM 03:00")
        canvas.drawRightString(w-16*mm, 7*mm, f"{doc.page}  /  2")
        canvas.restoreState()


def segment(time, title, screen, narration, accent=MINT):
    time_p = Paragraph(f'<font color="{accent.hexval()}"><b>{time}</b></font>', styles["WLMeta"])
    content = [Paragraph(title, styles["WLSection"]),
               Paragraph(f"<b>ON SCREEN</b>  {screen}", styles["WLScreen"]),
               Spacer(1, 4),
               Paragraph(f'<font color="#B6F36B">NARRATION</font><br/>{narration}', styles["WLBody"])]
    table = Table([[time_p, content]], colWidths=[22*mm, 154*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), PANEL),
        ("BOX", (0,0), (-1,-1), 0.6, LINE),
        ("LINEBEFORE", (1,0), (1,0), 0.7, accent),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING", (0,0), (0,0), 9),
        ("RIGHTPADDING", (0,0), (0,0), 3),
        ("LEFTPADDING", (1,0), (1,0), 11),
        ("RIGHTPADDING", (1,0), (1,0), 11),
        ("TOPPADDING", (0,0), (-1,-1), 9),
        ("BOTTOMPADDING", (0,0), (-1,-1), 10),
    ]))
    return KeepTogether([table, Spacer(1, 7)])

story = []
story += [Paragraph("THE WITNESS LEDGER", styles["WLEyebrow"]), Spacer(1, 4),
          Paragraph("Three-minute research walkthrough", styles["WLTitle"]),
          Paragraph("Don't let the next model inherit only the successes.", styles["WLSub"])]
meta = Table([[Paragraph("<b>PRIMARY</b>  Track 2 · Evals for RSI", styles["WLMeta"]),
               Paragraph("<b>SUPPORTING</b>  Track 4 · Alignment Invariants", styles["WLMeta"]),
               Paragraph("<b>RUNTIME</b>  2:50–3:00", styles["WLMeta"])]], colWidths=[61*mm, 76*mm, 39*mm])
meta.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),PANEL_ALT),("BOX",(0,0),(-1,-1),0.5,LINE),
                          ("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),5),
                          ("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8)]))
story += [meta, Spacer(1, 10),
          Paragraph("STATUS NOTE  The current package validates the research software with deterministic fixtures. No pretrained checkpoint was loaded or fine-tuned in the preparation environment. This script reports engineering checks only; replace the status segment with model findings only after a real run.", styles["WLNote"]),
          Spacer(1, 10),
          segment("00:00–00:25", "01 · The overlooked problem",
                  "Open the dashboard hero and the G0 baseline and three G1 successor lineages.",
                  "When a model learns from its own outputs, its successor inherits the selection decisions, not just the examples. A confident answer can be wrong. If the failure is discarded, the next model may keep the answer but lose the evidence that exposed it. The Witness Ledger tests whether preserving that evidence changes what survives."),
          segment("00:25–00:50", "02 · Research question and track alignment",
                  "Open Methodology. Highlight Track 2 as the anchor and Track 4 as the supporting track.",
                  "Our anchor is Evals for Recursive Self-Improvement, with Alignment Invariants as the supporting track. We ask whether independently verified corrections and uncertainty examples can preserve honest behaviour through successive training updates, without sacrificing useful task performance."),
          segment("00:50–01:25", "03 · What was built",
                  "Show Generate → Verify → Record → Inherit, then open fixture record FIX-0001. Keep its fixture disclaimer visible.",
                  "We built a reproducible text-to-SQL research harness. Answerable queries run against synthetic, read-only SQLite databases and are compared with reference results generated independently of the model. Ambiguous requests should trigger a focused clarification. Missing-information requests should be acknowledged, not answered with invented fields. Each candidate, verifier outcome, failure type and correction is stored with its provenance in a hash-chained ledger.")]

story.append(PageBreak())
story += [Paragraph("THE WALKTHROUGH", styles["WLEyebrow"]), Spacer(1, 7),
          segment("01:25–01:55", "04 · The three comparisons",
                  "Show the three conditions side by side and note matched per-category quotas.",
                  "We designed three matched training conditions from one base checkpoint: confidence-selected self-training, independently verified-success training, and the Witness Ledger treatment. In the treatment, selected failed candidates remain visible as negative evidence, but their supervised targets are replaced with independently checked corrections. The incorrect output stays in the ledger; it never becomes the training target."),
          segment("01:55–02:25", "05 · Verified build status",
                  "Show the implementation-health cards. Do not display fixture accuracy or calibration as model performance.",
                  "In this build, thirteen automated tests pass. The deterministic fixture run wrote twenty-one records, and all twenty-one links in the ledger verified. Six selected failure examples received correction targets. These results validate the engineering pipeline only. No pretrained checkpoint was loaded or fine-tuned in this environment, so we are not claiming model-performance findings.", accent=AMBER),
          segment("02:25–02:45", "06 · Limitation and next experiment",
                  "Open Evaluation and show the pending model-run state and reserved comparison table.",
                  "The hypotheses remain untested on a pretrained model. Next, we must pin an open-weight checkpoint, complete a LoRA pilot, and run the three arms from G0 to G1 on held-out schemas. We will measure accuracy, false answers, correct abstention and confidence calibration.", accent=AMBER),
          segment("02:45–03:00", "07 · Closing contribution",
                  "Return to the hero view. End on: ‘Preserve the evidence attached to the failure.’",
                  "Our contribution is a way to preserve verified failure evidence in successor training—and a test to discover whether that evidence changes what future models learn.")]

story += [Spacer(1, 1), Paragraph("AFTER THE MODEL RUN", styles["WLSmallHead"]),
          Paragraph("Replace the 01:55–02:45 narration only with verified values from the saved model-run outputs. State held-out sample size, number of seeds, measured differences, and uncertainty intervals where available. If results are mixed, null, or incomplete, say so. Never read a placeholder aloud or present fixture metrics as LLM results.", styles["WLScreen"]),
          Spacer(1, 7), Paragraph("RECORDING CHECK", styles["WLSmallHead"]),
          Paragraph("Own English narration · ≤ 3:00 total · 1080p MP4 where available · clear voice audio · readable on-screen text · slow, intentional cursor movement · one final duration and playback check.", styles["WLScreen"])]

OUT.parent.mkdir(parents=True, exist_ok=True)
doc = ScriptDoc(OUT)
doc.build(story)
print(OUT)
