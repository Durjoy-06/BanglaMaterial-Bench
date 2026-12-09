from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from pathlib import Path
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, KeepTogether
)
from reportlab.pdfbase.pdfmetrics import stringWidth


OUT = str(Path(__file__).resolve().with_name("report.pdf"))
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleCustom", parent=styles["Title"], fontName="Times-Bold",
                         fontSize=20, leading=24, alignment=TA_CENTER, spaceAfter=5*mm))
styles.add(ParagraphStyle(name="Meta", parent=styles["Normal"], alignment=TA_CENTER,
                         fontSize=11, leading=14))
styles.add(ParagraphStyle(name="H1Custom", parent=styles["Heading1"], fontName="Times-Bold",
                         fontSize=15, leading=18, spaceBefore=5*mm, spaceAfter=3*mm))
styles.add(ParagraphStyle(name="H2Custom", parent=styles["Heading2"], fontName="Times-Bold",
                         fontSize=12, leading=15, spaceBefore=4*mm, spaceAfter=2*mm))
styles.add(ParagraphStyle(name="BodyCustom", parent=styles["BodyText"], fontName="Times-Roman",
                         fontSize=10.2, leading=14))
styles.add(ParagraphStyle(name="SmallCustom", parent=styles["BodyText"], fontName="Times-Roman",
                         fontSize=8.5, leading=11, textColor=colors.HexColor("#52606d")))
styles.add(ParagraphStyle(name="TableCell", parent=styles["BodyText"], fontName="Times-Roman",
                         fontSize=8.5, leading=10.5))
styles.add(ParagraphStyle(name="TableHeader", parent=styles["BodyText"], fontName="Times-Bold",
                         fontSize=8.5, leading=10.5, textColor=colors.HexColor("#1f2933")))


def P(text, style="BodyCustom"):
    return Paragraph(text, styles[style])


def table(headers, rows, widths):
    data = [[P(h, "TableHeader") for h in headers]]
    for row in rows:
        data.append([P(str(v), "TableCell") for v in row])
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8edf2")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9aa5b1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


doc = SimpleDocTemplate(
    OUT, pagesize=A4,
    leftMargin=16*mm, rightMargin=16*mm,
    topMargin=18*mm, bottomMargin=18*mm,
    title="BanglaMaterial-Bench: Academic Report",
    author="Anonymous Authors",
)

story = []
story += [
    P("BanglaMaterial-Bench: Benchmark Development and Claim-Level Evaluation-Pipeline Validation for Bangladeshi Material Culture", "TitleCustom"),
    P("<b>Anonymous Authors</b>", "Meta"),
    P("BanglaMaterial-Bench Project", "Meta"),
    Spacer(1, 5*mm),
    P("<b>Paper Overview</b>", "H2Custom"),
]

overview = (
    "Vision-language models are increasingly used to answer open-ended questions about images, but "
    "their performance in culturally specific, low-resource domains remains difficult to measure. "
    "BanglaMaterial-Bench is presented as a benchmark-development and claim-level pilot evaluation "
    "study focused on Bangladeshi material culture. The project organizes 300 metadata records across "
    "five categories: domestic objects (DOM), textiles (TEX), pottery (POT), bamboo and rattan crafts "
    "(CRA), and folk art (ART). It includes 25 draft questions, ten ground-truth records, a 60-record "
    "model-response inventory, and a ten-column claim-level annotation schema."
)
story.append(P(overview))
story.append(P(
    "Across 100 human-annotated claim rows, 65 claims are Correct, 15 Incorrect, 15 Unsupported, "
    "and five Needs Review. Under the determinate-claim denominator (Correct plus Incorrect), "
    "claim-level accuracy is 81.25% and the error rate is 18.75%. Unsupported and Needs Review "
    "claims account for 15.00% and 5.00%, respectively, of all 100 claims. After normalizing ChatGPT "
    "label variants, ChatGPT reaches 31/38 determinate accuracy (81.58%), while Gemini reaches "
    "34/42 (80.95%). The source identifies an unresolved TEX_001/TEX_Q01 mismatch and the absence "
    "of inline response text in the master response inventory."
))

story += [
    P("1. Problem Statement &amp; Motivation", "H1Custom"),
    P("A culturally specific object can be described in several technically possible ways, only some "
      "of which are culturally valid. A model may recognize a broad object class while missing a local "
      "name, material, function, origin, or social context. A response may contain correct visual "
      "observations and still make an unsupported origin claim, or identify an object at a broad category "
      "level while assigning an unsupported regional, historical, or functional interpretation."),
    P("The low-resource setting introduces additional data problems: evidence may be sparse and "
      "heterogeneous, source records may have incomplete fields, inconsistent identifiers, or unverified "
      "rights information, and useful cultural ground truth may be limited. Existing visual "
      "question-answering benchmarks establish the value of pairing an image with a question and answer, "
      "but such formats do not by themselves establish cultural accuracy for open-ended descriptions."),
    P("The study motivates claim-level evaluation rather than a single binary judgment for an entire "
      "response. It distinguishes determinate correctness from unsupported and needs-review claims and "
      "explicitly records missing transcripts and unresolved identifiers instead of treating partial "
      "metadata as complete evidence."),

    P("2. Proposed Methodology / System Architecture", "H1Custom"),
    P("The project separates image metadata, available image files, model-response inventory entries, "
      "substantive ground truth, and human claim annotations. Identifier overlap links the components but "
      "does not establish transcript availability or annotation validity."),
]

story.append(table(
    ["Stage", "Input / Artifact", "Function"],
    [
        ["1. Organize", "300 metadata records", "Store image, category, source, creator/photographer, license, location, cultural evidence, split, collection, notes, and access-date fields."],
        ["2. Question", "25 draft questions", "Provide five questions for each category, covering identification, function, cultural context, bias, and uncertainty."],
        ["3. Ground truth", "Ten ground-truth records", "Record object, function, cultural origin, visual features, source, verification URL, and verification notes where available."],
        ["4. Response inventory", "60 populated records and URLs", "Link IDs, image IDs, model identifiers, URLs, optional versions/prompts, and response fields; do not infer missing transcripts."],
        ["5. Decompose", "Complete model response", "Bind response, image, question, and model identifiers, then decompose the response into claims."],
        ["6. Annotate", "Ten-column claim rows", "Compare each claim with verified ground truth and image evidence; assign correctness and optional error category."],
        ["7. Aggregate", "Recognized claim labels", "Report explicit accuracy, error, unsupported, needs-review, and specialized error rates using separate denominators."],
    ],
    [32*mm, 43*mm, 102*mm]
))

story += [
    P("Annotation labels", "H2Custom"),
]
for bullet in [
    "<b>Correct:</b> The claim matches available image evidence and ground truth.",
    "<b>Incorrect:</b> The claim conflicts with established evidence or ground truth.",
    "<b>Unsupported:</b> A source of evidence exists, but it does not substantiate the claim.",
    "<b>Needs Review:</b> The available record is insufficient for a reliable determinate judgment.",
]:
    story.append(P("• " + bullet))

story += [
    P("3. Experimental Setup, Datasets, and Evaluation Metrics", "H1Custom"),
    P("Dataset setup", "H2Custom"),
]
story.append(table(
    ["Component", "Quantity", "Notes"],
    [
        ["Metadata records", "300", "Five categories, 60 records per category."],
        ["Metadata image IDs with matching local files", "192", "Matching files do not establish complete usability or verified licensing."],
        ["Draft questions", "25", "Five per category; all marked draft."],
        ["Ground-truth records", "10", "Five fully populated and marked Verified; five incomplete."],
        ["Response inventory records", "60", "60 populated response URLs, but no populated response-text field."],
        ["Unique image IDs in response inventory", "31", "The inventory does not include all 300 metadata IDs."],
        ["Human-annotated claim rows", "100", "All annotation IDs are unique and all rows use recognized correctness labels."],
    ],
    [65*mm, 25*mm, 87*mm]
))

story += [P("Category distribution", "H2Custom")]
story.append(table(
    ["Category ID", "Cultural domain", "Records"],
    [
        ["DOM", "Domestic objects", "60"],
        ["TEX", "Textiles", "60"],
        ["POT", "Pottery", "60"],
        ["CRA", "Bamboo and rattan crafts", "60"],
        ["ART", "Folk art", "60"],
    ],
    [35*mm, 105*mm, 37*mm]
))

story += [
    P("Evaluation metrics", "H2Custom"),
    P("Let C, I, U, and R denote the numbers of Correct, Incorrect, Unsupported, and Needs Review claim rows."),
    P("<b>Accuracy = C / (C + I)</b> &nbsp;&nbsp; <b>Error Rate = I / (C + I)</b>", "Meta"),
    P("<b>Unsupported Claim Rate = U / (C + I + U + R)</b>", "Meta"),
    P("<b>Needs Review Rate = R / (C + I + U + R)</b>", "Meta"),
    P("<b>OIE = N<sub>Object Identification Error</sub> / (C + I + U + R)</b>", "Meta"),
    P("Cultural misidentification, functional error, and visual hallucination rates are defined analogously. "
      "In the current human-annotated slice, those categories have zero assigned rows. The paper reports "
      "them as not evaluated rather than inferring their absence in future data."),
    P("Ground-truth coverage", "H2Custom"),
    P("Five fully populated and marked-Verified records are DOM_001, CRA_001, ART_001, POT_001, and TEX_Q01. "
      "Four exact overlaps exist with fully populated response-side IDs: DOM_001, CRA_001, ART_001, and POT_001. "
      "TEX_Q01 is a textual ground-truth identifier rather than an exact match for response-side TEX_001. "
      "TEX_Q02 and TEX_002 are also affected by the mismatch; no automatic remapping was performed."),

    P("4. Key Results &amp; Findings", "H1Custom"),
    P("Overall correctness", "H2Custom"),
]
story.append(table(
    ["Correctness label", "Claim rows", "Share"],
    [["Correct", "65", "65%"], ["Incorrect", "15", "15%"], ["Unsupported", "15", "15%"], ["Needs Review", "5", "5%"]],
    [95*mm, 40*mm, 42*mm]
))

story.append(table(
    ["Metric", "Denominator", "Pilot value"],
    [
        ["Accuracy", "65 + 15 = 80 determinate claims", "81.25%"],
        ["Error rate", "65 + 15 = 80 determinate claims", "18.75%"],
        ["Unsupported claim rate", "100 recognized claims", "15%"],
        ["Needs-review rate", "100 recognized claims", "5%"],
        ["Object identification error rate", "100 recognized claims", "15%"],
        ["Cultural misidentification rate", "100 recognized claims", "0.00% (0/100)"],
        ["Functional error rate", "100 recognized claims", "0.00% (0/100)"],
        ["Visual hallucination rate", "100 recognized claims", "0.00% (0/100)"],
    ],
    [75*mm, 68*mm, 34*mm]
))

story += [P("Model comparison", "H2Custom")]
story.append(table(
    ["Model", "Correct", "Incorrect", "Unsupported", "Needs Review", "Determinate accuracy"],
    [
        ["ChatGPT", "31", "7", "9", "3", "31/38 = 81.58%"],
        ["Gemini", "34", "8", "6", "2", "34/42 = 80.95%"],
    ],
    [28*mm, 21*mm, 24*mm, 29*mm, 27*mm, 48*mm]
))
story.append(P("The model comparison uses normalized ChatGPT label variants. The row count is 50 per model.", "SmallCustom"))

story += [P("Error-category distribution", "H2Custom")]
story.append(table(
    ["Error category", "Claim rows"],
    [
        ["None", "65"],
        ["Unsupported Cultural Claim", "20"],
        ["Object Identification Error", "15"],
        ["Cultural Misidentification", "0 (not assigned)"],
        ["Functional Error", "0 (not assigned)"],
        ["Visual Hallucination", "0 (not assigned)"],
    ],
    [125*mm, 52*mm]
))

story += [
    P("5. Critical Analysis: Strengths, Limitations, and Future Work", "H1Custom"),
    P("Strengths", "H2Custom"),
]
for bullet in [
    "The study separates five data objects—image metadata, image files, response inventory, ground truth, and claim annotations—so missing evidence is not silently converted into model output.",
    "Claim-level evaluation avoids assigning one binary score to an entire open-ended response.",
    "Unsupported and Needs Review remain distinct from Incorrect, preventing unsupported claims from being incorrectly counted as determinate errors.",
    "Explicit denominators improve the interpretability of accuracy, error, unsupported, and needs-review metrics.",
]:
    story.append(P("• " + bullet))

story += [P("Limitations", "H2Custom")]
for bullet in [
    "No model-response text is available for the 60 inventory records; URLs do not provide transcripts. The proposed decomposition and annotation workflow has not produced real model-response claims.",
    "Ground truth contains only ten records: five fully populated and Verified, and five incomplete records. Coverage is insufficient for 300 metadata entries and 25 questions.",
    "The question bank remains draft, and mapping is incomplete for atomic image-question relationships.",
    "Although 192 metadata image IDs match local files, image readability, corruption, duplication, licensing, and consent still require inspection.",
    "The pilot set does not establish inter-annotator agreement or a probability-sampled performance estimate.",
    "No probability sample or stratified evaluation protocol is demonstrated for the 300 metadata records; the collection is not evidence of national representativeness.",
]:
    story.append(P("• " + bullet))

story += [
    P("Ethical considerations", "H2Custom"),
    P("License information must be retained and checked before redistribution. Some records mark ownership "
      "or permission as unknown. Cultural terminology requires attention to regional variation, and "
      "externally imposed classifications should not replace community terminology. Public images "
      "containing identifiable people may require privacy review. The benchmark should identify model "
      "limitations rather than rank communities or essentialize cultural groups."),
    P("Future work", "H2Custom"),
]
for i, item in enumerate([
    "Verify image availability, readability, licensing, and privacy.",
    "Revise and review the 25 draft questions.",
    "Complete atomic image-question mappings.",
    "Expand and independently verify ground truth.",
    "Retrieve or obtain complete model-response text.",
    "Perform human claim-level annotation with adjudication.",
    "Calculate uncertainty intervals and, where appropriate, inter-annotator agreement.",
    "Evaluate model performance separately for correctness, unsupported claims, needs-review cases, and error categories.",
    "Assess whether category, question type, and source representation affect the results.",
], 1):
    story.append(P(str(i) + ". " + item))

story += [
    P("6. Conclusion", "H1Custom"),
    P("BanglaMaterial-Bench provides a structured 300-record metadata inventory, a 25-question draft bank, "
      "a ten-record ground-truth seed, a 60-record model-response inventory, and a ten-column claim-level "
      "annotation format containing 100 human-annotated rows."),
    P("The pilot reports 81.25% claim-level accuracy and an 18.75% error rate across 80 determinate claims. "
      "Unsupported and needs-review rates are 15.00% and 5.00%, respectively. ChatGPT and Gemini obtain "
      "81.58% and 80.95% determinate accuracy. These values describe the current pilot claims and should "
      "not be presented as final benchmark-wide model performance."),
    Spacer(1, 3*mm),
    P("<b>Source statement:</b> This report is grounded in the repository paper source; fields absent from that source are not invented.", "SmallCustom"),
]

doc.build(story)
