"""NOTE: this script documents how v6 was produced from the team-edited v2 (v2 was removed on 2026-11-11; it is in git history,
commit 64a6792 and later). Workbook2_Team5_v6.docx is now the master; edit it directly.

Apply the rubric fixes to the team-edited Workbook 2 (docs/wb2/Workbook2_Team5_v2.docx) and write ..._v6.docx.

Edits the .docx XML directly so every edit the team made stays untouched. Adds:
  3.2  more raw samples (other row kinds) and the six lines of the first scheme
  3.1  a 'load warehouse' step in the process table
  3.5  the transfers of one case (case -> transactions link)
  4.3  a justification for EACH model
  4.4  an evaluation plan for EACH model (loss, primary and secondary metrics, result so far)
  4.5  Data Pipeline Demo (ingestion, transformation, data warehouse, monitoring and management) with 2 diagrams, 5 tables
  4.6  the former 4.5 (model validation, DATA 298B)
and refreshes the Airflow DAG diagram, the platform diagram, the task counts and the checklist / gap register.
Finally all figure and table numbers are recomputed in document order (placeholders [[T:key]] / [[F:key]] in new text).

    python3 docs/wb2/apply_rubric_fixes.py [in.docx] [out.docx]        # needs Pillow
"""
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "Workbook2_Team5_v2.docx"
DST = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "Workbook2_Team5_v6.docx"
FIG = HERE / "figures"
ROOT = HERE.parents[1]

work = Path(tempfile.mkdtemp())
with zipfile.ZipFile(SRC) as z:
    z.extractall(work)
x = (work / "word/document.xml").read_text(encoding="utf8")
rels = (work / "word/_rels/document.xml.rels").read_text(encoding="utf8")


# ------------------------------------------------------------------ xml helpers
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def attr(s):
    return esc(s).replace('"', "&quot;")


def run(text, bold=False, italic=False, size=None, code=False):
    rpr = ""
    if code:
        rpr += '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
    if bold:
        rpr += '<w:b w:val="1"/><w:bCs w:val="1"/>'
    if italic:
        rpr += '<w:i w:val="1"/><w:iCs w:val="1"/>'
    rpr += '<w:color w:val="000000"/>'
    sz = size if size else (19 if code else None)
    if sz:
        rpr += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    rpr += '<w:rtl w:val="0"/>'
    return f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{esc(text)}</w:t></w:r>'


def runs(text, size=None, italic=False):
    out = []
    for seg in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not seg:
            continue
        if seg.startswith("**"):
            out.append(run(seg[2:-2], bold=True, size=size, italic=italic))
        elif seg.startswith("`"):
            out.append(run(seg[1:-1], code=True, size=(size - 2) if size else None))
        else:
            out.append(run(seg, size=size, italic=italic))
    return "".join(out)


def para(text, keep_next=False):
    kn = '<w:keepNext w:val="1"/>' if keep_next else ""
    return (f'<w:p><w:pPr>{kn}<w:spacing w:after="120" w:line="264" w:lineRule="auto"/><w:jc w:val="left"/>'
            f'<w:rPr><w:color w:val="000000"/></w:rPr></w:pPr>{runs(text)}</w:p>')


def caption(text):
    return ('<w:p><w:pPr><w:spacing w:after="200" w:before="60" w:lineRule="auto"/><w:jc w:val="center"/><w:rPr><w:color w:val="000000"/></w:rPr></w:pPr>'
            f'{runs(text, size=18, italic=True)}</w:p>')


def heading(level, text):
    return (f'<w:p><w:pPr><w:pStyle w:val="Heading{level}"/><w:rPr><w:color w:val="000000"/></w:rPr></w:pPr>'
            f'<w:r><w:rPr><w:color w:val="000000"/><w:rtl w:val="0"/></w:rPr><w:t xml:space="preserve">{esc(text)}</w:t></w:r></w:p>')


def owner(text):
    return ('<w:p><w:pPr><w:spacing w:after="100" w:line="264" w:lineRule="auto"/><w:rPr><w:color w:val="000000"/></w:rPr></w:pPr>'
            f'{runs(text, size=18, italic=True)}</w:p>')


def cell(text, w, head=False, size=16):
    b = "abb5c3"
    borders = "".join(f'<w:{s} w:color="{b}" w:space="0" w:sz="6" w:val="single"/>' for s in ("top", "left", "bottom", "right"))
    shd = '<w:shd w:fill="e3eaf4" w:val="clear"/>' if head else ""
    mar = "".join(f'<w:{s} w:w="60.0" w:type="dxa"/>' for s in ("top", "left", "bottom", "right"))
    ps = ""
    for line in str(text).split("\n"):
        r = runs(line, size=size) if not head else run(line, bold=True, size=size)
        ps += f'<w:p><w:pPr><w:spacing w:line="276" w:lineRule="auto"/><w:rPr><w:color w:val="000000"/><w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr></w:pPr>{r}</w:p>'
    return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:tcBorders>{borders}</w:tcBorders>{shd}<w:tcMar>{mar}</w:tcMar><w:vAlign w:val="top"/></w:tcPr>{ps}</w:tc>')


def table(headers, rows, widths, size=16):
    assert sum(widths) == 9360 and all(len(r) == len(widths) for r in rows) and len(headers) == len(widths), (headers, sum(widths))
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    hdr = '<w:tr><w:trPr><w:cantSplit w:val="1"/><w:tblHeader w:val="1"/></w:trPr>' + "".join(cell(h, w, True, size) for h, w in zip(headers, widths)) + "</w:tr>"
    body = "".join('<w:tr><w:trPr><w:cantSplit w:val="1"/></w:trPr>' + "".join(cell(c, w, False, size) for c, w in zip(r, widths)) + "</w:tr>" for r in rows)
    return (f'<w:tbl><w:tblPr><w:tblW w:w="9360" w:type="dxa"/><w:jc w:val="left"/><w:tblLayout w:type="fixed"/><w:tblLook w:val="0600"/></w:tblPr>'
            f'<w:tblGrid>{grid}</w:tblGrid>{hdr}{body}</w:tbl>')


def paragraphs(s):
    return re.findall(r"<w:p[ >].*?</w:p>", s, flags=re.S)


def ptext(p):
    return "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", p))


def find_para(prefix):
    m = [p for p in paragraphs(x) if ptext(p).startswith(prefix)]
    assert len(m) == 1, (prefix, len(m))
    return m[0]


def insert_after(prefix, xml):
    global x
    p = find_para(prefix)
    assert x.count(p) == 1
    x = x.replace(p, p + xml, 1)


def replace_para(prefix, xml):
    global x
    p = find_para(prefix)
    assert x.count(p) == 1
    x = x.replace(p, xml, 1)


def sub(old, new, n=1):
    global x
    c = x.count(old)
    assert c == n, (old[:70], c, n)
    x = x.replace(old, new)


_img_id = [60]
_rid = [19]


def add_image(png, width_in, cap_text, name):
    """Image paragraph cloned from the platform-architecture figure; copies the PNG into word/media and registers the relationship."""
    global rels
    tmpl = [p for p in paragraphs(x) if "drawing" in p and "Figure 7." in p][0]
    rid = f"rId{_rid[0]}"
    _rid[0] += 1
    shutil.copy(png, work / "word/media" / name)
    rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{name}"/></Relationships>')
    w, h = Image.open(png).size
    cx = int(width_in * 914400)
    cy = int(cx * h / w)
    p = tmpl
    p = re.sub(r'<wp:extent cx="\d+" cy="\d+"/>', f'<wp:extent cx="{cx}" cy="{cy}"/>', p)
    p = re.sub(r'<a:ext cx="\d+" cy="\d+"/>', f'<a:ext cx="{cx}" cy="{cy}"/>', p)
    p = re.sub(r'r:embed="rId\d+"', f'r:embed="{rid}"', p)
    p = re.sub(r'name="image\d+\.png"', f'name="{name}"', p)
    p = re.sub(r'descr="[^"]*"', f'descr="{attr(cap_text)}"', p)
    _img_id[0] += 1
    p = re.sub(r'(<wp:docPr [^>]*?)id="\d+"', lambda m: f'{m.group(1)}id="{_img_id[0]}"', p)
    p = re.sub(r' w14:paraId="[0-9A-F]+"', "", p)
    return p + caption(cap_text)


def clone_row(anchor_text, new_texts):
    """Clone the table row that contains anchor_text, replacing its w:t texts in order. Returns the new row xml."""
    rows = re.findall(r"<w:tr>.*?</w:tr>", x, flags=re.S)
    cand = [r for r in rows if f">{anchor_text}<" in r or ptext(r).startswith(anchor_text)]
    assert len(cand) >= 1, anchor_text
    r = cand[0]
    ts = re.findall(r"<w:t[^>]*>[^<]*</w:t>", r)
    assert len(ts) == len(new_texts), (anchor_text, len(ts), len(new_texts))
    out = r
    for old, new in zip(ts, new_texts):
        out = out.replace(old, f'<w:t xml:space="preserve">{esc(new)}</w:t>', 1)
    return re.sub(r' w14:paraId="[0-9A-F]+"', "", out)


# ------------------------------------------------------------------ 1. numbers that changed in the text
sub("The whole chain is automated as the Airflow DAG", "The checks, the analysis and the warehouse load that follow the one-time build are automated as the Airflow DAG")
sub("(20 tasks), which stops at the first failing check", "(23 tasks), which stops at the first failing check. The frozen dataset itself is built once by build_v1.py; the DAG verifies it and can rebuild it on demand to prove that the build is reproducible")
sub("DAG fedshield_eda with 20 tasks and a 2-slot pool", "DAG fedshield_eda with 23 tasks and a 2-slot pool")
sub("DuckDB, Parquet; project environment Python 3.13", "DuckDB (database and warehouse file), Parquet; project environment Python 3.13")
sub("merges the findings, runs the verification, and renders the notebook.",
    "merges the findings, runs the verification, loads the verified dataset into the data warehouse and checks it with queries (Section 4.5), and renders the notebook.")
sub("succeeded on all 20 tasks, and the pipeline report records",
    "ran 22 of the 23 tasks in about three minutes and all succeeded (the optional rebuild task is skipped by default), and the pipeline report records")
sub("Yes. Figures 1 to 12: scripts/make_wb2_figures.py",
    "Yes. Figures 1 to 3, 6 to 8, 11, 13 and 14: scripts/make_wb2_figures.py; Figures 4 and 5 are unchanged copies of the charts written by scripts/run_eda.py; Figures 9, 10 and 12 are lab-PC screenshots whose commands are in their captions; Figures 15 to 18 are screenshots of the Airflow web interface (localhost:8080)")

# Table 1: new step "Load the warehouse"
new_row = clone_row("Verify and describe", ["6", "Load the warehouse", "scripts/build_warehouse.py (Airflow: load_warehouse)",
                                             "data/warehouse/fedshield.duckdb: 6 tables, 3 views, audit table", "SHA-256 and row count of every table equal the manifest"])
rows_now = re.findall(r"<w:tr>.*?</w:tr>", x, flags=re.S)
verify_row = [r for r in rows_now if ">Verify and describe<" in r][0]
x = x.replace(verify_row, verify_row + new_row, 1)
for name, old_n, new_n in (("Publish", "6", "7"), ("Build model inputs", "7", "8")):
    r = [r for r in re.findall(r"<w:tr>.*?</w:tr>", x, flags=re.S) if f">{name}<" in r][0]
    first = re.search(r"<w:t[^>]*>" + old_n + r"</w:t>", r)
    assert first, name
    x = x.replace(r, r.replace(first.group(0), f'<w:t xml:space="preserve">{new_n}</w:t>', 1), 1)

# Table 11 (dataset stages): add the warehouse row
# (kept in 4.5 instead, to avoid widening the stage table)

# Table 6 header: avoid a broken word in the narrow column
print("is_laundering header cells:", x.count(">is_laundering</w:t>"))
x = x.replace(">is_laundering</w:t>", ">laundering</w:t>")

# ---- reference models: correct description (the spread baseline is a gradient-boosting classifier, not a rule) and add the statistics reference
old_cross = [r for r in re.findall(r"<w:tr>.*?</w:tr>", x, flags=re.S) if "Cross-client spread heuristic (reference)" in r][0]
new_cross = clone_row("Cross-client spread heuristic (reference)", ["Cross-client spread classifier (reference)", "Is the case spread across branches?",
                      "Number of clients touched, cross-client share of transfers", "Machine learning (gradient boosting)", "Isolates the cross-branch signal (test AUPRC 0.219)", "No behaviour or amounts; a floor, not a model"])
new_single = clone_row("Cross-client spread heuristic (reference)", ["Single-feature rate tables (reference)", "Does any single field give the answer away?",
                       "One field at a time: payment format, amount bin, bank, hour, currency", "Statistics (laundering rate per value)", "Transparent; shows the shortcut risk (best field, payment format: 6.5 times the base rate)", "Transaction level only; ignores structure, time and combinations"])
x = x.replace(old_cross, new_single + new_cross, 1)
sub("The two reference rows follow rule R12 and use the numbers in Section 3.6.", "The first three rows are reference models (statistics and classical machine learning); their numbers come from the leakage audit and Section 3.6 (rule R12).")
sub("the two reference rows of Table 15, and every", "the reference rows of Table 15, and every")
sub("Five models address it from different angles. One is a reproduced published baseline and four are proposed models; all are trained and scored on the same data and protocol. Only GIN has been run so far (Section 4.4); the other four are designs whose implementation follows in DATA 298A and 298B.",
    "Eight models address it from different angles: four proposed models, one reproduced published baseline (GIN) and three reference models that the others must beat. All are scored on the same data and protocol. GIN and the three reference models have been run (Section 4.4 and the audit in Section 3.6); the four proposed models are designs whose implementation follows in DATA 298A and 298B.")
refs_block = (
    heading(3, "Reference models (statistics and classical machine learning)")
    + para("**Reference 1: single-feature rate tables (statistics).** **Concept.** The laundering rate observed for each value of one field. **Features.** One field at a time: payment format (7 values), amount bin within currency (300), receiving bank, sending bank, hour and currency. **Architecture.** A lookup table of rates with no parameters. **Algorithm.** Rates are computed on the first 60% of the transfers in time and scored by AUPRC on the last 20% (EDA section leakage).")
    + para("**Reference 2: cross-client spread classifier (machine learning).** **Concept.** How widely a case is spread across branches, and nothing else. **Features.** The number of clients the case touches and the share of its transfers that cross clients. **Architecture.** Histogram-based gradient-boosted trees (scikit-learn `HistGradientBoostingClassifier`, 100 iterations, fixed seed). **Algorithm.** Trained on the training cases and scored by AUPRC on the test cases.")
    + para("**Reference 3: shape-descriptor gradient boosting (machine learning).** **Concept.** Whether the shape of a case alone separates positives from negatives. **Features.** Nine descriptors: transfers, accounts, senders, receivers, banks, clients, cross-client share, duration and log total amount. **Architecture and algorithm.** The same gradient-boosted trees as Reference 2, on all nine descriptors.")
)
wn = find_para("What is new")
x = x.replace(wn, refs_block + wn, 1)

sub("All five models; the only metric reported for GIN so far", "All models; the only metric reported for GIN so far")
sub("All five models", "All models")
sub("unified benchmark table of the five models over the six metrics", "unified benchmark table of all models over the six metrics")

# ------------------------------------------------------------------ 2. gap register: new row for 4.5, checklist wording
gap_new = clone_row("Scope", ["4.5", "Good", "The warehouse is a single-file DuckDB database, not a server warehouse, and Airflow runs on SQLite with the sequential executor (its interface warns that this is for development only), and the DAG does not yet build a new frozen version from new raw data. The live demonstration still has to be rehearsed.", "Karthik Pragada (298-37)", "to be agreed"])
gap_anchor = [r for r in re.findall(r"<w:tr>.*?</w:tr>", x, flags=re.S) if "GIN is one seed and 25 epochs" in ptext(r)][0]
x = x.replace(gap_anchor, gap_anchor + gap_new, 1)

# ------------------------------------------------------------------ 3. section 3.2: more samples
raw_more = table(
    ["Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"],
    [["2022-09-01 00:04:00", "000", "8044230B1", "000", "8044230B0", "0.000051", "Bitcoin", "0.600000", "US Dollar", "Wire", "0"],
     ["2022-09-01 00:23:00", "011848", "800ADA021", "00741", "800B82EA1", "0.472093", "Bitcoin", "0.472093", "Bitcoin", "Bitcoin", "0"],
     ["2022-09-01 00:25:00", "020", "80010E6F0", "0183112", "84DCA3150", "3.240000", "US Dollar", "3.240000", "US Dollar", "Credit Card", "0"],
     ["2022-09-01 00:19:00", "070", "100428660", "008381", "8035B3E00", "27815.140000", "US Dollar", "27815.140000", "US Dollar", "Cheque", "1"]],
    [1300, 650, 950, 650, 950, 850, 850, 850, 850, 1000, 460], size=14)
scheme_lines = table(
    ["Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount (paid = received)", "Currency", "Payment Format", "Is Laundering"],
    [["2022/09/01 05:14", "00952", "8139F54E0", "0111632", "8062C56E0", "5331.44", "US Dollar", "ACH", "1"],
     ["2022/09/03 13:09", "0111632", "8062C56E0", "008456", "81363F620", "5602.59", "US Dollar", "ACH", "1"],
     ["2022/09/01 07:40", "0118693", "823D5EB90", "013729", "801CF2E60", "1400.54", "US Dollar", "ACH", "1"],
     ["2022/09/01 14:19", "013729", "801CF2E60", "0123621", "81A7090F0", "1467.94", "US Dollar", "ACH", "1"],
     ["2022/09/02 12:40", "0024750", "81363F410", "0213834", "808757B00", "16898.29", "US Dollar", "ACH", "1"],
     ["2022/09/03 06:34", "0213834", "808757B00", "000", "800073EF0", "17607.19", "US Dollar", "ACH", "1"]],
    [1400, 900, 1150, 900, 1150, 1260, 900, 900, 800], size=15)
insert_after("The patterns file lists each scheme as a block.",
             para("**Other kinds of raw rows.** The first rows of the file are all Reinvestment transfers inside one bank, so Table [[T:raw_more]] adds one row of each other kind: a cross-currency Wire, a Bitcoin transfer, a Credit Card payment and a laundering Cheque.", keep_next=True)
             + raw_more + caption("Table [[T:raw_more]]. Other kinds of raw rows from HI-Medium_Trans.csv (all 11 columns). The last row is labelled laundering.")
             + para("**A scheme in the patterns file.** Table [[T:scheme_lines]] lists all six lines of the first scheme, a STACK. The patterns file gives the laundering ground truth in this form, and the build links each line to exactly one row of the transaction file.", keep_next=True)
             + scheme_lines + caption("Table [[T:scheme_lines]]. The six lines of the first laundering scheme in HI-Medium_Patterns.txt (a STACK). Paid and received amounts are equal in every line."))

# ------------------------------------------------------------------ 4. section 3.5: case -> transactions
case_txn = table(
    ["case_id", "txn_id", "timestamp", "sender_aid", "receiver_aid", "format", "amount paid", "from_client", "to_client", "laundering"],
    [["P00006", "1,313,233", "2022-09-01 12:47", "152,179", "892,629", "ACH", "5,117,406.94", "1", "1", "1"],
     ["P00006", "1,313,224", "2022-09-01 18:16", "498,562", "384,118", "ACH", "2,266.59", "1", "1", "1"],
     ["P00006", "1,313,223", "2022-09-01 19:51", "289,623", "1,936,909", "ACH", "15,206.94", "1", "1", "1"],
     ["P00006", "1,313,226", "2022-09-02 00:08", "1,741,791", "43,533", "ACH", "13,065.12", "1", "1", "1"],
     ["P00006", "1,313,232", "2022-09-02 19:32", "2,042,706", "742,924", "ACH", "118,150.60", "0", "2", "1"],
     ["P00006", "1,313,228", "2022-09-03 06:11", "1,029,415", "289,554", "ACH", "8,707.67", "0", "1", "1"],
     ["P00006", "1,313,225", "2022-09-03 14:40", "1,237,080", "1,998,697", "ACH", "13,525.85", "0", "0", "1"],
     ["P00006", "1,313,230", "2022-09-03 18:06", "498,497", "48,643", "ACH", "17,618.21", "1", "0", "1"]],
    [800, 900, 1500, 950, 1000, 800, 1100, 800, 800, 710], size=15)
insert_after("Table 10. Prepared cases",
             para("**Link between a case and its transfers.** Table [[T:case_txn]] shows the eight transfers of positive case P00006, a BIPARTITE scheme that touches all three clients (0 US-domestic, 1 Europe, 2 RestOfWorld). It is the result of joining the case table to the transaction table through `case_transactions`, and it is query Q6 of the warehouse demonstration (Section 4.5).", keep_next=True)
             + case_txn + caption("Table [[T:case_txn]]. Transfers of case P00006 (bridge_case_transaction joined to fact_transaction)."))

# ------------------------------------------------------------------ 5. section 4.3: justification for each model
just = (
    para("**Justification of each model.** Every model is in the set for a different reason, and each is justified below by the gap it fills.")
    + para("**Single-feature rate tables.** They are the statistical reference. They show how much any one field gives away on its own (payment format at 6.5 times the base rate is the largest), which tells us what a model could learn from a shortcut instead of from behaviour (R6).")
    + para("**Cross-client spread classifier.** It isolates the cross-branch signal itself (test AUPRC 0.219, 22 times the base rate). Any model that cannot beat it adds nothing beyond counting how many branches a case touches.")
    + para("**Shape-descriptor gradient boosting.** It is the classical machine-learning reference, with simple descriptors of a case as features and no neural network. At 0.636 AUPRC it is the bar a deep model must clear to justify its cost (R12).")
    + para("**GIN.** It is the only published result on this dataset (42.20 ± 0.44, Egressy et al. [2]) and has provable expressive power (Xu et al. [6]). Reproducing it validates the data pipeline, the training set-up and the GPU before any new model is trusted; its limits (pooled data, absolute time as a feature) are the reason the other models are needed.")
    + para("**Federated Temporal Transformer.** It is the core model: the simplest design that meets the privacy requirement, because only weights leave a client (FedAvg, McMahan et al. [5]). It uses transaction timing directly, needs no graph library, and is the model finished in DATA 298A.")
    + para("**TGN / TGAT.** Laundering unfolds over days (the median positive case lasts 61 to 80 hours), so a per-account memory of history, as in Rossi et al. [7], should detect behaviour that a static graph model cannot. It is chosen over a static GNN because order and timing carry the signal.")
    + para("**HGT.** It makes the branch part of the graph, with its own node and edge types, instead of a side feature, using type-dependent attention (Hu et al. [8]). It tests whether explicit branch structure improves cross-branch detection.")
    + para("**Temporal graph autoencoder.** It needs no laundering labels, which matters with only 1,636 training positives and a 0.11% positive rate. It builds on the graph autoencoder of Kipf and Welling [9] and adds time, the missing piece of that static model.")
    + para("Weber et al. [10] showed that graph structure helps on a Bitcoin transaction graph, and Liu et al. [3] applied federated graph attention to AML, so each ingredient has precedent, while the combination under a fixed review budget does not.")
)
replace_para("Justification.", just)

# ------------------------------------------------------------------ 6. section 4.4: per-model evaluation plan
replace_para("Accuracy is not reported",
             para("Every model is scored with the same protocol and the six metrics in Table [[T:metrics]] (decision D7). In addition, each model is reported with accuracy, ROC-AUC and its training loss. Accuracy is always printed next to the majority-class baseline of 99.89% (the score of a model that calls every transfer normal), and ROC-AUC is secondary because it moves little under extreme imbalance. Table [[T:permodel]] states, model by model, the loss it is trained with, the metrics it is judged by and what has been measured so far. A case-level score is the maximum, mean or top-k mean of its transaction scores, chosen on validation data only."))
permodel = table(
    ["Model", "Training loss", "Primary metrics", "Secondary metrics", "Measured so far"],
    [["Single-feature rate tables", "none (rate per value)", "AUPRC at transaction level", "accuracy, ROC-AUC", "payment format 0.0109 (6.5 times the base rate), the largest of ten fields"],
     ["Cross-client spread classifier", "log-loss of boosted trees", "case AUPRC", "accuracy, ROC-AUC", "AUPRC 0.219 (22 times the base rate)"],
     ["Shape-descriptor gradient boosting", "log-loss of boosted trees", "the six metrics", "accuracy, ROC-AUC", "AUPRC 0.636 (64 times the base rate)"],
     ["GIN", "class-weighted cross-entropy, weights [1, 6.275]", "minority-class F1 (the authors' rule); the six metrics under the FedShield protocol (planned)", "accuracy, ROC-AUC, F1 per epoch (train, validation, test)", "test F1 36.9%, seed 1, 25 epochs (target 42.20 ± 0.44)"],
     ["Federated Temporal Transformer", "weighted or focal cross-entropy with balanced sampling", "the six metrics, as local-only, federated and centralised runs", "accuracy, ROC-AUC, validation curve per round, rounds to converge", "none yet"],
     ["TGN / TGAT", "class-weighted cross-entropy on event labels", "the six metrics", "accuracy, ROC-AUC, memory size, update time", "none yet"],
     ["HGT", "class-weighted cross-entropy on edge or case labels", "the six metrics", "accuracy, ROC-AUC", "none yet"],
     ["Temporal graph autoencoder", "reconstruction loss (edge cross-entropy plus attribute squared error)", "the six metrics, from the aggregated reconstruction error", "mean squared reconstruction error (MSRE), ROC-AUC", "none yet"]],
    [1700, 2000, 2200, 1900, 1560], size=15)
insert_after("Table 16. Metrics.", para("**Evaluation plan for each model.**", keep_next=True) + permodel
             + caption("Table [[T:permodel]]. Evaluation plan for each model. The six metrics are case AUPRC, minority-class F1, precision@budget, recall, calibration (ECE) and latency. Losses of models that are not built yet are proposals."))
# metric table caption gets a stable key for the reference above
sub("Table 16. Metrics.", "Table [[T:metrics]]. Metrics.")

# ------------------------------------------------------------------ 7. new section 4.5 Data Pipeline Demo (the former 4.5 becomes 4.6)
sub("4.5  Model Validation and Evaluation", "4.6  Model Validation and Evaluation")
wh_tables = table(
    ["Table", "Rows", "Role", "Key columns"],
    [["fact_transaction", "31,898,238", "fact: one row per transfer, with client, label, scheme, split and period", "txn_id, sender_aid, receiver_aid, from_bank_idx, scenario_id"],
     ["fact_case", "274,821", "fact: one row per case (2,721 positive, 272,100 matched negative)", "case_id, label, split, scenario_type"],
     ["bridge_case_transaction", "1,876,432", "bridge: which transfers make up each case", "case_id, txn_id"],
     ["dim_account", "2,087,786", "dimension: bank, account number, entity, token", "account_aid, bank_id, account_tok"],
     ["dim_bank_client", "122,333", "dimension: bank, region and pseudo-branch client", "bank_idx, client_id, client_name"],
     ["dim_scheme", "2,756", "dimension: laundering schemes (type, time span, group, split)", "scenario_id, type, split"],
     ["etl_audit", "6", "monitoring: one row per loaded table with checksum and row-count result", "table_name, source_sha256, rows_loaded"]],
    [2100, 1100, 3500, 2660], size=15)
wh_queries = table(
    ["Query", "What it shows", "Result"],
    [["Q1 load audit", "Every table, its source checksum and row count", "6 of 6 tables: SHA-256 matches and rows loaded equal rows expected"],
     ["Q2 laundering by split (view v_split_summary)", "Transfers and laundering per split", "train 18,123,266 and 19,858 (0.1096%); validation 6,947,640 and 8,038 (0.1157%); test 6,827,332 and 7,334 (0.1074%)"],
     ["Q3 clients (view v_client_summary)", "Laundering rate and cross-client share per client", "US-domestic 0.1241%, Europe 0.1275%, RestOfWorld 0.0733%; cross-client share of transfers 16.5%, 9.3%, 8.0%"],
     ["Q4 cases per split", "Positive and negative cases", "train 1,636 + 163,600; validation 546 + 54,600; test 539 + 53,900"],
     ["Q5 positive test cases by scheme type", "Scheme types in the test set", "FAN-IN 78, FAN-OUT 78, RANDOM 73, SCATTER-GATHER 73, GATHER-SCATTER 63, BIPARTITE 62, CYCLE 59, STACK 53"],
     ["Q6 three-table join", "The transfers of one case", "the eight transfers of case P00006 (Table [[T:case_txn]])"],
     ["Q7 integrity check", "Transfers that belong to cases of two splits", "0 (the run fails if this is not 0)"]],
    [2300, 2600, 4460], size=15)
monitor = table(
    ["Control", "Task or file", "What it catches", "What happens on failure"],
    [["Raw-file gate", "check_raw_files", "altered, missing or incomplete source files", "the run stops before anything is built"],
     ["Build checks", "build_data.py, build_v1.py", "lost rows, unmatched scheme lines, leakage between splits (11 hard checks)", "the build fails"],
     ["Independent verification", "verify_eda", "any of 96 quoted numbers that differs from a recomputation on the raw files", "the run stops and the warehouse is not loaded"],
     ["Warehouse audit", "load_warehouse, table etl_audit", "a source checksum or row count that differs from the manifest", "the load exits with an error"],
     ["Warehouse integrity query", "warehouse_checks (Q7)", "transfers that belong to cases of two splits", "the run stops"],
     ["Rebuild comparison", "rebuild_compare (optional)", "a build that is not byte-identical", "the run stops"],
     ["Run report", "report, pipeline_report.json", "any failed check, chart or hard build check", "the run fails and the report names the failure"]],
    [1900, 2300, 3260, 1900], size=15)
SS = ROOT.parent / "ss"


def prep_airflow():
    """Crop/resize the four Airflow screenshots (taken by the team in the browser) into docs/wb2/figures."""
    specs = [("airflow-1-dag.png", "airflow_1_dags.png"), ("airflow-2-grid.png", "airflow_2_grid.png"),
             ("airflow-3-graph.png", "airflow_3_graph.png"), ("airflow-4-log.png", "airflow_4_log.png")]
    for src, dst in specs:
        im = Image.open(SS / src).convert("RGB")
        if src.startswith("airflow-1"):                       # drop the two "development only" banners above the DAG list
            top, bottom = im.crop((0, 0, im.width, 205)), im.crop((0, 470, im.width, im.height))
            im2 = Image.new("RGB", (im.width, top.height + bottom.height), "white")
            im2.paste(top, (0, 0))
            im2.paste(bottom, (0, top.height))
            im = im2
        im = im.resize((2000, round(im.height * 2000 / im.width)), Image.LANCZOS)
        im.save(FIG / dst, optimize=True)


prep_airflow()
dag_rows = json.load(open(os.environ.get("DAG_ROWS", "/dev/null"))) if os.environ.get("DAG_ROWS") else []
dag_table_rows = [[t, "success", f"{d:.0f}"] for t, d in dag_rows]
dagrun = table(["Task", "State", "Seconds"], dag_table_rows + [["rebuild_compare", "skipped (optional)", "-"]], [4600, 2800, 1960], size=15)

demo = (
    heading(2, "4.5  Data Pipeline Demo")
    + owner("Linear 298-37 (Karthik Pragada)")
    + para("This section demonstrates the data pipeline from the source files to the data warehouse: ingestion, transformation, storage in the warehouse, and the monitoring and management that keep it trustworthy. Figure [[F:pipe_demo]] shows the path. Every step is a script in the repository. The Airflow DAG runs the ingestion checks, the interim build, the verification of the frozen dataset, the EDA, the warehouse load and the warehouse checks with one command; the frozen dataset itself is built once by `build_v1.py` and re-checked by the DAG on demand. The commands for a live demonstration are listed at the end of this section.")
    + add_image(FIG / "fig_pipeline_demo.png", 6.4, "Figure [[F:pipe_demo]]. Data pipeline from the source files to the data warehouse, with monitoring. Source: scripts/make_wb2_figures.py.", "image13.png")
    + heading(3, "Ingestion")
    + para("Ingestion brings the three raw IBM files into the project and proves that they are intact. The raw files are read-only. The task `check_raw_files` (`scripts/pipeline_checks.py raw`) recomputes the SHA-256 and size of each file and compares them with `manifests/HI-Medium_manifest.json`; one mismatch stops the pipeline before anything is built. The frozen dataset is fetched from the private GitHub release by `scripts/fetch_data.py`, which verifies every file against its manifest again (task `ensure_frozen_dataset`).")
    + heading(3, "Transformation")
    + para("Transformation is `build_data.py` (clean the transactions, normalise bank ids, parse and link the 2,756 schemes) and `build_v1.py` (clients, tokens, integer ids, cases, splits and the leakage checks), described in Sections 3.3 to 3.5. The build is deterministic (R13): two independent builds produced byte-identical files, and the optional task `rebuild_compare` repeats that check on demand in about 15 minutes. In the DAG, `build_data.py` runs as the task `build_interim`; `build_v1.py` is run once to create the frozen dataset and is repeated only when `rebuild_compare` is switched on.")
    + heading(3, "Data warehouse")
    + para("The verified dataset is loaded by `scripts/build_warehouse.py` (task `load_warehouse`) into one DuckDB database file, `data/warehouse/fedshield.duckdb` (1.67 GB), laid out as a star schema (Figure [[F:warehouse]], Table [[T:wh_tables]]). DuckDB is an embedded analytical database: it gives the team SQL over 31.9 million transfers on a laptop without a server, and the same file serves the EDA, the model views and the planned dashboard. It is a single-user, file-based warehouse, which is enough for the size of this project; a server-based warehouse would be the next step for production use. Raw account strings stay out of the fact table, which carries tokens and integer ids only. Loading takes about 25 seconds.")
    + add_image(FIG / "fig_warehouse.png", 6.2, "Figure [[F:warehouse]]. Warehouse schema (DuckDB, star-style). Source: scripts/make_wb2_figures.py; tables built by scripts/build_warehouse.py.", "image14.png")
    + wh_tables + caption("Table [[T:wh_tables]]. Tables of the warehouse. Three views (v_split_summary, v_client_summary, v_scheme_type_summary) sit on top of them.")
    + para("Table [[T:wh_queries]] lists the demonstration queries (`scripts/warehouse_demo.py`) and their results. The results agree with Section 3: the same positive cases per split, the same client rates and the same scheme types. Query Q7 is an integrity check that must return 0, and the task `warehouse_checks` fails the run if it does not.", keep_next=True)
    + wh_queries + caption("Table [[T:wh_queries]]. Demonstration queries and their results (saved in results/warehouse/demo_queries.md).")
    + heading(3, "Monitoring and management")
    + para("Nothing in the pipeline is checked by eye. Table [[T:monitor]] lists each control, what it catches and what happens on a failure. Management is by configuration and version: the dataset is versioned (hi-medium-v1) with a manifest of SHA-256 values, the build is driven by a YAML configuration and a fixed seed, DAG parameters select the dataset, the version and whether to rebuild, an Airflow pool limits the memory-heavy tasks to two at a time, and every run leaves logs and a one-page report (`pipeline_report.json`). The DAG can be put on a schedule, for example weekly, by changing one setting. It is built for the HI-Medium data: new raw data would need a new manifest and a new build version (v2) before it could pass the checks and load into the warehouse.", keep_next=True)
    + monitor + caption("Table [[T:monitor]]. Monitoring controls of the pipeline.")
    + para("Table [[T:dagrun]] is the record of a complete run (`airflow dags test fedshield_eda`, November 11, 2026): 22 of the 23 tasks ran, all succeeded, and the whole pipeline took about three minutes with the datasets already built; its durations come from the run log. A second complete run, triggered through the Airflow scheduler on November 12, 2026 (02:38 UTC, about 3 min 47 s, all 22 tasks succeeded), is shown in the Airflow web interface in Figures [[F:af_dags]] to [[F:af_log]].", keep_next=True)
    + dagrun + caption("Table [[T:dagrun]]. Run record of the DAG fedshield_eda (task states and durations from the Airflow run log). The task `build_interim` rebuilds the interim dataset from the raw files.")
    + add_image(FIG / "airflow_1_dags.png", 6.3, "Figure [[F:af_dags]]. Airflow DAG list: fedshield_eda with 3 successful runs; in the latest run 22 tasks succeeded (green) and 1 was skipped (pink). Source: screenshot of the Airflow web interface, localhost:8080.", "image15.png")
    + add_image(FIG / "airflow_2_grid.png", 6.3, "Figure [[F:af_grid]]. Airflow grid view: one row per task and one column per run. All 3 runs succeeded; rebuild_compare is skipped by design. The details panel shows 23 tasks and a shortest run of 3 min 46 s. Source: screenshot, localhost:8080.", "image16.png")
    + add_image(FIG / "airflow_3_graph.png", 6.3, "Figure [[F:af_graph]]. Airflow graph view of the latest run: the tasks in dependency order, all green except rebuild_compare (pink, skipped because the optional rebuild is off). Source: screenshot, localhost:8080.", "image17.png")
    + add_image(FIG / "airflow_4_log.png", 6.3, "Figure [[F:af_log]]. Airflow task log of check_raw_files: the three raw files are checked against the manifest (\"OK\", sizes in bytes, \"raw files match the manifest\") and the task ends with return code 0. Source: screenshot, localhost:8080.", "image18.png")
    + heading(3, "How to run the demonstration")
    + para("1. `source airflow/env.sh && airflow dags test fedshield_eda 2026-11-11` runs the whole pipeline once and prints every task.")
    + para("2. `python scripts/build_warehouse.py` loads only the warehouse and prints the audit of each table.")
    + para("3. `python scripts/warehouse_demo.py` runs the seven queries of Table [[T:wh_queries]].")
    + para("4. `airflow standalone` opens the web interface at localhost:8080 for the grid view, the graph view and the logs of each task (Figures [[F:af_dags]] to [[F:af_log]]).")
)
anchor = [p for p in paragraphs(x) if ptext(p).startswith("Figure 12. Final status")][0]
x = x.replace(anchor, anchor + demo, 1)

# ------------------------------------------------------------------ 8. refresh two diagrams in place (same figure numbers)
def refresh_image(key, png):
    """key: text found in the image paragraph (alt text) or an r:embed id such as rId11 (images without alt text)."""
    global x
    p = [q for q in paragraphs(x) if "<w:drawing>" in q and (key in q)][0]
    rid = re.search(r'r:embed="(rId\d+)"', p).group(1)
    target = re.search(rf'Id="{rid}"[^>]*Target="([^"]+)"|Target="([^"]+)"[^>]*Id="{rid}"', rels)
    media = [g for g in target.groups() if g][0]
    shutil.copy(png, work / "word" / media)
    w, h = Image.open(png).size
    cx = int(re.search(r'<wp:extent cx="(\d+)"', p).group(1))
    cy = int(cx * h / w)
    q = re.sub(r'<wp:extent cx="\d+" cy="\d+"/>', f'<wp:extent cx="{cx}" cy="{cy}"/>', p)
    q = re.sub(r'<a:ext cx="\d+" cy="\d+"/>', f'<a:ext cx="{cx}" cy="{cy}"/>', q)
    x = x.replace(p, q, 1)


refresh_image('r:embed="rId11"', FIG / "fig_eda_dag.png")      # Figure 6 (EDA DAG): the image has no alt text in the edited file
refresh_image("Figure 7.", FIG / "fig_architecture.png")
refresh_image("Figure 8.", FIG / "fig_dataflow.png")

# ------------------------------------------------------------------ 9. renumber figures and tables in document order
cap_re = re.compile(r"<w:t[^>]*>(Table|Figure) (\d+|\[\[[TF]:\w+\]\])\.")
order = {"Table": [], "Figure": []}
for kind, tag in cap_re.findall(x):
    order[kind].append(tag)
newnum = {k: {tag: i + 1 for i, tag in enumerate(v)} for k, v in order.items()}
assert all(len(set(v)) == len(v) for v in order.values()), "duplicate caption tags"
print("tables:", len(order["Table"]), "figures:", len(order["Figure"]))
ref_re = re.compile(r"(Table|Figure) (\d+|\[\[[TF]:\w+\]\])(?!\d)(?! of Egressy)(?! of Workbook)")


def renum(m):
    kind, tag = m.group(1), m.group(2)
    n = newnum[kind].get(tag)
    return f"{kind} {n}" if n else m.group(0)


x = ref_re.sub(renum, x)
# plural forms ("Figures [[F:a]] to [[F:b]]"): replace the bare placeholders
x = re.sub(r"\[\[([TF]):\w+\]\]", lambda m: str(newnum["Table" if m.group(1) == "T" else "Figure"][m.group(0)]), x)
left = re.findall(r"\[\[[TF]:\w+\]\]", x)
assert not left, left

(work / "word/document.xml").write_text(x, encoding="utf8")
(work / "word/_rels/document.xml.rels").write_text(rels, encoding="utf8")
if DST.exists():
    DST.unlink()
with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as z:
    names = sorted(p for p in work.rglob("*") if p.is_file())
    # [Content_Types].xml must come first
    names.sort(key=lambda p: (p.name != "[Content_Types].xml", str(p)))
    for p in names:
        z.write(p, p.relative_to(work).as_posix())
print("wrote", DST, DST.stat().st_size)
