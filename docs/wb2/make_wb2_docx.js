// Builds docs/wb2/Workbook2_Team5.docx from the repo's own numbers.
//   NODE_PATH=<dir with node_modules/docx> node docs/wb2/make_wb2_docx.js
// Figures come from scripts/make_wb2_figures.py (docs/wb2/figures/*.png); the GIN numbers are read from results/runs/gin_repro/seed_1/metrics.json.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, Footer, AlignmentType, HeadingLevel,
  BorderStyle, WidthType, ShadingType, LevelFormat, PageNumber, PageBreak,
} = require("docx");

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = path.join(__dirname, "figures");
const M = JSON.parse(fs.readFileSync(path.join(ROOT, "results/runs/gin_repro/seed_1/metrics.json"), "utf8"));
const FONT = "Arial";
const INK = "1D2733";
const HEAD = "E8EEF6";
const W = 9360; // text width (US Letter, 1 inch margins)

// ---------- helpers ----------
function runs(text, o = {}) {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/).filter(Boolean).map((t) => {
    if (t.startsWith("**")) return new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, size: o.size, italics: o.italics, color: o.color });
    if (t.startsWith("`")) return new TextRun({ text: t.slice(1, -1), font: "Courier New", size: (o.size || 21) - 2, color: o.color });
    return new TextRun({ text: t, font: FONT, size: o.size, italics: o.italics, bold: o.bold, color: o.color });
  });
}
const P = (t, o = {}) => new Paragraph({ children: runs(t, o), spacing: { after: o.after ?? 120, line: 264 }, alignment: o.align || AlignmentType.LEFT, keepNext: o.keepNext });
const Hint = (t) => new Paragraph({ children: runs(t, { italics: true, size: 19, color: "555E6B" }), spacing: { after: 100 } });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT })] });
const Owner = (t) => new Paragraph({ children: runs(t, { italics: true, size: 18, color: "555E6B" }), spacing: { after: 100 } });
const Bullet = (t, o = {}) => new Paragraph({ numbering: { reference: "bul", level: 0 }, children: runs(t, o), spacing: { after: 60, line: 259 } });
const Num = (t) => new Paragraph({ numbering: { reference: "num", level: 0 }, children: runs(t), spacing: { after: 60, line: 259 } });
const Caption = (t) => new Paragraph({ children: runs(t, { italics: true, size: 18, color: "555E6B" }), alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 } });

const thin = { style: BorderStyle.SINGLE, size: 4, color: "B9C2CE" };
const borders = { top: thin, bottom: thin, left: thin, right: thin };
function cell(text, w, o = {}) {
  const lines = String(text).split("\n");
  return new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: o.head ? { fill: HEAD, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: lines.map((l) => new Paragraph({ children: runs(l, { size: o.size || 17, bold: o.head }), spacing: { after: 0, line: 245 } })),
  });
}
function T(headers, rows, widths, o = {}) {
  const sum = widths.reduce((a, b) => a + b, 0);
  if (sum !== W || widths.length !== headers.length) console.warn('table width/columns check:', headers[0], sum, widths.length, headers.length);
  return new Table({
    width: { size: sum, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, i) => cell(h, widths[i], { head: true, size: o.size })) }),
      ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], { size: o.size })) })),
    ],
  });
}
const Gap = (n = 120) => new Paragraph({ children: [], spacing: { after: n } });
function pngSize(file) { const b = fs.readFileSync(file); return [b.readUInt32BE(16), b.readUInt32BE(20)]; }
function Fig(name, widthIn, caption) {
  const f = path.join(FIG, name);
  const [w, h] = pngSize(f);
  const pw = Math.round(widthIn * 96), ph = Math.round((pw * h) / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 }, children: [new ImageRun({ type: "png", data: fs.readFileSync(f), transformation: { width: pw, height: ph }, altText: { title: name, description: caption, name } })] }),
    Caption(caption),
  ];
}
const TCap = (t) => new Paragraph({ children: runs(t, { italics: true, size: 18, color: "555E6B" }), alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 } });

// ---------- numbers ----------
const pe = M.per_epoch;
const pct = (x) => (x * 100).toFixed(1) + "%";
const sel = M.official_rule;
const last10 = pe.slice(-10);
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const sd = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) ** 2))); };
const keyEpochs = [1, 5, 10, 15, 20, 25].map((n) => pe[n - 1]);

const RAWMAN = JSON.parse(fs.readFileSync(path.join(ROOT, "manifests/HI-Medium_manifest.json"), "utf8"));
const sha = (f) => RAWMAN.files.find((x) => x.file === f).sha256.slice(0, 16);
const C = []; // children

// ---------- title ----------
const titleLine = (t, size, bold = true, after = 80) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after }, children: [new TextRun({ text: t, font: FONT, size, bold })] });
C.push(new Paragraph({ spacing: { before: 600 }, children: [] }));
C.push(titleLine("DATA 298A MSDA Project I", 30));
C.push(titleLine("Workbook 2", 30));
C.push(titleLine("Team 5 (Group 5): FedShield, Federated AML Triage for Cross-Branch Structuring", 22, true, 100));
C.push(titleLine("Kavya Ayyappan, Sree Datta Bachampally, Jaswanth Krishna Akula, Karthik Pragada, Praveen Seera", 21, false, 100));
C.push(titleLine("November 11, 2026", 22, true, 280));

C.push(P("**Section owners (Linear).** Each section names its Linear issue. Sections 3.1 to 3.6 are owned by the teammates shown; their text here is a complete draft built from the repository so that every number can be traced to a file, and the owners confirm or edit it. Sections 4.1 to 4.5 and the references were drafted by Karthik Pragada (298-31 to 298-36, assembly 298-30).", { size: 19 }));
C.push(T(["Section", "Linear issue", "Owner of record", "Status"], [
  ["3.1 Data Process", "298-18", "Kavya Ayyappan", "In Progress"],
  ["3.2 Data Collection", "298-19", "Kavya Ayyappan", "In Progress"],
  ["3.3 Data Pre-processing", "298-20", "Sree Datta Bachampally", "In Progress"],
  ["3.4 Data Transformation", "298-21", "Sree Datta Bachampally", "In Progress"],
  ["3.5 Data Preparation", "298-22", "Jaswanth Krishna Akula", "In Progress"],
  ["3.6 Data Statistics", "298-23", "Praveen Seera", "In Progress"],
  ["4.1 Model Proposals", "298-31", "Karthik Pragada", "In Progress"],
  ["4.2 Model Supports", "298-32", "Karthik Pragada", "In Progress"],
  ["4.3 Model Comparison and Justification", "298-33", "Karthik Pragada", "In Progress"],
  ["4.4 Model Evaluation Methods", "298-34", "Karthik Pragada", "In Progress"],
  ["4.5 Model Validation and Evaluation", "298-35", "Karthik Pragada", "Backlog (DATA 298B)"],
  ["References; assembly", "298-36; 298-30", "Karthik Pragada", "In Progress"],
], [3200, 1500, 2800, 1860]));
C.push(Gap(140));
C.push(P("**Scope update since Workbook 1.** The team froze one dataset, IBM AMLworld **AML-HI-Medium** (31,898,238 transactions, 35,230 laundering transactions, 2,756 laundering schemes), in place of AML Small HI plus AMLSim. AML Small HI holds only 5,177 laundering transactions in about 370 schemes, too few to train and fairly test four models, and the AMLworld variants are separate simulated worlds that cannot be pooled without breaking the published baseline. The published GIN target therefore moves from the Small HI value (28.70 ± 1.13) to the Medium HI value (42.20 ± 0.44), both from Table 2 of Egressy et al. [2]. The decision is recorded as D0 in `docs/decisions.md`. The university GPU in use is an NVIDIA RTX 5090 (32 GB), not the RTX 4090 named in Workbook 1.", { size: 19 }));
C.push(new Paragraph({ children: [new PageBreak()] }));

// =============== 3 DATA ENGINEERING ===============
C.push(H1("3  Data Engineering"));

// ---- 3.1
C.push(H2("3.1  Data Process"));
C.push(Hint("Describe the process and steps of collecting raw datasets as well as preparing training, validation and test datasets for data analytics and machine learning."));
C.push(Owner("Linear 298-18 (owner of record: Kavya Ayyappan)"));
C.push(P("The data process turns three immutable raw files into one frozen, versioned dataset that every model reads. Figure 1 shows the stages; Table 1 lists each step with the script that performs it and the check that must pass before the next step runs. The whole chain is automated as the Airflow DAG `fedshield_eda` (20 tasks), which stops at the first failing check."));
C.push(...Fig("fig_pipeline.png", 6.5, "Figure 1. Data process from raw files to training, validation and test sets. Source: scripts/make_wb2_figures.py."));
C.push(T(["#", "Step", "Tool or script", "Output", "Check that gates the next step"], [
  ["1", "Collect raw files", "Download from the IBM AML-Data release", "HI-Medium_Trans.csv, _accounts.csv, _Patterns.txt (read-only)", "File size, line count and SHA-256 recorded in manifests/HI-Medium_manifest.json"],
  ["2", "Validate raw files", "scripts/pipeline_checks.py raw (Airflow: check_raw_files)", "Pass or fail", "Every file matches its manifest"],
  ["3", "Pre-process", "scripts/build_data.py (DuckDB)", "Cleaned Parquet: transactions, accounts, schemes", "31,898,238 rows in = out; every scheme line matches exactly one transaction"],
  ["4", "Transform and prepare", "scripts/build_v1.py + configs/data_hi-medium-v1.yaml", "hi-medium-v1: 6 Parquet files (1.46 GB)", "11 hard leakage and integrity checks; byte-identical on rebuild"],
  ["5", "Verify and describe", "scripts/run_eda.py (11 sections), scripts/verify_eda.py", "results/eda/HI-Medium/*", "96 of 96 independent checks recomputed from the raw files"],
  ["6", "Publish", "GitHub release hi-medium-v1 (private)", "Parquet files + manifest with SHA-256", "Checksums match after download"],
  ["7", "Build model inputs", "scripts/make_multignn_input.py; model views", "formatted_transactions.csv for GIN; other views from hi-medium-v1", "Adapter equals the official formatter on 300,000 real rows (0 mismatches)"],
], [380, 1350, 2150, 2300, 3180], { size: 16 }));
C.push(TCap("Table 1. Data process steps, tools, outputs and gates."));
C.push(P("**Training, validation and test sets.** Two splits are produced from the same frozen data. (A) The **FedShield split** is used by the four proposed models: laundering schemes that share accounts are grouped, the groups are assigned at random with a fixed seed (42) to train, validation and test (about 60/20/20), and negative cases are drawn inside each split, so no scheme, account of a positive case or transaction appears in two splits (Sections 3.4 and 3.5). (B) The **paper split** is used only to reproduce GIN: the official Multi-GNN code divides the 28 days at whole-day boundaries, giving 61.09% of transactions for training (Sep 1 to 9), 17.31% for validation (Sep 10 to 13) and 21.60% for testing (Sep 14 to 28)."));
C.push(P("**Where the data live.** The raw files and the processed Parquet files are too large for Git. They are stored as assets of private GitHub releases (`hi-medium-v1`, `gin-input-v1`), with the manifest, the configuration and all scripts in the repository, so a teammate can rebuild or download exactly the same bytes. This replaces the shared Google Drive named in Workbook 1."));

// ---- 3.2
C.push(H2("3.2  Data Collection"));
C.push(Hint("Describe the sources, parameters and quantity of raw datasets; collect sufficient raw datasets; present samples from raw datasets."));
C.push(Owner("Linear 298-19 (owner of record: Kavya Ayyappan)"));
C.push(P("**Source.** The data come from the IBM AMLworld release (Altman et al. [1]; files at github.com/IBM/AML-Data [4], data under CDLA-Sharing-1.0). AMLworld is a synthetic financial-transaction world produced by an agent-based simulator with eight laundering patterns; it contains no real customers. The three HI-Medium files were downloaded on November 5, 2026 and are never modified."));
C.push(T(["File", "Content", "Size (bytes)", "Lines", "SHA-256 (first 16)"], [
  ["HI-Medium_Trans.csv", "One row per transaction", "3,031,783,420", "31,898,239", sha("HI-Medium_Trans.csv")],
  ["HI-Medium_accounts.csv", "Bank, account, entity of each account", "145,008,642", "2,087,787", sha("HI-Medium_accounts.csv")],
  ["HI-Medium_Patterns.txt", "The 2,756 laundering schemes with their transactions", "2,279,574", "31,011", sha("HI-Medium_Patterns.txt")],
], [2300, 2900, 1400, 1100, 1660], { size: 16 }));
C.push(TCap("Table 2. Raw files (header lines included in line counts). Full checksums are in manifests/HI-Medium_manifest.json."));
C.push(P("**Parameters.** The transaction file has 11 columns: Timestamp, From Bank, Account, To Bank, Account (second occurrence, the receiver), Amount Received, Receiving Currency, Amount Paid, Payment Currency, Payment Format and Is Laundering. Timestamps have minute resolution and cover 2022-09-01 00:00 to 2022-09-28 15:58. There are 15 currencies and 7 payment formats (Cheque, Credit Card, ACH, Cash, Reinvestment, Wire, Bitcoin). The simulator parameters are fixed by IBM; the team did not generate or alter any data."));
C.push(P("**Quantity and sufficiency.** 31,898,238 transactions among 2,077,023 distinct (bank, account) pairs, 668,138 entities and 122,333 banks; 35,230 are labelled laundering (0.1104%, matching the 0.11% in Table 4 of Egressy et al. [2]); 2,756 laundering schemes, 322 to 369 of each of the eight types. This gives 1,636, 546 and 539 positive cases for training, validation and test, enough for a model comparison with confidence intervals (limits are discussed in Section 3.6)."));
C.push(P("**Samples from the raw files.**", { keepNext: true }));
C.push(T(["Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received", "Receiving Currency", "Payment Format", "Is Laundering"], [
  ["2022-09-01 00:17", "020", "800104D70", "020", "800104D70", "6794.63", "US Dollar", "Reinvestment", "0"],
  ["2022-09-01 00:02", "03196", "800107150", "03196", "800107150", "7739.29", "US Dollar", "Reinvestment", "0"],
  ["2022-09-01 00:17", "01208", "80010E430", "01208", "80010E430", "1880.23", "US Dollar", "Reinvestment", "0"],
  ["2022-09-01 00:03", "01208", "80010E650", "020", "80010E6F0", "73966883.00", "US Dollar", "Cheque", "0"],
], [1250, 830, 1040, 800, 1040, 1150, 1100, 1180, 970], { size: 15 }));
C.push(TCap("Table 3. First rows of HI-Medium_Trans.csv (the Amount Paid and Payment Currency columns are omitted for width)."));
C.push(P("**Accounts and patterns files.**", { keepNext: true }));
C.push(T(["Bank Name", "Bank ID", "Account Number", "Entity ID", "Entity Name"], [
  ["China Bank #561", "53267", "817D00980", "2AA1F24F180", "Corporation #183669"],
  ["Spain Bank #18657", "316997", "808BB2280", "2AA1EEB8540", "Partnership #193780"],
  ["First Bank of Helena", "339367", "8505ED380", "2AA206D7790", "Sole Proprietorship #4078"],
], [2200, 1100, 1900, 1800, 2360], { size: 16 }));
C.push(TCap("Table 4. First rows of HI-Medium_accounts.csv."));
C.push(P("The patterns file lists each scheme as a block. The first block is a STACK of six transfers: `BEGIN LAUNDERING ATTEMPT - STACK`, then lines such as `2022/09/01 05:14,00952,8139F54E0,0111632,8062C56E0,5331.44,US Dollar,5331.44,US Dollar,ACH,1`, then an end marker."));

// ---- 3.3
C.push(H2("3.3  Data Pre-processing"));
C.push(Hint("Pre-process collected raw datasets based on cleaning and validation tools; present samples from pre-processed datasets."));
C.push(Owner("Linear 298-20 (owner of record: Sree Datta Bachampally)"));
C.push(P("Pre-processing uses DuckDB, which reads the 3 GB CSV in parallel and writes typed Parquet, with checks written in SQL and Python (`scripts/build_data.py`, `src/fedshield/data/clean.py`, `patterns.py`). Nothing is dropped: the cleaned table has exactly the 31,898,238 input rows. The rules below were fixed by the exploratory analysis and are logged in `docs/decisions.md`."));
C.push(T(["Issue found in the raw data", "Rule applied", "Result"], [
  ["Bank codes are zero-padded inconsistently ('010' vs '0010'); the same bank would look like two", "Strip leading zeros into `from_bank_id` / `to_bank_id` (R1)", "122,333 banks; every (bank, account) pair resolves to an accounts row"],
  ["24 account numbers exist under two different banks", "Account identity is the pair (bank_id, account_number) (R2)", "2,077,023 distinct accounts used by transactions"],
  ["Up to 44,215 transfers share one minute (25,265 such minutes)", "Order by the transaction row number inside a minute (R3)", "Deterministic event order"],
  ["Scheme transactions appear in a separate patterns file", "Parse the BEGIN/END blocks and link each line to exactly one transaction", "2,756 schemes; 22,743 lines matched; 0 unmatched, 0 duplicated"],
  ["The raw CSV has no types, and the receiver column is also called 'Account'", "Explicit types (TIMESTAMP, DOUBLE, integer labels); sender and receiver columns named explicitly", "0 bad timestamps, 0 bad amounts, 0 null values"],
  ["20 exact repeated rows", "Kept (they are separate simulator events)", "No rows lost"],
], [3500, 3100, 2760], { size: 16 }));
C.push(TCap("Table 5. Cleaning and validation rules. Evidence: results/eda/HI-Medium/findings.json and column_quality_transactions.csv."));
C.push(P("Further validation shows that 2,561,860 transfers (8.0%) go from an account to itself and 485,144 are cross-currency; amounts are equal whenever the two currencies are equal. 15 currencies have scales from 1e-6 to 8.2e12, so amounts are normalised per currency before modelling (R5). The 96 independent checks of `scripts/verify_eda.py` recompute these figures from the raw files with separate code and all pass."));
C.push(P("**Samples from the pre-processed table** (`transactions_v1.parquet`, same rows as Table 3 plus a scheme):", { keepNext: true }));
C.push(T(["txn_id", "timestamp", "from_bank", "from_bank_id", "sender_account", "to_bank_id", "amount_received", "currency", "format", "is_laundering"], [
  ["4", "2022-09-01 00:03", "01208", "1208", "80010E650", "20", "73,966,883.00", "US Dollar", "Cheque", "0"],
  ["225,337", "2022-09-01 05:14", "00952", "952", "8139F54E0", "111,632", "5,331.44", "US Dollar", "ACH", "1"],
  ["225,338", "2022-09-03 13:09", "0111632", "111,632", "8062C56E0", "8,456", "5,602.59", "US Dollar", "ACH", "1"],
], [700, 1250, 800, 850, 1100, 850, 1250, 900, 750, 910], { size: 15 }));
C.push(TCap("Table 6. Pre-processed rows. Rows 2 and 3 are the first two transfers of the STACK scheme shown in Section 3.2: bank codes are now integers that join to the accounts table."));

// ---- 3.4
C.push(H2("3.4  Data Transformation"));
C.push(Hint("Transform pre-processed datasets to desired formats based on tools and scripts; present samples from transformed datasets."));
C.push(Owner("Linear 298-21 (owner of record: Sree Datta Bachampally)"));
C.push(P("Transformation (`scripts/build_v1.py`, modules in `src/fedshield/data/`) adds the columns that the models and the federated setting need, and stores everything as Parquet. The build is deterministic: negative sampling is seeded per task, row order is fixed and floating-point sums use an ordered aggregate, so two independent builds produced byte-identical files (R13)."));
C.push(T(["Transformation", "Tool", "Columns produced"], [
  ["**Pseudo-branch clients.** Banks are grouped into 3 region groups using the country in the bank name: US-domestic (42,621 banks), Europe (36,740), RestOfWorld (42,972). A transaction belongs to its sender's client.", "branches.py (D1)", "from_client, to_client, cross_client"],
  ["**Tokenisation.** Each account becomes SHA-256(salt, bank_id, account) cut to 20 hex characters. The salt is kept outside the repository; only its fingerprint is in the manifest.", "tokenize.py (R11)", "sender_tok, receiver_tok"],
  ["**Integer indexes** for graph models.", "build_v1.py", "sender_aid, receiver_aid, from_bank_idx, to_bank_idx"],
  ["**Labels and schemes.** Each laundering row is marked as part of a scheme (22,743 rows), isolated laundering (12,487 rows, no pattern) or normal.", "patterns.py", "label_kind, scenario_id, group_id"],
  ["**Period.** Transactions from 2022-09-17 on form an artificial tail (6,987 rows, 58.5% laundering) and are flagged.", "build_v1.py (R4, R8)", "period (dense or tail)"],
  ["**Splits and cases** (Section 3.5).", "cases.py, leakage.py", "split_fedshield, cases.parquet, case_transactions.parquet"],
  ["**GIN input.** The official Multi-GNN format: integer node ids by first appearance, timestamps as seconds since the first midnight, amounts printed to 6 decimals, sorted by time.", "make_multignn_input.py", "formatted_transactions.csv (31,898,238 rows, 2,077,023 nodes, SHA-256 ab727cb6...)"],
], [5100, 1700, 2560], { size: 16 }));
C.push(TCap("Table 7. Transformations. The GIN adapter matches the official script on 300,000 real raw rows with 0 mismatching values (baselines/verify_adapter.py)."));
C.push(P("**Samples from the transformed table** (the same three transactions):", { keepNext: true }));
C.push(T(["txn_id", "sender_tok", "sender_aid", "receiver_aid", "from_bank_idx", "from_client", "to_client", "cross_client", "label_kind", "scenario_id", "period"], [
  ["4", "76245734...", "276,578", "723,098", "1,428", "0", "0", "False", "normal", "-", "dense"],
  ["225,337", "bfe48978...", "2,065,644", "74,852", "122,284", "0", "0", "False", "scenario", "1", "dense"],
  ["225,338", "caefc901...", "74,852", "2,037,906", "289", "0", "0", "False", "scenario", "1", "dense"],
], [700, 1050, 900, 900, 900, 760, 760, 820, 900, 820, 850], { size: 14 }));
C.push(TCap("Table 8. Transformed rows (token cut to 8 characters). Client 0 is US-domestic."));

// ---- 3.5
C.push(H2("3.5  Data Preparation"));
C.push(Hint("Prepare training, validation and test datasets from transformed datasets; present samples from prepared datasets."));
C.push(Owner("Linear 298-22 (owner of record: Jaswanth Krishna Akula)"));
C.push(P("The models are evaluated on **cases**. A positive case is one laundering scheme (2,721 of the 2,756 schemes; 35 lie entirely in the artificial tail and have no case, and 703 are truncated to the dense period). A negative case is a benign neighbourhood of ACH transactions, matched to a positive case of the same split on number of transactions, accounts, banks and duration, 100 negatives per positive (272,100 in total). A case score is an aggregate of its transaction scores."));
C.push(P("**Split design.** Schemes that share an account are linked into 1,129 groups; the largest group alone holds 449 schemes (16%). Whole groups are assigned at random with a fixed seed, with the largest group pinned to training, and each negative's seed transaction is drawn within 12 hours of its template scheme, so positives and negatives cover the same days. A first design that split groups forward in time was built and rejected: the artificial cutoff truncated 60% of the test positives against 13% in validation, which made validation a poor guide to test. The final truncated shares are 24.8%, 27.5% and 27.3%. Time generalisation is instead tested through the paper split used for GIN."));
C.push(T(["Split", "Positive cases", "Negative cases", "Scheme groups", "All transactions", "Laundering transactions", "Truncated positives"], [
  ["train", "1,636", "163,600", "524", "18,123,266", "19,858", "406 (24.8%)"],
  ["validation", "546", "54,600", "316", "6,947,640", "8,038", "150 (27.5%)"],
  ["test", "539", "53,900", "280", "6,827,332", "7,334", "147 (27.3%)"],
], [1100, 1250, 1250, 1200, 1500, 1560, 1500], { size: 16 }));
C.push(TCap("Table 9. Prepared splits (FedShield split). Source: results/eda/HI-Medium/split_summary.csv. All eight scheme types occur in every split."));
C.push(P("**Leakage control.** The build fails unless 11 hard checks pass, and all do: each scheme and each group sits in exactly one split; positive-case accounts are shared by no two splits; negatives contain no laundering or scheme transaction; no transaction belongs to cases of two splits; no tail transaction is in any case; transactions of a scheme's accounts inherit its group's split; and the negatives lie inside their split's time range. Informational: 491 entities own accounts in positive cases of more than one split."));
C.push(P("**Samples from the prepared data** (`cases.parquet`):", { keepNext: true }));
C.push(T(["case_id", "label", "split", "scheme type", "n_txn", "duration_h", "n_accounts", "n_banks", "n_clients"], [
  ["P00006", "1", "train", "BIPARTITE", "8", "53.3", "16", "14", "3"],
  ["P00007", "1", "test", "CYCLE", "8", "67.3", "8", "8", "3"],
  ["N000000", "0", "train", "-", "1", "0.0", "2", "2", "1"],
  ["N000001", "0", "train", "-", "12", "172.3", "13", "13", "2"],
], [1100, 800, 900, 1500, 800, 1100, 1100, 1000, 1060], { size: 16 }));
C.push(TCap("Table 10. Prepared cases (P = positive, N = matched negative). Each case links to its transactions in case_transactions.parquet (1,876,432 rows)."));

// ---- 3.6
C.push(H2("3.6  Data Statistics"));
C.push(Hint("Summarize data preparation results, including raw, pre-processed, transformed and prepared datasets; statistically present the results in visualization formats."));
C.push(Owner("Linear 298-23 (owner of record: Praveen Seera)"));
C.push(T(["Stage", "Artifact", "Rows", "Size", "Note"], [
  ["Raw", "3 IBM files", "31,898,238 transactions; 2,087,786 accounts; 2,756 schemes", "3.18 GB", "Immutable, SHA-256 verified"],
  ["Pre-processed", "Cleaned Parquet (interim)", "same counts (0 rows lost)", "not published", "Bank ids fixed, schemes linked"],
  ["Transformed", "transactions_v1, accounts_v1, scenarios_v1, bank_clients", "31,898,238; 2,087,786; 2,756; 122,333", "1.45 GB", "Clients, tokens, indexes, labels, period"],
  ["Prepared", "cases, case_transactions", "274,821 cases (2,721 positive); 1,876,432 case-transaction links", "12.2 MB", "Group-aware splits; leakage checks green"],
  ["Frozen total", "hi-medium-v1 (6 files)", "-", "1.46 GB", "Manifest SHA-256; GitHub release"],
], [1250, 2250, 3000, 1000, 1860], { size: 16 }));
C.push(TCap("Table 11. Summary of the four dataset stages (manifests/hi-medium-v1_manifest.json)."));
C.push(P("**Class balance and time.** Laundering is rare (0.1104% of transactions) and the data hold a time artifact that shapes every later decision. Normal traffic runs at 0.8 to 4.5 million transactions a day until September 16, then collapses to 2,020 on September 17. From that day only 6,987 transactions remain and 58.5% of them are laundering (Figure 2). This tail contains 4,084 laundering rows (11.6% of all) and touches 738 schemes, so the models use no absolute-time feature (R4) and the case benchmark uses only the dense period (R8)."));
C.push(...Fig("fig_stats_time.png", 6.0, "Figure 2. Daily transactions (log scale) and daily laundering share. Source: scripts/make_wb2_figures.py from results/eda/HI-Medium/daily_activity.csv."));
C.push(P("**Prepared sets and clients.** Figure 3 shows the positive cases per split, the eight scheme types (322 to 369 schemes each, so the types are balanced) and the laundering rate of each pseudo-branch client: 0.124% in US-domestic, 0.128% in Europe and 0.073% in RestOfWorld, so the clients are not identically distributed, which is a realistic test for federated learning. Laundering is 3.6 times more likely to cross client boundaries than normal traffic (43.4% against 12.1%); a random grouping would give only 1.1 times."));
C.push(...Fig("fig_stats_prepared.png", 6.5, "Figure 3. Prepared sets and clients. Source: scripts/make_wb2_figures.py from results/eda/HI-Medium/split_summary.csv, scenario_types.csv and clients_region_groups.csv."));
C.push(T(["Payment format", "Transactions", "Laundering", "Laundering rate"], [
  ["ACH", "3,868,410", "30,746", "0.795%"], ["Cheque", "12,280,058", "2,220", "0.018%"], ["Credit Card", "8,777,816", "1,354", "0.015%"],
  ["Cash", "3,217,531", "666", "0.021%"], ["Bitcoin", "689,038", "244", "0.035%"], ["Reinvestment", "1,945,611", "0", "0%"], ["Wire", "1,119,774", "0", "0%"],
], [2700, 2200, 2000, 2460], { size: 16 }));
C.push(TCap("Table 12. Laundering by payment format. 87% of laundering rows are ACH; every scheme transaction is ACH except 3, so payment format is the largest single-column shortcut (6.5 times lift) and every model is also run without it (R6)."));
C.push(P("**Graph structure.** The 31.9 million transfers form a graph of 2,077,023 accounts and 4,476,959 distinct directed pairs, so 86% of edges repeat an earlier pair. The giant component holds 77.6% of the accounts. The median degree is 3, but one account sends 1,076,979 transfers, so graph models must sample neighbours (R15). The 41,857 accounts involved in laundering average an out-degree of 98.7 against 13.6 for the rest."));
C.push(P("**Honest limits.** A gradient-boosting classifier that sees only the shape of a case (transactions, accounts, banks, duration, cross-client spread) reaches 0.636 AUPRC on the test cases, 64 times the 0.0099 base rate, and cross-client spread alone reaches 0.219 (22 times). Part of this is genuine scheme structure and part is that negatives are random benign neighbourhoods rather than hard decoys, so every model must be compared with these baselines (R12). Matching is also imperfect: 35% of negatives missed the matching tolerance. Regions come from bank names in a synthetic dataset, and the 12,487 isolated laundering transactions are outside the case benchmark and are evaluated at transaction level only."));

// ---- 3.6 continued: exploratory data analysis
C.push(H3("Exploratory data analysis (automated and independently verified)"));
C.push(P("The exploratory analysis answers eleven questions about the data before any model is built, and each answer fixed a decision. It is run by `scripts/run_eda.py`, one section at a time; each section writes its own JSON file and the merge step combines them into `results/eda/HI-Medium/findings.json`. An 18-chart walkthrough notebook (`notebooks/02_hi-medium_eda_walkthrough.ipynb`, with an HTML copy) shows the same results cell by cell for review. Table 13 summarises the sections."));
C.push(T(["Section", "Question", "Key finding", "Decision it fixed"], [
  ["integrity", "Are the files complete and consistent?", "31,898,238 rows, none lost; 0 bad timestamps, amounts or labels; 20 repeated rows; up to 44,215 transfers in one minute", "Order ties by row number (R3)"],
  ["quality", "Which columns need repair?", "Bank codes padded inconsistently; 24 account numbers under two banks", "Canonical bank ids and (bank, account) keys (R1, R2)"],
  ["labels", "How do labels relate to schemes?", "22,743 of 35,230 laundering rows belong to 2,756 schemes (all ACH except 3); 12,487 are isolated and form 7,833 connected groups", "Case = scheme; isolated rows reported separately (D2)"],
  ["leakage", "Does one column give the answer away?", "Payment format 6.5 times the base rate, amount bin within currency 4.4, receiving bank 1.9, sending bank 1.4, hour 1.4, currency 1.2; the rest about 1.0", "Run every model without payment format too (R6)"],
  ["entities", "How are accounts, entities and banks linked?", "2,087,786 accounts, 668,138 entities, 122,333 banks; 41,857 laundering accounts, 99.4% of them also have normal activity; 22,193 entities own both laundering and clean accounts", "Tokenise (bank, account), not entities (R11)"],
  ["branches", "How should pseudo-branches be formed?", "Region groups: 12.1% of transfers cross clients, 43.4% of laundering (3.6 times); random grouping 1.1 times", "Region-group clients (D1)"],
  ["regions", "Do the clients differ?", "Laundering rate 0.124%, 0.128% and 0.073% per client", "Clients are non-identical: a realistic federated test"],
  ["graph", "What does the transfer graph look like?", "86% of edges repeat a pair; giant component 77.6%; one account sends 1,076,979 transfers (Figure 5)", "Sample or cap neighbours (R15)"],
  ["amounts", "How are amounts distributed?", "15 currencies from 1e-6 to 8.2e12; laundering USD amounts concentrate between about $3,000 and $20,000 (Figure 4)", "Normalise per currency (R5)"],
  ["temporal", "Is there a time pattern?", "Volume collapses on Sep 17; the tail is 58.5% laundering (Figure 2)", "No absolute-time features; dense-period benchmark (R4, R8)"],
  ["scenarios", "How big are schemes and how do they overlap?", "Eight types, median 6 transactions (90th percentile 19, maximum 32); 1,041 accounts shared by schemes; 1,129 groups, the largest holding 449 schemes", "Group-aware random split (D5)"],
], [1050, 2000, 4260, 2050], { size: 14 }));
C.push(TCap("Table 13. The eleven EDA sections. Source: results/eda/HI-Medium/findings.json and docs/eda_findings_hi-medium.md."));
C.push(P("**Amounts and the reporting threshold.** The project topic is structuring, the splitting of amounts to stay under a reporting limit, so the analysis looked for bunching just below $10,000. There is none: 3.74% of laundering transfers fall between $9,000 and $10,000 against 0.91% of normal ones, but the band just above the limit is enriched in the same way (3.32% against 0.81% between $10,000 and $11,000). AMLworld has no scheme named structuring, so the project treats fan-out, fan-in, scatter-gather and gather-scatter schemes as an operational proxy and reports it as such (D3). Figure 4 shows that laundering amounts form a narrow peak where normal amounts spread over many orders of magnitude."));
C.push(...Fig("fig_eda_amounts.png", 4.9, "Figure 4. USD payment amount (log10), each class normalised. Source: scripts/run_eda.py (section amounts), results/eda/HI-Medium/usd_amount_hist.png."));
C.push(...Fig("fig_eda_degree.png", 6.3, "Figure 5. Out-degree and in-degree distributions of the 2,077,023 accounts. Source: scripts/run_eda.py (section graph), results/eda/HI-Medium/degree_distribution.png."));
C.push(P("**Automation.** The Airflow DAG `fedshield_eda` (Figure 6) runs the whole analysis and stops at the first failing gate. It checks the raw files against their SHA-256 manifest, builds the interim and frozen datasets, runs the eleven sections (at most two at a time, because the graph sections need about 10 GB of memory), merges the findings, runs the verification, and renders the notebook. An optional task rebuilds the frozen dataset and compares checksums (about 15 minutes); the earlier manual comparison of two independent builds was byte-identical. A complete test run (`airflow dags test fedshield_eda`) succeeded on all 20 tasks, and the pipeline report records 96 of 96 checks, 18 charts and 0 notebook errors. The DAG calls the project's existing scripts and contains no analysis code itself, so each step also runs on its own, for example `python scripts/run_eda.py --dataset HI-Medium graph`."));
C.push(...Fig("fig_eda_dag.png", 6.4, "Figure 6. Automated EDA pipeline. Source: scripts/make_wb2_figures.py; DAG definition airflow/dags/fedshield_eda_dag.py."));
C.push(P("**Independent verification.** A second script, `scripts/verify_eda.py`, recomputes 96 of the quoted numbers from the raw files by separate code (SQL on the raw CSV, its own pattern-file parser, a pure-Python union-find for scheme groups and a group-weighted AUPRC) and compares them with the stored results; the run exits with an error if any number differs, which stops the DAG. The checks cover integrity, schemes, groups, splits and the numbers quoted in the project documents. They are listed in `docs/eda_verification.md`."));

// =============== 4 MODEL DEVELOPMENT ===============
C.push(new Paragraph({ children: [new PageBreak()] }));
C.push(H1("4  Model Development"));

// ---- 4.1
C.push(H2("4.1  Model Proposals"));
C.push(Hint("Propose models to address targeted problems in detailed terms of concepts, features, model architectures, algorithms, etc."));
C.push(Owner("Linear 298-31 (Karthik Pragada)"));
C.push(P("The project targets one problem: **ranking cross-branch laundering cases for a human analyst under a fixed review budget, without pooling raw transaction records.** Five models address it from different angles. One is a reproduced published baseline and four are proposed models; all are trained and scored on the same data and protocol. Only GIN has been run so far (Section 4.4); the other four are designs whose implementation follows in DATA 298A and 298B."));
C.push(H3("Model 1: GIN, the published reference (reproduced)"));
C.push(P("**Concept.** A graph neural network whose message passing is as expressive as the Weisfeiler-Lehman test (Xu et al. [6]); Egressy et al. [2] adapt it to directed transaction multigraphs. Each transaction is an edge; the task is to classify edges as laundering or not. **Features.** Edge features: Timestamp, Amount Received, Received Currency and Payment Format (z-normalised); the node feature is a constant 1, so the model sees structure and edge attributes, not account identity. **Architecture.** Two GINE layers (GIN with edge features) with hidden size 66, an edge embedding, batch normalisation, and an edge classifier on the concatenated source node, destination node and edge embeddings (198 to 50 to 25 to 2); 38,535 parameters. **Algorithm.** Cross-entropy with class weights [1, 6.275], learning rate 0.0062, dropout 0.0098 and 0.105, batches of 8,192 edges, neighbour sampling of 100 per hop over 2 hops, up to 100 epochs. The authors' code (IBM Multi-GNN [11]) is used unmodified."));
C.push(H3("Model 2: Federated Temporal Transformer (the core proposed model)"));
C.push(P("**Concept.** Each branch client trains a compact Transformer encoder on its own time-ordered transaction sequences; the server only averages weights (FedAvg, McMahan et al. [5]), so raw records never leave a client. **Features.** Per account or per case, a sequence of transactions with log-amount (per currency), time since the previous transaction, payment format, currency, in or out direction, a flag for a counterparty bank in another client, and an embedding of the tokenised counterparty. **Architecture.** A 2 to 4 layer encoder with small hidden size, temporal and positional encoding, and pooling to a case score. **Algorithm.** Weighted or focal loss with balanced sampling for the 0.11% positive rate; local rounds of training, weighted averaging by sample count, evaluation of the global model on validation, checkpointing. A FedProx variant and a skewed-partition stress test measure sensitivity to non-identical clients. Each run is reported in three settings: local-only (lower bound), federated, and centralised (upper bound)."));
C.push(H3("Model 3: Temporal Graph Network"));
C.push(P("**Concept.** TGN (Rossi et al. [7]) keeps a memory vector per account that is updated by every timestamped event, so the representation of an account reflects its history. **Features.** The chronological stream of account-to-account events with amount, currency, format and tokenised ids. **Architecture.** Memory module, message function, memory updater and graph-attention embedding. **Algorithm.** Events are processed in time order in batches; scores come from the embeddings of the two accounts and the edge. A TGAT variant is piloted on validation only and the better one is frozen before testing. In the federated setting the memory of each client stays local and a remote account appears only as a token."));
C.push(H3("Model 4: Heterogeneous Graph Transformer"));
C.push(P("**Concept.** HGT (Hu et al. [8]) uses attention that depends on node and edge types, which suits a graph of accounts, transactions and branches. **Features.** Node types account, transaction and pseudo-branch; edge types sends, receives and belongs-to; transaction attributes as features. **Architecture.** Type-specific projections, relation-dependent attention and relative temporal encoding. **Algorithm.** Training on neighbour-sampled subgraphs around candidate accounts, because the full graph does not fit memory; each client holds its own subgraph and cross-client edges end at tokenised stubs."));
C.push(H3("Model 5: Self-supervised temporal graph autoencoder"));
C.push(P("**Concept.** A graph autoencoder (Kipf and Welling [9]) learns what normal behaviour looks like and flags what it cannot reconstruct, which needs no laundering labels. The proposed change is a time-aware encoder, because Kipf and Welling's model is static. **Features.** Normal transactions only for training: edge and attribute features plus time encoding. **Architecture.** Encoder to embeddings, decoder that reconstructs edges and attributes. **Algorithm.** Train on non-laundering activity; score a case by the aggregated reconstruction error; FedAvg of encoder and decoder. A stated limitation is that anomalous does not automatically mean laundering, so validity is checked on validation data first."));
C.push(P("**What is new.** To our knowledge, none of the papers surveyed in Workbook 1 combines branch-partitioned federated training, temporal and heterogeneous graph models and evaluation at a fixed analyst review budget. The Federated Temporal Transformer (a sequence model with a cross-client counterparty flag, trained under FedAvg) and the time-aware autoencoder (a temporal extension of a static model) are the two proposed contributions. They are the ones to test first against the shape-only baselines of Section 4.3, since a model shows behavioural value only by beating them."));

// ---- 4.2
C.push(H2("4.2  Model Supports"));
C.push(Hint("Describe the data analytics and machine learning platform, environment and tools to support the development and execution of each model; provide diagrams of supporting platform architecture, components, machine learning data flows, etc."));
C.push(Owner("Linear 298-32 (Karthik Pragada)"));
C.push(P("Development happens on team laptops (code, tests and small samples), while full-scale training runs on the university GPU lab. Figure 7 shows the layers of the platform and Figure 8 the data flow from the frozen dataset to evaluated models. Table 14 lists the environment actually used for the GIN run."));
C.push(...Fig("fig_architecture.png", 6.0, "Figure 7. Platform architecture. Source: scripts/make_wb2_figures.py."));
C.push(...Fig("fig_dataflow.png", 6.5, "Figure 8. Machine-learning data flow. Source: scripts/make_wb2_figures.py."));
C.push(T(["Component", "Specification", "Role"], [
  ["GPU machine", "Windows 11 Pro, Intel Core Ultra 9 285K (24 cores), 64 GB RAM, NVIDIA RTX 5090 (32 GB), 695 GB free disk", "All training runs; the run scripts refuse to start unless a CUDA operation really runs on the GPU"],
  ["Deep-learning stack", "Python 3.12.10, PyTorch 2.7.0 with CUDA 12.8 (required by the RTX 50 series), PyTorch Geometric 2.6.1 with pyg-lib 0.5.0, torch-scatter 2.1.2, torch-sparse 0.6.18", "GIN, TGN, HGT, autoencoder; neighbour sampling"],
  ["Reference code", "IBM Multi-GNN, commit 252b025 (Apache-2.0), vendored byte-identical with a provenance file", "The authors' own GIN implementation [11]"],
  ["Run scripts", "baselines/run_gin.py, run_seeds.py, fast_main.py, lab_run.ps1", "One run per seed; logs, metrics.json, checkpoint; parallel neighbour-sampling workers"],
  ["Data tools", "DuckDB, Parquet; project environment Python 3.13", "Build, EDA, model views"],
  ["Orchestration", "Apache Airflow 2.10.5 (own Python 3.12 environment), DAG fedshield_eda with 20 tasks and a 2-slot pool", "Automated, gated data pipeline and checks"],
  ["Quality", "pytest: 20 tests (data, cases, adapter, log parsing, run plumbing)", "Regression safety"],
  ["Collaboration", "Private GitHub repository and releases; Linear (cycles, blocking relations)", "Code, data versions, tracking"],
], [1700, 4300, 3360], { size: 16 }));
C.push(TCap("Table 14. Environment and tools."));
C.push(P("**Measured behaviour.** On the full graph, an epoch took 23.4 minutes with the authors' single-process neighbour sampler, which left the GPU at about 6% busy. Running the same unmodified code with 8 sampling workers for training and 2 for evaluation reduced the median epoch to 16.3 minutes (977.8 s), with about 20 GB of the 32 GB GPU memory in use. Roughly 9 of those 16 minutes are evaluation on the full validation and test graphs, so evaluation workers are the next lever. One run needs 25 to 30 GB of RAM, so runs go one at a time. A checkpoint is saved whenever validation F1 improves, so a run can be continued on another GPU."));
C.push(P("**Which environment supports which model.** GIN, TGN, HGT and the autoencoder run on PyTorch Geometric with neighbour sampling on the GPU machine. The Federated Temporal Transformer needs only PyTorch; the federated loop (server, three simulated clients, FedAvg, FedProx) is a custom PyTorch loop, with a logging wrapper that proves only weights and scalar metrics leave a client. Federation is simulated in one process; privacy holds by construction of the set-up and no formal guarantee such as differential privacy is claimed."));

// ---- 4.3
C.push(H2("4.3  Model Comparison and Justification"));
C.push(Hint("Compare models including targeted problems, features, approaches (statistics, machine learning, and deep learning), strengths and limitations; provide justifications for each model."));
C.push(Owner("Linear 298-33 (Karthik Pragada)"));
C.push(T(["Model", "Targeted problem", "Features", "Approach", "Strengths", "Limitations"], [
  ["Cross-client spread heuristic (reference)", "Is the case spread across branches?", "Number of clients touched", "Statistics", "Transparent; measures the pure cross-branch signal (test AUPRC 0.219)", "No behaviour; a floor, not a model"],
  ["Shape-descriptor gradient boosting (reference)", "Can case shape alone rank cases?", "Transactions, accounts, banks, duration, spread", "Machine learning", "Cheap; sets the bar models must beat (test AUPRC 0.636)", "Partly reflects how negatives were built"],
  ["GIN", "Edge classification on a pooled transaction graph", "Time, amount, currency, format", "Deep learning (GNN)", "Reproducible published baseline; expressive; 38,535 parameters", "Needs pooled data; uses absolute time, so it inherits the tail artifact"],
  ["Federated Temporal Transformer", "Rank cases from per-client sequences without pooling", "Amounts, time gaps, format, direction, cross-client flag, token", "Deep learning (sequence) + federated", "Keeps records local; models timing; simple to federate", "Weak on graph structure; non-identical clients"],
  ["TGN / TGAT", "Detect behaviour change over time", "Event stream with memory", "Deep learning (temporal GNN)", "Captures history and evolving links", "Memory grows with accounts; leakage risk if streams are split carelessly"],
  ["HGT", "Use typed entities and relations", "Account, transaction and branch nodes; typed edges", "Deep learning (heterogeneous GNN)", "Models branches explicitly; type-aware attention", "Heavy on memory; needs sampling and a typed schema"],
  ["Temporal graph autoencoder", "Find unusual activity without enough labels", "Normal-only transactions with time", "Deep learning, self-supervised", "No labels needed; complements supervised models", "Anomalous is not always laundering; scores need calibration"],
], [1350, 1450, 1500, 1250, 1900, 1910], { size: 14 }));
C.push(TCap("Table 15. Model comparison. The two reference rows follow rule R12 and use the numbers in Section 3.6."));
C.push(P("**Justification.** The set covers each way a cross-branch laundering signal can show itself. The two reference rows (statistics and classical machine learning) are included because case shape alone separates cases well (0.636 AUPRC); a deep model is worth its cost only if it beats them. GIN is the single published result on this dataset, so reproducing it validates the data pipeline and the training set-up before any new model is trusted. The Federated Temporal Transformer is the core model because it is the simplest design that satisfies the privacy requirement, it uses time directly and it is the model finished in DATA 298A. TGN adds memory of account history, HGT adds typed relations that include the branch, and the autoencoder adds a label-free view that stays useful when labelled cases are scarce. Weber et al. [10] showed that graph structure helps on a Bitcoin transaction graph, and Liu et al. [3] applied federated graph attention to AML, so each ingredient has precedent, while the combination under a fixed review budget does not."));

// ---- 4.4
C.push(H2("4.4  Model Evaluation Methods"));
C.push(Hint("Present evaluation methods and metrics for each model, e.g., accuracy, loss, ROC/AOC, MSRE, etc."));
C.push(Owner("Linear 298-34 (Karthik Pragada)"));
C.push(P("Accuracy is not reported, because a model that calls every transaction normal is 99.89% accurate. All models are scored with the same protocol and the six metrics in Table 16 (decision D7). A case-level score is the maximum, mean or top-k mean of its transaction scores, chosen on validation data only."));
C.push(T(["Metric", "Definition", "Why it is used", "Applies to"], [
  ["Case-level AUPRC", "Area under the precision-recall curve over ranked cases", "Robust to the 1% positive rate; main ranking metric", "All five models"],
  ["Minority-class F1", "F1 of the laundering class at the validation-chosen threshold", "Comparable with the published baseline", "All five models; the only metric reported for GIN so far"],
  ["Precision@budget", "Share of the top 1% ranked cases that are laundering (544 slots on the test pool of 54,439 cases; 0.5% and 2% as sensitivity)", "What an analyst with a fixed review capacity experiences", "All proposed models"],
  ["Recall (and recall@budget)", "Share of laundering cases found", "Missed laundering is the costly error", "All proposed models"],
  ["Calibration (ECE, reliability curve)", "Gap between predicted and observed rates", "Scores must be usable as risk levels", "All proposed models"],
  ["Latency (p50, p95)", "Time to score one case", "Operational feasibility", "All proposed models"],
  ["Training loss and validation curve", "Loss per epoch or round; F1 per epoch", "Diagnose convergence and overfitting", "All models"],
], [1900, 3400, 2500, 1560], { size: 16 }));
C.push(TCap("Table 16. Metrics. ROC/AUC is not used as a headline because it is insensitive to the extreme imbalance."));
C.push(P("**Protocol.** (1) Frozen FedShield splits and case aggregation chosen on validation. (2) Five seeds, reported as mean with a 95% confidence interval; differences smaller than the interval are reported as ties. With 539 positive test cases, a recall estimate carries about plus or minus 4 points. (3) Every federated model is reported local-only, federated and centralised. (4) Every comparison includes the two reference rows of Table 15, and every model is also run without the `payment_format` feature. (5) Metrics are reported on the full test set and on the dense period."));
C.push(H3("Evaluation of the reproduced baseline (first measured result)"));
C.push(P(`GIN was trained on AML-HI-Medium with seed 1 for 25 epochs on the RTX 5090, using the authors' code and the paper's day-based split. Following the authors' rule, the reported value is the test minority-class F1 at the epoch chosen by validation F1. That is **epoch ${sel.epoch + 1}: validation F1 ${pct(sel.val_f1)}, test F1 ${pct(sel.test_f1)}**. The published value for the same dataset after 100 epochs and 5 seeds is 42.20 ± 0.44; the reproduction is therefore about 5 points below it at a quarter of the epochs and with one seed.`));
C.push(...Fig("fig_gin_curve.png", 6.2, "Figure 9. GIN learning curve on AML-HI-Medium, seed 1. Source: scripts/make_wb2_figures.py from results/runs/gin_repro/seed_1/metrics.json."));
C.push(T(["Epoch", "Train F1", "Validation F1", "Test F1"], keyEpochs.map((e) => [String(e.epoch + 1), pct(e.train_f1), pct(e.val_f1), pct(e.test_f1)]), [1800, 2400, 2700, 2460], { size: 16 }));
C.push(TCap("Table 17. Selected epochs of the GIN run (all 25 are in metrics.json)."));
C.push(P(`**Reading the curve.** F1 rises quickly to about 35% by epoch 6 and then flattens: validation F1 averages ${pct(mean(last10.map((e) => e.val_f1)))} and test F1 ${pct(mean(last10.map((e) => e.test_f1)))} (standard deviation ${(sd(last10.map((e) => e.test_f1)) * 100).toFixed(1)} points) over the last ten epochs, while train F1 is still creeping up (${pct(pe[24].train_f1)}). Single-epoch values therefore move by a point or two, and the epoch chosen by validation is not the best test epoch (epoch 24 reached ${pct(pe[23].test_f1)}); selecting by test F1 would be tuning on the test set and is not done. It is not yet known whether more epochs close the gap. If the plateau persists, the next step is a validation-based hyperparameter search, since the repository ships a single parameter set that the paper tuned per dataset.`));
C.push(P(`**Run details.** Median epoch time ${M.median_epoch_seconds.toFixed(0)} s; 25 epochs completed in 6 h 53 min (2026-11-10 18:20 to 2026-11-11 01:13) with return code 0. Neighbour sampling used parallel workers, which changes only the wall-clock time and the random sampling order, not the algorithm. A 100-epoch run (run name gin_100ep) is in progress. The reproduction is accepted only when the mean of five seeds lies between 41.76 and 42.64; if not, the gap is analysed and reported (decision D6). The baseline uses absolute time as an edge feature, so 4,084 of the 11,016 positives in its test period (37%) lie in the artificial tail; this is documented next to the target.`));

// ---- 4.5
C.push(H2("4.5  Model Validation and Evaluation (to be completed in DATA 298B)"));
C.push(Hint("Summarize and compare evaluation outputs of all models."));
C.push(Owner("Linear 298-35 (backlog)"));
C.push(P("This section is completed in DATA 298B. It will hold the unified benchmark table of the five models over the six metrics at the 1% budget with five seeds and confidence intervals, ablations (features, time, client count, FedAvg against FedProx), robustness to non-identical or missing clients, the federated-versus-centralised gap, and the failure analysis by scheme type. At the time of writing only the GIN result in Section 4.4 exists."));

// ---- References
C.push(H1("References"));
const refs = [
  "E. Altman, J. Blanuša, L. von Niederhäusern, B. Egressy, A. Anghel, and K. Atasu, “Realistic synthetic financial transactions for anti-money laundering models,” in Advances in Neural Information Processing Systems, vol. 36 (Datasets and Benchmarks Track), 2023.",
  "B. Egressy, L. von Niederhäusern, J. Blanuša, E. Altman, R. Wattenhofer, and K. Atasu, “Provably powerful graph neural networks for directed multigraphs,” in Proc. AAAI Conf. Artificial Intelligence, vol. 38, no. 10, 2024.",
  "W. Liu, Y. Xie, and X. Tang, “A federated anti-money laundering detection model with bidirectional graph attention network,” in Advanced Intelligent Computing Technology and Applications (ICIC 2024), Singapore: Springer, 2024.",
  "IBM, “AML-Data: IBM transactions for anti-money laundering,” GitHub repository, github.com/IBM/AML-Data, dataset under CDLA-Sharing-1.0. Files downloaded Nov. 5, 2026.",
  "B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas, “Communication-efficient learning of deep networks from decentralized data,” in Proc. 20th Int. Conf. Artificial Intelligence and Statistics (AISTATS), PMLR vol. 54, 2017, pp. 1273–1282.",
  "K. Xu, W. Hu, J. Leskovec, and S. Jegelka, “How powerful are graph neural networks?” in Proc. Int. Conf. Learning Representations (ICLR), 2019.",
  "E. Rossi, B. Chamberlain, F. Frasca, D. Eynard, F. Monti, and M. Bronstein, “Temporal graph networks for deep learning on dynamic graphs,” in ICML Workshop on Graph Representation Learning and Beyond, 2020, arXiv:2006.10637.",
  "Z. Hu, Y. Dong, K. Wang, and Y. Sun, “Heterogeneous graph transformer,” in Proc. Web Conf. (WWW), 2020, pp. 2704–2710.",
  "T. N. Kipf and M. Welling, “Variational graph auto-encoders,” in NIPS Workshop on Bayesian Deep Learning, 2016, arXiv:1611.07308.",
  "M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson, and C. E. Leiserson, “Anti-money laundering in Bitcoin: Experimenting with graph convolutional networks for financial forensics,” in KDD Workshop on Anomaly Detection in Finance, 2019, arXiv:1908.02591.",
  "IBM, “Multi-GNN: code for Egressy et al. (2024),” GitHub repository, github.com/IBM/Multi-GNN, commit 252b025, Apache-2.0. Accessed Nov. 9, 2026.",
];
refs.forEach((r, i) => C.push(new Paragraph({ children: runs(`[${i + 1}] ${r}`, { size: 19 }), spacing: { after: 90 }, indent: { left: 420, hanging: 420 } })));
C.push(P("Papers [5] to [10] were added to Workbook 1 from their abstracts; the assigned readers confirm the claims made about them (Table 3 of Workbook 1), and the claims in this workbook about them are limited to what those abstracts and the project plan state.", { size: 18, italics: true }));

// ---- checklist + gaps
C.push(H1("Submission checklist and gap register"));
C.push(Hint("Complete this before you submit. It stays with the workbook and is not pasted into the final report."));
C.push(T(["Check", "Yes / No"], [
  ["Every section above is written as report prose, not as notes", "Yes (tables carry evidence, prose carries the argument)"],
  ["Every claim links to a commit, run, dataset version or Linear issue", "Yes. Numbers come from manifests/hi-medium-v1_manifest.json, results/eda/HI-Medium and results/runs/gin_repro/seed_1; each section names its Linear issue"],
  ["Every figure names the script or notebook that produced it", "Yes. Figures 1 to 9: scripts/make_wb2_figures.py"],
  ["Every closed Linear issue for this period has a linked artifact", "Pending: 298-18 to 298-23 are still In Progress; link this workbook when closing"],
  ["Each section names its owner", "Yes (owner of record from Linear)"],
], [4200, 5160], { size: 16 }));
C.push(Gap(160));
C.push(T(["Section", "Rating", "What is missing", "Owner", "Due"], [
  ["3.1 to 3.6", "Good", "Section owners confirm the drafted text. Interim pre-processed Parquet is not published. The 12,487 isolated laundering transactions are outside the case benchmark and what they represent is not established.", "Section owners", "to be agreed"],
  ["4.1, 4.3", "Fair", "Only GIN has been run. The Federated Temporal Transformer, TGN/TGAT, HGT and the autoencoder are designs, and the claim of novelty needs the instructor's view.", "Karthik Pragada; Kavya Ayyappan (298-26)", "Nov 30 (298-26); DATA 298B (others)"],
  ["4.2", "Good", "The platform for the federated loop (server, clients, communication log) is designed but not yet built.", "Kavya Ayyappan (298-26)", "Nov 30"],
  ["4.4", "Good", "GIN is one seed and 25 epochs: 36.9% against 42.20 ± 0.44. Five seeds, 100 epochs and, if the gap persists, a validation-based hyperparameter search are needed. The evaluation harness (298-25) is not built yet, so the six metrics are specified, not yet computed.", "Karthik Pragada (298-24); Jaswanth Krishna Akula (298-25)", "Nov 20 (298-24); Nov 13 (298-25)"],
  ["Scope", "Open", "The switch to AML-HI-Medium (and the Medium HI target 42.20 ± 0.44, replacing 28.70 ± 1.13) changes Workbook 1 and the abstract; the instructor and ISA must be informed, and the Workbook 1 sections 1.1 to 1.3, 2.1 and 2.3 updated.", "Karthik Pragada", "to be agreed"],
], [900, 700, 4300, 2000, 1460], { size: 15 }));

// ---------- document ----------
const doc = new Document({
  creator: "Team 5", title: "DATA 298A Workbook 2 - FedShield",
  styles: {
    default: { document: { run: { font: FONT, size: 21, color: INK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: "1F4E8C" }, paragraph: { spacing: { before: 280, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 25, bold: true, color: INK }, paragraph: { spacing: { before: 280, after: 100 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 22, bold: true, color: "33414F" }, paragraph: { spacing: { before: 180, after: 60 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1300, bottom: 1200, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "DATA 298A Workbook 2 - Team 5 - page ", font: FONT, size: 16, color: "6B7785" }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "6B7785" })] })] }) },
    children: C,
  }],
});
Packer.toBuffer(doc).then((buf) => { const out = path.join(__dirname, "Workbook2_Team5.docx"); fs.writeFileSync(out, buf); console.log("wrote", out, buf.length, "bytes"); });
