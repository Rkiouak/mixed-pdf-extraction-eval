# Warren FY2026 — ground truth data entry

This folder is the authoritative reference data the eval rig scores every
extraction architecture against. It must match the source PDF
(`/tmp/civic-audit/pdfs/warren-2026.pdf`) exactly.

## What to do

Fill in the two empty CSV files in this folder by reading the source PDF
side-by-side. Estimated **3-4 hours** of careful data entry.

- **`line-items.csv`** — every individual line item in Warren's town
  budget block (pages 17-27)
- **`printed-totals.csv`** — every fund-total / net-total closer row
- **`fund-ids.txt`** — pre-listed valid fund_id slugs for reference;
  do not edit

When complete, leave the files at
`/Users/mrki/js/hmi-civic/internal-dev-reports/warren-2026-ground-truth/`
and ping. The eval rig auto-discovers them.

## Scope

**In scope:** the H1 section titled `WARREN TOWN BUDGET 2026`, which spans
pages 17 through 27 of the PDF.

**Out of scope (do NOT enter rows from):**
- The delinquent tax report (pages 13-17)
- The library budget on pages 32-34 (separate file `library-budget.csv`
  isn't required for v1 scoring)
- The PTO operating-funds page (page 47)
- The wastewater budget on pages 28-32 (also out of v1 scope)
- Any narrative / warrant / cover pages

## File 1: `line-items.csv`

Schema header is already in the empty file. One CSV row per source PDF line
item. **Wide format** — each FY column gets its own CSV column.

| field | rule |
|---|---|
| `fund_id` | lower_snake slug from `fund-ids.txt`. If the source row appears under a fund header that's not in that list (e.g. you find a fund I missed), use the obvious slug and add a note in the README. |
| `sub_section` | empty string for top-level rows. Use the printed sub-heading as-is for nested rows (e.g. `Wages and Benefits`, `Equipment Repairs`, `Debt Service`). Do NOT include the fund canonical name. |
| `label` | line-item label as printed, cleaned. Strip leading account-code prefix (e.g. `5200_115 Health Insurance` → `Health Insurance`). Strip trailing periods. Keep `&`, `/`, parens, hyphens. |
| `page` | 1-indexed page where the row appears (17-27 for Warren) |
| `fy24_actual` | the **2024 Actual** column value. Empty cell / em-dash / `-` → leave the CSV cell blank. No `$`, no commas. Negatives use leading `-` (e.g. `-1500` for accounting parens `(1,500)`). |
| `fy25_budget` | the **2025 Budget** column. Same blank rules. |
| `fy25_actual` | the **2025 Actual** (year-to-date) column. |
| `fy26_proposed` | the **2026 Budget** (proposed FY26) column. |

**Skip these rows entirely (do NOT enter):**

1. Column-header rows (`2024 Actual | 2025 Budget | ...`)
2. Fund-total rows: `Total <X>`, `Net <X>`, `Subtotal: <X>` —
   these go in `printed-totals.csv` instead
3. Top-level rollups: `TOTAL TOWN GROSS EXPENDITURES`,
   `NET TOWN EXPENDITURES`, `Total Town Gross Expenditures`,
   `Total Revenue not including Taxes`, `Total wages` (the page-27
   summary table is rollup, not new data)
4. Pure ALL-CAPS sub-section header rows with no values
   (e.g. `TOWN ADMINISTRATOR:`, `OFFICE COSTS:`, `LAW ENFORCEMENT:`)
5. Asterisk-prefixed grant offset rows like `*Grants` /
   `*Grant Money` — these aren't expenditure line items, they're
   revenue-side offsets that adjust Total to Net. We don't capture
   them in the ground truth. (The hybrid pipeline classifies them
   into a separate `flow=REVENUE` bucket.)
6. The `% Increase` / `Budget % Increase` delta column — don't
   capture it; it's derived from the other columns.

**Worked example** — the source PDF page 17 header reads:

```
                              2024     2025     2025     2026
                              Actual   Budget   Actual   Budget
ADMINISTRATIVE / SELECTBOARD:
  Salary Expense              6,000    7,500    7,500    7,500
  Benefits & Taxes              584      665      756      750
  Dues, Subscriptions & Mtgs.   200      300      505      550
  Legal                       1,839    4,000    3,142    4,000
  Public Notices              1,572    2,000    2,754    2,500
  Town Report Printing        1,501    2,000    1,457    1,450
  VLCT Dues                   3,819    4,000    3,903    4,000
  HMPG - Mill Pond Panel          —   34,443   13,188        0
  Recording Secretary         1,638    2,945    2,380    2,400
  Total Selectboard          17,153   62,853   35,584   23,150
  *Grants                         —   38,049    8,391        —
  Net SelectBoard                 —   24,804   27,193   23,150
TOWN ADMINISTRATOR:
  Salary                     75,270   77,132   77,173   84,659
  ...
```

This expands to these CSV rows in `line-items.csv`:

```csv
fund_id,sub_section,label,page,fy24_actual,fy25_budget,fy25_actual,fy26_proposed
administrative_selectboard,,Salary Expense,17,6000,7500,7500,7500
administrative_selectboard,,Benefits & Taxes,17,584,665,756,750
administrative_selectboard,,Dues Subscriptions & Mtgs,17,200,300,505,550
administrative_selectboard,,Legal,17,1839,4000,3142,4000
administrative_selectboard,,Public Notices,17,1572,2000,2754,2500
administrative_selectboard,,Town Report Printing,17,1501,2000,1457,1450
administrative_selectboard,,VLCT Dues,17,3819,4000,3903,4000
administrative_selectboard,,HMPG - Mill Pond Panel,17,,34443,13188,0
administrative_selectboard,,Recording Secretary,17,1638,2945,2380,2400
town_administrator,,Salary,17,75270,77132,77173,84659
```

Notes from the example:
- The `Total Selectboard` row goes into `printed-totals.csv`, not here.
- The `*Grants` and `Net SelectBoard` rows are skipped per rule 5.
- `HMPG - Mill Pond Panel` has an em-dash in the 2024 Actual column,
  so that CSV cell is blank.
- The next fund (`town_administrator`) starts a new block — the
  ALL-CAPS `TOWN ADMINISTRATOR:` header itself is skipped per rule 4.

### Estimated row count
~250-280 line items total across pages 17-27. (The production pipeline
extracted 248 — the ground truth may be ±10 of that.)

## File 2: `printed-totals.csv`

**Same wide format as `line-items.csv`** — one row per fund, FY
columns expanded. This is how we score the **arithmetic constraint**:
Σ(line_items EXPENDITURE) at FY=target ≈ printed_total within ±2%.

**Schema:**

```csv
fund_id,page,fy24_actual,fy25_budget,fy25_actual,fy26_proposed
```

| field | rule |
|---|---|
| `fund_id` | same lower_snake slug as in line-items.csv (or `__doc_total__` / `__doc_net__` for document rollups) |
| `page` | 1-indexed page where the fund's `Total <X>` row appears |
| `fy24_actual` / `fy25_budget` / `fy25_actual` / `fy26_proposed` | the printed `Total <X>` row's value in each FY column. No `$`, no commas. Leading `-` for accounting parens. Empty cells stay blank. |

**Important:** for funds that have BOTH a `Total <X>` and a `Net <X>`
closer, capture **only the GROSS Total**. The Net is derived
(Total minus offsetting revenues) and isn't a separate ground-truth
value. Funds with both: selectboard, town_clerk, treasurer,
photocopying_machine, fire_department, conservation_commission,
building_maintenance, highway, other_expenditures, zoning.

For top-of-the-page rollups on page 27 (`TOTAL TOWN GROSS EXPENDITURES`,
`NET TOWN EXPENDITURES`), use sentinel fund_ids `__doc_total__` and
`__doc_net__` respectively.

**Worked example:**

```csv
fund_id,page,fy24_actual,fy25_budget,fy25_actual,fy26_proposed
administrative_selectboard,17,17153,62853,35584,23150
town_clerk,17,97708,114474,103598,112555
treasurer,17,98333,106724,104991,82425
office_assistant,18,9431,17265,16485,16972
highway,24,1968667,1777100,1410091,1668351
__doc_total__,27,3637376,4820059,3294786,5411053
__doc_net__,27,3124583,4476216,2853680,5002369
```

The scorer reads the same column-name → (fy, kind) mapping as
`line-items.csv`, applying the date-aware AMOUNT_KIND rule (Warren's
town meeting was 2026-03-03 in the past, so `fy26_proposed` reads
as ADOPTED).

### Estimated row count
~28 funds + 2 document rollups = ~30 rows. ~30 minutes of careful
data entry.

## What happens after both files are filled

The next eval run will produce real **recall**, **precision**,
**amount_accuracy**, and **reconciliation_pass_rate** numbers — not just
relative rankings. The scorer (`eval/scorer.py`) auto-discovers these
files; no code change needed.

## Quirks to watch for in Warren's PDF

- Some rows wrap to two lines visually (e.g. `HMPG - Mill Pond Panel`).
  Treat as one logical row.
- Some line items have a trailing description in parens (e.g.
  `Prevent Child Abuse (Voted 2018)`). Keep the parens.
- Page 25 has both `Total Other Expenditures` and `Net Other` — they're
  separate funds (`other_expenditures` and a sub-fund). Use the GROSS
  Total only per the rule above.
- Page 27 is a summary roll-up. The `Total wages` line is a
  cross-cutting summary, not a fund — skip it (the production
  pipeline doesn't track it as a fund either).
