# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "clifpy @ git+https://github.com/Common-Longitudinal-ICU-data-Format/clifpy.git@35603f077648c67c595db37e296af7223d1b0286",
#     "duckdb>=1.4.1,<2",
#     "polars>=1.34.0,<2",
#     "matplotlib>=3.8",
# ]
# ///
"""New-site eligibility QA for the CLIF epidemiology-of-sedation study.

One command, no pipeline run: it checks that a site's CLIF tables hold the
core data the study needs, above all that the five study sedatives are mapped
to the right med_category, that continuous infusions and intermittent doses
sit in the right table, and that their doses convert cleanly with clifpy's
3.0 medication unit converter.

Run (from the repo root):
    make site-qa
or, without make:
    uv run --script code/qc/site_qa.py [--config config/config.json] [--out-dir DIR]

Everything written is aggregate: hospitalization counts of 1-9 are shown as
"<10", a count within 1-9 of a published count it belongs to as "<that count>
minus <10", a second cell hidden so a small one cannot be recovered by
subtraction as "masked", and no ID, timestamp or row-level value leaves the
site. Output goes to output_to_share/<site>/site_qa/ by default.

Exit codes: 0 report written (whatever the verdict); 2 config or data-folder
problem; 3 wrong clifpy (run it through `uv run --script`).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The clifpy commit pinned in the header above (main-3.0, 2026-12-08).
PIN_SHA = '35603f077648c67c595db37e296af7223d1b0286'

# ── Study constants (copied from the pipeline; every site is graded alike) ──

STUDY_DRUGS = ('propofol', 'midazolam', 'fentanyl', 'hydromorphone', 'lorazepam')
INFO_DRUGS = ('dexmedetomidine', 'ketamine', 'morphine')
NMB_DRUGS = ('cisatracurium', 'vecuronium', 'rocuronium')

# Preferred units of the study's dose chain (code/02_exposure.py).
CONT_PREFERRED = {'propofol': 'mcg/kg/min', 'midazolam': 'mg/min', 'fentanyl': 'mcg/min',
                  'hydromorphone': 'mg/min', 'lorazepam': 'mg/min'}
INTM_PREFERRED = {'propofol': 'mcg', 'midazolam': 'mg', 'fentanyl': 'mcg',
                  'hydromorphone': 'mg', 'lorazepam': 'mg'}

# Dose ceilings in the preferred unit (config/outlier_config.yaml, read 2026-12-08).
CEILINGS_READ = '2026-12-08'
CONT_CEILING = {'propofol': 200.0, 'midazolam': 1.5, 'fentanyl': 8.5,
                'hydromorphone': 0.3333, 'lorazepam': 0.1667}
INTM_CEILING = {'propofol': 400000.0, 'midazolam': 20.0, 'fentanyl': 500.0,
                'hydromorphone': 40.0, 'lorazepam': 10.0}

# Preferred unit -> clinical display unit: (factor, unit).
CONT_DISPLAY = {'propofol': (1.0, 'mcg/kg/min'), 'midazolam': (60.0, 'mg/hr'),
                'fentanyl': (60.0, 'mcg/hr'), 'hydromorphone': (60.0, 'mg/hr'),
                'lorazepam': (60.0, 'mg/hr')}
INTM_DISPLAY = {'propofol': (0.001, 'mg'), 'midazolam': (1.0, 'mg'), 'fentanyl': (1.0, 'mcg'),
                'hydromorphone': (1.0, 'mg'), 'lorazepam': (1.0, 'mg')}

# med_name keywords, matched case-insensitively on word boundaries
# (remifentanil and sufentanil never match fentanyl).
NAME_KEYWORDS = {'propofol': ('propofol', 'diprivan'), 'midazolam': ('midazolam', 'versed'),
                 'fentanyl': ('fentanyl', 'sublimaze'), 'hydromorphone': ('hydromorphone', 'dilaudid'),
                 'lorazepam': ('lorazepam', 'ativan')}

# mCIDE mar_action_category sets (identical in CLIF 2.1 and 3.0).
MAR_CONT = {'start', 'stop', 'going', 'dose_change', 'verify', 'other'}
MAR_INTM = {'given', 'not_given', 'bolus', 'other'}
MAR_NAME_STOP_REGEX = 'stopped|held|paused|not given'

# CLIF 3.0 med_group of each study drug.
MED_GROUP = {'propofol': 'sedation', 'midazolam': 'sedation', 'lorazepam': 'sedation',
             'fentanyl': 'analgesia', 'hydromorphone': 'analgesia'}

# Epidural / local-anesthetic mixes (e.g. bupivacaine-fentanyl): rightly mapped to the
# anesthetic, never a study exposure, so they leave the name -> category denominator.
EPIDURAL_REGEX = r'\b(bupivacaine|ropivacaine|lidocaine|chloroprocaine|epidural|intrathecal)\b'
# Category strings written whatever their count (mCIDE vocabulary); any other value
# used by fewer than MIN_CELL stays is written as OTHER_VALUE.
KNOWN_MED_CATEGORIES = (*STUDY_DRUGS, *INFO_DRUGS, *NMB_DRUGS, 'bupivacaine', 'ropivacaine', 'other')
OTHER_VALUE = '(other value)'

# Weight for propofol's mcg/kg/min: the last weight at or before the dose, else the
# stay's earliest weight; no staleness limit (the pipeline's primary preset).
WEIGHT_FALLBACKS = ('asof', 'same_hosp_earliest')

# ── Grading thresholds ──
MIN_CELL = 10
BAD_SHARE = (0.01, 0.05)        # (warn_above, fail_above)
GOOD_SHARE = (0.98, 0.90)       # (pass_at, warn_at)
WEIGHT_COVERAGE = (0.90, 0.50)  # (warn_below, fail_below)
IMV_ROW_CAP_HOURS = 12
IMV_MIN_HOURS = 24
TOP_NAMES = 20
OFF_NAME_WARN = 0.02            # rows of a study category not named for the drug: WARN above
SECONDARY_MASK = 'masked'       # a cell hidden only so a small one cannot be recovered
TIMESTAMP_TYPES = ('TIMESTAMP', 'TIMESTAMP WITH TIME ZONE', 'TIMESTAMP_NS', 'TIMESTAMP_MS', 'TIMESTAMP_S')
ID_COLUMN_REGEX = r'(?i)(_id$|^id$|mrn|_dttm$)'

# Required columns per table (identical in CLIF 2.1 and 3.0).
REQUIRED_COLUMNS = {
    'patient': ('patient_id', 'sex_category'),
    'hospitalization': ('patient_id', 'hospitalization_id', 'admission_dttm', 'discharge_dttm',
                        'discharge_category', 'age_at_admission'),
    'adt': ('hospitalization_id', 'in_dttm', 'out_dttm', 'location_category'),
    'vitals': ('hospitalization_id', 'recorded_dttm', 'vital_category', 'vital_value'),
    'respiratory_support': ('hospitalization_id', 'recorded_dttm', 'device_category', 'mode_category'),
    'medication_admin_continuous': ('hospitalization_id', 'admin_dttm', 'med_name', 'med_category',
                                    'med_dose', 'med_dose_unit'),
    'medication_admin_intermittent': ('hospitalization_id', 'admin_dttm', 'med_name', 'med_category',
                                      'med_dose', 'med_dose_unit', 'mar_action_category'),
    'labs': ('hospitalization_id', 'lab_result_dttm', 'lab_category', 'lab_value_numeric'),
    'code_status': ('patient_id', 'start_dttm', 'code_status_category'),
    'patient_assessments': ('hospitalization_id', 'recorded_dttm', 'assessment_category',
                            'numerical_value'),
    'hospital_diagnosis': ('hospitalization_id', 'diagnosis_code', 'diagnosis_code_format'),
}
CORE_TABLES = ('patient', 'hospitalization', 'adt', 'vitals', 'respiratory_support',
               'medication_admin_continuous', 'medication_admin_intermittent')
OPTIONAL_TABLES = tuple(t for t in REQUIRED_COLUMNS if t not in CORE_TABLES)
MED_TABLES = ('medication_admin_continuous', 'medication_admin_intermittent')
FILETYPES = {'parquet': 'parquet', 'csv': 'csv'}


class QAConfigError(Exception):
    """A config or data-folder problem the site must fix (exit 2)."""


@dataclass
class Ctx:
    site: str
    data_dir: Path
    filetype: str
    timezone: str
    clif_version: str
    out_dir: Path
    tables: dict[str, Path] = field(default_factory=dict)
    # (table, *_dttm column) -> its type in the file, before register_views casts it
    raw_types: dict[tuple[str, str], str] = field(default_factory=dict)


def _sql_str(value: str | Path) -> str:
    """A single-quoted SQL string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def _reader(path: Path, filetype: str) -> str:
    if filetype == 'parquet':
        return f'read_parquet({_sql_str(path)})'
    return f'read_csv({_sql_str(path)}, auto_detect = true)'


def _columns(path: Path, filetype: str) -> list[str]:
    return [r[0] for r in duckdb.sql(f'DESCRIBE FROM {_reader(path, filetype)}').fetchall()]


def discover_tables(data_dir: Path, filetype: str) -> dict[str, Path]:
    """Every known table found as clif_<table>.<ext>, else <table>.<ext>."""
    ext = FILETYPES[filetype]
    found = {}
    for table in REQUIRED_COLUMNS:
        for name in (f'clif_{table}.{ext}', f'{table}.{ext}'):
            if (data_dir / name).is_file():
                found[table] = data_dir / name
                break
    return found


def load_config(path: Path, out_dir: Path | None) -> Ctx:
    """Read the site config and find its tables; QAConfigError on any problem."""
    path = Path(path)
    if not path.is_file():
        raise QAConfigError(f'config file not found: {path} (copy config/config_template.json)')
    try:
        cfg = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as e:
        raise QAConfigError(f'config file is not valid JSON: {path} ({e.msg}, line {e.lineno})') from None
    missing = [k for k in ('site_name', 'data_directory', 'filetype', 'timezone') if not cfg.get(k)]
    if missing:
        raise QAConfigError(f'config is missing: {", ".join(missing)}')
    filetype = str(cfg['filetype']).lower()
    if filetype not in FILETYPES:
        raise QAConfigError(f"filetype '{cfg['filetype']}' is not supported: "
                            'convert the tables to parquet (or csv) first')
    data_dir = Path(cfg['data_directory']).expanduser()
    if not data_dir.is_dir():
        raise QAConfigError(f'data_directory not found: {data_dir}')
    site = str(cfg['site_name']).strip().lower()
    tables = discover_tables(data_dir, filetype)
    clif_version = str(cfg.get('clif_version') or '')
    if not clif_version:
        clif_version = '2.1'
        for t in MED_TABLES:
            if t in tables and 'mar_action_group' in _columns(tables[t], filetype):
                clif_version = '3.0'
    return Ctx(site=site, data_dir=data_dir, filetype=filetype, timezone=str(cfg['timezone']),
               clif_version=clif_version,
               out_dir=Path(out_dir) if out_dir else PROJECT_ROOT / 'output_to_share' / site / 'site_qa',
               tables=tables)


def register_views(ctx: Ctx) -> None:
    """One qa_<table> view per found table on the default connection.

    ID columns are cast to VARCHAR so a CSV site whose IDs sniff as integers
    joins like every other site; a *_dttm column stored as another type (text,
    a date) is read through TRY_CAST to TIMESTAMP so the run completes, and its
    file type is kept in ctx.raw_types for check A; a view left from an earlier
    run of a table this site lacks is dropped.
    """
    for table in REQUIRED_COLUMNS:
        if table not in ctx.tables:
            duckdb.sql(f'DROP VIEW IF EXISTS qa_{table}')
    for table, path in ctx.tables.items():
        src = _reader(path, ctx.filetype)
        types = {r[0]: r[1] for r in duckdb.sql(f'DESCRIBE FROM {src}').fetchall()}
        rep = [f'CAST({c} AS VARCHAR) AS {c}' for c in types if c in ('hospitalization_id', 'patient_id')]
        for c, ty in types.items():
            if c.endswith('_dttm'):
                ctx.raw_types[(table, c)] = ty
                if ty not in TIMESTAMP_TYPES:
                    rep.append(f'TRY_CAST({c} AS TIMESTAMP) AS {c}')
        rep = ', '.join(rep)
        sel = f'SELECT * REPLACE ({rep}) FROM {src}' if rep else f'FROM {src}'
        duckdb.sql(f'CREATE OR REPLACE VIEW qa_{table} AS {sel}')


# ── Privacy layer, grading, verdict ──

@dataclass
class SummaryRow:
    check: str
    metric: str
    status: str
    value: str
    threshold: str
    note: str


# A check returns its UNMASKED frames (keyed by CSV stem) and its summary rows;
# masking happens once, at write time.
CheckResult = tuple[dict[str, pl.DataFrame], list[SummaryRow]]


def grade_bad_share(share: float, warn_above: float = BAD_SHARE[0],
                    fail_above: float = BAD_SHARE[1]) -> str:
    """Share of bad rows: <= warn_above PASS, <= fail_above WARN, else FAIL."""
    if share > fail_above:
        return 'FAIL'
    return 'WARN' if share > warn_above else 'PASS'


def grade_good_share(share: float, pass_at: float = GOOD_SHARE[0],
                     warn_at: float = GOOD_SHARE[1]) -> str:
    """Share of good rows: >= pass_at PASS, >= warn_at WARN, else FAIL."""
    if share >= pass_at:
        return 'PASS'
    return 'WARN' if share >= warn_at else 'FAIL'


def _small(x) -> bool:
    return x is not None and 0 < x < MIN_CELL


def nest_mask(v, ancestor) -> str | None:
    """How a count nested in a published population is shown.

    1-9 -> '<10'; within 1-9 of ancestor (the nearest exactly shown count the
    population nests in; None when none is published) -> '<ancestor> minus <10',
    since ancestor - v would otherwise be a small count; else the count itself.
    """
    if v is None:
        return None
    if _small(v):
        return '<10'
    if ancestor is not None and _small(ancestor - v):
        return f'{ancestor} minus <10'
    return str(v)


def _chain(values: list) -> tuple[list, list]:
    """A chain of nested counts (each a subset of the one before), masked against the
    last value shown exactly, so a step equal to a hidden one cannot reveal it.

    Returns the shown strings and, per step, the nearest exactly shown count at or
    above it (the step itself when it is shown exactly).
    """
    shown, exact_at, exact = [], [], None
    for v in values:
        s = nest_mask(v, exact)
        shown.append(s)
        if v is not None and s == str(v):
            exact = v
        exact_at.append(exact)
    return shown, exact_at


def mask_nested(values: list) -> list:
    """The shown strings of a chain of nested counts (see _chain)."""
    return _chain(values)[0]


def mask_frame(df: pl.DataFrame, *, hosp_cols: dict[str, list[str]],
               group_cols: list[str] | None = None, pct_cols: dict[str, str] | None = None,
               pctile_cols: list[str] | None = None, pctile_n_col: str | None = None,
               ancestors: list | None = None, row_parents: dict[str, str] | None = None,
               partition: bool = False) -> pl.DataFrame:
    """Small-cell masking of one aggregate frame (every count column comes back as a string).

    hosp_cols maps each hospitalization-count column to the row-count columns
    masked with it. A count is '<10' when 1-9, and '<ancestor> minus <10' when it
    is within 1-9 of its ancestor: ancestors gives, per row, the nearest exactly
    shown count the row's population nests in (None: none published), and
    row_parents maps a count column to the column of the same row it nests in
    (n_hosp_above in n_hosp). A paired row count is 'masked' beside any masked count.
    With group_cols (a list; [] = the whole frame) each group of >= 2 rows is an
    additive breakdown: while its masked cells sum to < 10, or are all '<10', the
    smallest unmasked non-zero cell is masked too and shown as 'masked'. With
    partition, each group splits its ancestor population exactly (a drug's stays
    by year), so a group that does not add up to its ancestor (the total is hidden)
    keeps at least one cell masked. pct_cols maps a percentage to its numerator
    hospitalization column; it is blanked whenever that numerator is masked.
    pctile_cols are blanked where pctile_n_col < 10 hospitalizations.
    """
    pct_cols = pct_cols or {}
    pctile_cols = pctile_cols or []
    row_parents = row_parents or {}
    n = df.height
    anc = ancestors if ancestors is not None else [None] * n
    labels: dict[str, list] = {}
    exact_of: dict[str, list] = {}
    for c in [c for c in hosp_cols if c not in row_parents] + [c for c in hosp_cols if c in row_parents]:
        vals = df[c].to_list()
        if c in row_parents:
            p = row_parents[c]
            pv = df[p].to_list()
            a = [pv[i] if labels[p][i] is None else exact_of[p][i] for i in range(n)]
        else:
            a = anc
        labels[c] = [None if v is None or nest_mask(v, a[i]) == str(v) else nest_mask(v, a[i])
                     for i, v in enumerate(vals)]
        exact_of[c] = [vals[i] if labels[c][i] is None else a[i] for i in range(n)]
    if group_cols is not None and n:
        keys = df.select(group_cols).rows() if group_cols else [()] * n
        groups: dict[tuple, list[int]] = defaultdict(list)
        for i, k in enumerate(keys):
            groups[k].append(i)
        for c in hosp_cols:
            vals, lab = df[c].to_list(), labels[c]
            for idx in groups.values():
                if len(idx) < 2:
                    continue
                if (partition and anc[idx[0]] is not None and not any(lab[i] for i in idx)
                        and sum(vals[i] or 0 for i in idx) != anc[idx[0]]):
                    cand = [i for i in idx if vals[i]]
                    if cand:
                        lab[min(cand, key=lambda i: vals[i])] = SECONDARY_MASK
                while any(lab[i] for i in idx):
                    hidden = [i for i in idx if lab[i]]
                    if sum(vals[i] or 0 for i in hidden) >= MIN_CELL and any(lab[i] != '<10' for i in hidden):
                        break
                    cand = [i for i in idx if not lab[i] and vals[i]]
                    if not cand:
                        break
                    lab[min(cand, key=lambda i: vals[i])] = SECONDARY_MASK
    col_label: dict[str, list] = {}
    for c, paired in hosp_cols.items():
        for col in (c, *paired):
            mine = labels[c] if col == c else [SECONDARY_MASK if lab else None for lab in labels[c]]
            prev = col_label.get(col, [None] * n)
            col_label[col] = [p or m for p, m in zip(prev, mine)]
    blank: dict[str, list[bool]] = {}
    for pct, num in pct_cols.items():
        blank[pct] = ([bool(lab) for lab in col_label[num]] if num in col_label
                      else [_small(x) for x in df[num].to_list()])
    if pctile_cols:
        few = [x is None or x < MIN_CELL for x in df[pctile_n_col].to_list()]
        for p in pctile_cols:
            blank[p] = [a or b for a, b in zip(blank.get(p, [False] * n), few)]
    out = []
    for col in df.columns:
        s = df[col]
        if col in col_label:
            vals = s.cast(pl.String).to_list()
            s = pl.Series(col, [lab or v for v, lab in zip(vals, col_label[col])], dtype=pl.String)
        elif col in blank:
            s = pl.Series(col, [None if b else v for v, b in zip(s.to_list(), blank[col])], dtype=s.dtype)
        out.append(s)
    return pl.DataFrame(out)


def assert_no_ids(df: pl.DataFrame, where: str) -> None:
    """Refuse any ID-like or timestamp column before it can leave the site."""
    bad = [c for c in df.columns if re.search(ID_COLUMN_REGEX, c)]
    if bad:
        raise ValueError(f'{where}: refusing to write ID or timestamp columns {bad}')


def write_csv(df: pl.DataFrame, path: Path) -> None:
    """The one CSV writer: ID guard, then write."""
    assert_no_ids(df, str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(path)


def verdict(rows: list[SummaryRow]) -> str:
    statuses = {r.status for r in rows}
    if 'FAIL' in statuses:
        return 'NOT YET ELIGIBLE'
    return 'ELIGIBLE PENDING REVIEW' if 'WARN' in statuses else 'ELIGIBLE'


# ── Check A: tables and columns; the light cohort; check B: funnel ──

def _scalar(sql: str):
    return duckdb.sql(sql).fetchone()[0]


def _cols(table: str) -> dict[str, str]:
    """{column: DuckDB type} of a registered qa_<table> view."""
    return {r[0]: r[1] for r in duckdb.sql(f'DESCRIBE qa_{table}').fetchall()}


def _has(ctx: Ctx, table: str, *cols: str) -> bool:
    if table not in ctx.tables:
        return False
    found = _cols(table)
    return all(c in found for c in cols)


def fmt_n(n) -> str:
    """A hospitalization count as it may be written: 1-9 -> '<10'."""
    return '<10' if _small(n) else str(n)


def fmt_pct(share, n_num, n_comp=None) -> str:
    """A share as a percentage; blank when its numerator, or the rest (n_comp), has
    1-9 hospitalizations: with the row totals published, either side can be read back."""
    return '' if share is None or _small(n_num) or _small(n_comp) else f'{100 * share:.1f}%'


def share_text(share, n_num, n_comp, what: str) -> str:
    """'<pct> of <what>', or a note that the share is withheld (1-9 stays on one side)."""
    pct = fmt_pct(share, n_num, n_comp)
    return f'{pct} of {what}' if pct else f'share of {what} withheld (<10 stays on one side)'


def _sides(source: str, bad: str, where: str = 'true') -> tuple[int, int, int, int]:
    """(rows, bad rows, stays with a bad row, stays with a good row) of the source rows matching where."""
    b = f'coalesce(({bad}), false)'
    return duckdb.sql(f"""
        FROM {source}
        SELECT count(*), count(*) FILTER (WHERE {b}),
            count(DISTINCT hospitalization_id) FILTER (WHERE {b}),
            count(DISTINCT hospitalization_id) FILTER (WHERE NOT {b})
        WHERE {where}""").fetchone()


def _frame(rows: list[dict], schema: dict) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=schema, orient='row') if rows else pl.DataFrame(schema=schema)


def check_tables(ctx: Ctx) -> CheckResult:
    """A: every table and required column present; datetime time zones; category case."""
    t_rows, dt_rows, case_rows, out = [], [], [], []
    for t, req in REQUIRED_COLUMNS.items():
        core = t in CORE_TABLES
        kind, bad = ('core', 'FAIL') if core else ('optional', 'WARN')
        if t not in ctx.tables:
            t_rows.append({'table': t, 'found': False, 'core': core, 'n_rows': None, 'missing_columns': ''})
            out.append(SummaryRow('A', f'table {t}', bad, 'missing', kind, ''))
            continue
        cols = _cols(t)
        n_rows = _scalar(f'SELECT count(*) FROM qa_{t}')
        miss = [c for c in req if c not in cols]
        t_rows.append({'table': t, 'found': True, 'core': core, 'n_rows': n_rows,
                       'missing_columns': ', '.join(miss)})
        if miss:
            out.append(SummaryRow('A', f'table {t}', bad, 'missing columns: ' + ', '.join(miss), kind, ''))
        elif n_rows == 0:
            out.append(SummaryRow('A', f'table {t}', bad, 'empty', kind, ''))
        else:
            out.append(SummaryRow('A', f'table {t}', 'PASS', f'{n_rows} rows', kind, ''))
        for c, ty in cols.items():
            if c.endswith('_dttm'):
                raw = ctx.raw_types.get((t, c), ty)
                dt_rows.append({'table': t, 'column': c, 'type': raw,
                                'is_timestamp': raw in TIMESTAMP_TYPES,
                                'required': core and c in req,
                                'tz_aware': raw == 'TIMESTAMP WITH TIME ZONE'})
            if c.endswith('_category') and ty == 'VARCHAR':
                n = _scalar(f'SELECT count(*) FROM qa_{t} WHERE {c} <> lower(trim({c}))')
                case_rows.append({'table': t, 'column': c, 'n_rows_not_lowercase': n})

    cont, intm = MED_TABLES
    if cont in ctx.tables:
        cols = _cols(cont)
        if 'mar_action_category' in cols:
            out.append(SummaryRow('A', 'continuous mar_action_category', 'PASS', 'present', '', ''))
        elif 'mar_action_name' in cols:
            out.append(SummaryRow('A', 'continuous mar_action_category', 'WARN', 'missing',
                                  'present', 'stops are read from mar_action_name instead'))
        else:
            out.append(SummaryRow('A', 'continuous mar_action_category', 'FAIL',
                                  'missing, and no mar_action_name', 'present', 'infusion stops cannot be read'))
    if _has(ctx, intm, 'mar_action_category'):
        n, n_null, h_bad, h_good = _sides(f'qa_{intm}', 'mar_action_category IS NULL')
        share = n_null / n if n else 0.0
        out.append(SummaryRow('A', 'intermittent mar_action_category NULL share', grade_bad_share(share),
                              share_text(share, h_bad, h_good, 'rows NULL'),
                              f'<= {100 * BAD_SHARE[0]:.0f}% PASS, > {100 * BAD_SHARE[1]:.0f}% FAIL', ''))

    not_ts = [r for r in dt_rows if not r['is_timestamp']]
    bad_req = [r for r in not_ts if r['required']]
    out.append(SummaryRow('A', 'datetime types', 'FAIL' if bad_req else 'WARN' if not_ts else 'PASS',
                          f'{len(not_ts)} of {len(dt_rows)} datetime columns are not stored as timestamps',
                          'all timestamps',
                          'read here through TRY_CAST; the pipeline needs them stored as timestamps: '
                          + ', '.join(f"{r['table']}.{r['column']}" for r in not_ts) if not_ts else ''))
    naive = [r for r in dt_rows if r['is_timestamp'] and not r['tz_aware']]
    out.append(SummaryRow('A', 'datetime time zones', 'WARN' if naive else 'PASS',
                          f'{len(naive)} of {len(dt_rows)} datetime columns are not time-zone aware',
                          'all time-zone aware',
                          f"naive times are read as local time in '{ctx.timezone}': check that is right"
                          if naive else ''))
    off_layout = [t for t in CORE_TABLES if t in ctx.tables
                  and (ctx.filetype != 'parquet' or not ctx.tables[t].name.startswith('clif_'))]
    out.append(SummaryRow('A', 'pipeline file layout', 'WARN' if off_layout else 'PASS',
                          f'{len(off_layout)} core tables not stored as clif_<table>.parquet',
                          'clif_<table>.parquet',
                          'the full pipeline reads clif_<table>.parquet: convert or rename '
                          + ', '.join(off_layout) if off_layout else ''))
    n_case = sum(1 for r in case_rows if r['n_rows_not_lowercase'])
    out.append(SummaryRow('A', 'category case', 'INFO',
                          f'{n_case} category columns hold values that are not lowercase', '',
                          'case only: every check here compares lower(trim(value))'))
    frames = {
        'a_tables': _frame(t_rows, {'table': pl.String, 'found': pl.Boolean, 'core': pl.Boolean,
                                    'n_rows': pl.Int64, 'missing_columns': pl.String}),
        'a_datetime_types': _frame(dt_rows, {'table': pl.String, 'column': pl.String, 'type': pl.String,
                                             'is_timestamp': pl.Boolean, 'required': pl.Boolean,
                                             'tz_aware': pl.Boolean}),
        'a_category_case': _frame(case_rows, {'table': pl.String, 'column': pl.String,
                                              'n_rows_not_lowercase': pl.Int64}),
    }
    return frames, out


def core_ready(ctx: Ctx) -> bool:
    """The light cohort can be built: hospitalization, adt, respiratory_support with their columns."""
    return all(_has(ctx, t, *REQUIRED_COLUMNS[t]) for t in ('hospitalization', 'adt', 'respiratory_support'))


_ADULT = 'TRY_CAST(age_at_admission AS DOUBLE) >= 18'
_ICU_IDS = "FROM qa_adt SELECT hospitalization_id WHERE lower(trim(location_category)) = 'icu'"
_IMV_IDS = "FROM qa_respiratory_support SELECT hospitalization_id WHERE lower(trim(device_category)) = 'imv'"


def build_cohort(ctx: Ctx) -> None:
    """qa_cohort: adult hospitalizations with an ICU ADT row and an IMV row."""
    duckdb.sql(f"""
        CREATE OR REPLACE TEMP TABLE qa_cohort AS
        FROM qa_hospitalization
        SELECT DISTINCT hospitalization_id
        WHERE {_ADULT}
            AND hospitalization_id IN ({_ICU_IDS})
            AND hospitalization_id IN ({_IMV_IDS})
    """)


def _imv_24h_count() -> int:
    """Cohort stays with >= IMV_MIN_HOURS of approximate IMV time."""
    return _scalar(f"""
        WITH rows AS (
            FROM qa_respiratory_support
            SEMI JOIN qa_cohort USING (hospitalization_id)
            SELECT
                hospitalization_id
                , is_imv: lower(trim(device_category)) = 'imv'
                , hours: (epoch(LEAD(recorded_dttm) OVER (
                    PARTITION BY hospitalization_id ORDER BY recorded_dttm)) - epoch(recorded_dttm)) / 3600.0
        ), stays AS (
            FROM rows
            SELECT hospitalization_id
                , imv_hours: sum(CASE WHEN is_imv THEN least(coalesce(hours, 0), {IMV_ROW_CAP_HOURS}) ELSE 0 END)
            GROUP BY hospitalization_id
        )
        FROM stays SELECT count(*) WHERE imv_hours >= {IMV_MIN_HOURS}
    """)


def _coverage(ctx: Ctx, table: str, col: str, value: str) -> int | None:
    """Cohort stays with any row of <table> whose <col> is <value>; None if the table cannot say."""
    if not _has(ctx, table, col):
        return None
    if table == 'code_status':
        if not _has(ctx, 'code_status', 'patient_id') or not _has(ctx, 'hospitalization', 'patient_id'):
            return None
        return _scalar(f"""
            FROM qa_cohort JOIN qa_hospitalization USING (hospitalization_id)
            SELECT count(DISTINCT hospitalization_id)
            WHERE patient_id IN (FROM qa_code_status SELECT patient_id
                                 WHERE lower(trim({col})) IS NOT NULL)
        """)
    return _scalar(f"""
        FROM qa_{table} SEMI JOIN qa_cohort USING (hospitalization_id)
        SELECT count(DISTINCT hospitalization_id)
        WHERE lower(trim({col})) = '{value}'
    """)


COVERAGE_ITEMS = (('weight_kg', 'vitals', 'vital_category'),
                  ('rass', 'patient_assessments', 'assessment_category'),
                  ('ph_arterial', 'labs', 'lab_category'),
                  ('po2_arterial', 'labs', 'lab_category'),
                  ('code_status', 'code_status', 'code_status_category'))


def check_funnel(ctx: Ctx) -> CheckResult:
    """B: hospitalizations -> adults -> ICU -> IMV -> IMV >= 24 h; coverage of key items."""
    n_all = _scalar('SELECT count(DISTINCT hospitalization_id) FROM qa_hospitalization')
    n_adult = _scalar(f'SELECT count(DISTINCT hospitalization_id) FROM qa_hospitalization WHERE {_ADULT}')
    n_icu = _scalar(f'SELECT count(DISTINCT hospitalization_id) FROM qa_hospitalization '
                    f'WHERE {_ADULT} AND hospitalization_id IN ({_ICU_IDS})')
    n_cohort = _scalar('SELECT count(*) FROM qa_cohort')
    n_24 = _imv_24h_count() if n_cohort else 0
    funnel = pl.DataFrame({
        'step': ['hospitalizations', 'adults (age >= 18)', 'with an ICU stay', 'any IMV (light cohort)',
                 f'IMV >= {IMV_MIN_HOURS} h (approximate)'],
        'n_hosp': [n_all, n_adult, n_icu, n_cohort, n_24]})
    # the summary quotes the funnel exactly as b_funnel.csv shows it
    shown, exact_at = _chain(funnel['n_hosp'].to_list())
    cohort_exact = exact_at[3]
    out = []
    if not n_cohort:
        out.append(SummaryRow('B', 'light cohort', 'FAIL', '0 stays', '> 0',
                              'no study-like hospitalizations: adults with an ICU ADT row and an IMV row'))
    else:
        out.append(SummaryRow('B', 'light cohort', 'INFO', f'{shown[3]} adult ICU stays with IMV', '', ''))
        out.append(SummaryRow('B', f'IMV >= {IMV_MIN_HOURS} h (approximate)', 'INFO',
                              f'{shown[4]} stays', '',
                              f'each IMV row lasts until the next respiratory row, capped at {IMV_ROW_CAP_HOURS} h'))
    cov_rows = []
    for item, table, col in COVERAGE_ITEMS:
        n = _coverage(ctx, table, col, item) if n_cohort else None
        share = n / n_cohort if (n is not None and n_cohort) else None
        cov_rows.append({'item': item, 'n_hosp': n,
                         'pct_of_cohort': None if share is None else round(100 * share, 1)})
        if n is not None and n_cohort:
            # a share is shown only where the count, the cohort and the stays without are all publishable
            n_txt = nest_mask(n, cohort_exact)
            exact = n_txt == str(n) and shown[3] == str(n_cohort)
            pct = fmt_pct(share, n, n_cohort - n) if exact else ''
            shown_cov = pct or f'{n_txt} stays'
        if item == 'weight_kg' and n_cohort:
            warn_below, fail_below = WEIGHT_COVERAGE
            s = share or 0.0
            status = 'FAIL' if s < fail_below else 'WARN' if s < warn_below else 'PASS'
            out.append(SummaryRow('B', 'weight coverage', status,
                                  'table or column absent' if n is None else
                                  f'{shown_cov} of the light cohort has a weight',
                                  f'>= {100 * warn_below:.0f}% PASS, < {100 * fail_below:.0f}% FAIL',
                                  'weight drives propofol mcg/kg/min and the cohort weight QC'))
        elif n_cohort:
            out.append(SummaryRow('B', f'coverage {item}', 'INFO',
                                  'table or column absent' if n is None else
                                  f'{shown_cov} of the light cohort', '', ''))
    years = (duckdb.sql('FROM qa_hospitalization SEMI JOIN qa_cohort USING (hospitalization_id) '
                        'SELECT min_year: min(year(admission_dttm)), max_year: max(year(admission_dttm))').pl()
             if n_cohort else pl.DataFrame({'min_year': [None], 'max_year': [None]},
                                           schema={'min_year': pl.Int64, 'max_year': pl.Int64}))
    frames = {'b_funnel': funnel,
              'b_coverage': pl.DataFrame(cov_rows, schema={'item': pl.String, 'n_hosp': pl.Int64,
                                                           'pct_of_cohort': pl.Float64}, orient='row'),
              'b_years': years}
    return frames, out


# ── Sedative rows; C1 presence; C2 mapping; MAR and dose sanity; G years; H crosswalks ──

# which -> (CLIF table, report label, mCIDE mar_action_category set)
MEDS = {'cont': ('medication_admin_continuous', 'continuous', MAR_CONT),
        'intm': ('medication_admin_intermittent', 'intermittent', MAR_INTM)}
MED_VIEW_COLUMNS = REQUIRED_COLUMNS['medication_admin_continuous']
KEYWORD_FLAGS = {'cont': {'bolus': r'\bbolus\b', 'push': r'\bpush\b', 'prn': r'\bprn\b'},
                 'intm': {'drip': r'\bdrip\b', 'infusion': r'\binfusion\b', '/hr': r'/\s*(hr|hour)\b'}}


def _in_list(values) -> str:
    return ', '.join(_sql_str(v) for v in values)


def _keyword_pattern(drug: str) -> str:
    return r'\b(' + '|'.join(NAME_KEYWORDS[drug]) + r')\b'


def _ready_meds(ctx: Ctx) -> list[tuple[str, str, str, set]]:
    """(which, table, label, mar set) for each med table with the columns the med views need."""
    return [(w, t, label, mar) for w, (t, label, mar) in MEDS.items() if _has(ctx, t, *MED_VIEW_COLUMNS)]


def build_med_views(ctx: Ctx) -> None:
    """qa_med_<which>: the cohort's rows of each med table, categories lowercased, with is_dosed.

    qa_sed_<which> (a temp table, the converter's input) keeps the study drugs.
    A dosed row has med_dose > 0 and is not a stop / not_given action (by
    mar_action_category, else by MAR_NAME_STOP_REGEX on mar_action_name).
    """
    ready = {w for w, *_ in _ready_meds(ctx)}
    for which, (table, _, _) in MEDS.items():
        if which not in ready:
            duckdb.sql(f'DROP TABLE IF EXISTS qa_sed_{which}')
            duckdb.sql(f'DROP VIEW IF EXISTS qa_med_{which}')
            continue
        cols = _cols(table)
        grp = 'lower(trim(med_group))' if 'med_group' in cols else 'NULL::VARCHAR'
        mcat = 'lower(trim(mar_action_category))' if 'mar_action_category' in cols else 'NULL::VARCHAR'
        mraw = 'mar_action_category' if 'mar_action_category' in cols else 'NULL::VARCHAR'
        mname = 'mar_action_name' if 'mar_action_name' in cols else 'NULL::VARCHAR'
        duckdb.sql(f"""
            CREATE OR REPLACE VIEW qa_med_{which} AS
            WITH m AS (
                FROM qa_{table}
                SEMI JOIN qa_cohort USING (hospitalization_id)
                SELECT
                    hospitalization_id
                    , admin_dttm
                    , med_name
                    , med_category_raw: med_category
                    , med_category: lower(trim(med_category))
                    , med_group: {grp}
                    , med_dose: TRY_CAST(med_dose AS DOUBLE)
                    , med_dose_unit
                    , mar_action_name: {mname}
                    , mar_action_category_raw: {mraw}
                    , mar_action_category: {mcat}
            )
            FROM m
            SELECT
                *
                , is_dosed: coalesce(med_dose > 0, false) AND NOT coalesce(
                    CASE WHEN mar_action_category IS NOT NULL
                         THEN mar_action_category IN ('stop', 'not_given')
                         ELSE regexp_matches(lower(mar_action_name), '{MAR_NAME_STOP_REGEX}') END, false)
        """)
        duckdb.sql(f'CREATE OR REPLACE TEMP TABLE qa_sed_{which} AS '
                   f'FROM qa_med_{which} WHERE med_category IN ({_in_list(STUDY_DRUGS)})')


def check_presence(ctx: Ctx) -> CheckResult:
    """C1: each study sedative in each table; other sedatives and paralytics."""
    ready = {w for w, *_ in _ready_meds(ctx)}
    drug_sets = [(d, 'study') for d in STUDY_DRUGS] + [(d, 'info') for d in INFO_DRUGS] + \
                [(d, 'nmb') for d in NMB_DRUGS]
    rows, out, any_nmb = [], [], False
    for which, (_, label, _) in MEDS.items():
        counts = {}
        if which in ready:
            counts = {r[0]: (r[1], r[2]) for r in duckdb.sql(f"""
                FROM qa_med_{which}
                SELECT med_category, count(DISTINCT hospitalization_id), count(*)
                WHERE med_category IN ({_in_list(d for d, _ in drug_sets)})
                GROUP BY ALL""").fetchall()}
        for drug, kind in drug_sets:
            n_hosp, n_rows = counts.get(drug, (0, 0))
            rows.append({'table': label, 'drug': drug, 'drug_set': kind, 'n_hosp': n_hosp, 'n_rows': n_rows})
        present = [d for d in STUDY_DRUGS if counts.get(d, (0, 0))[0]]
        out.append(SummaryRow('C1', f'study sedatives in {label}', 'PASS' if present else 'FAIL',
                              f'{len(present)} of {len(STUDY_DRUGS)} study drugs', '>= 1', ''))
        out.extend(SummaryRow('C1', f'{label} {d}', 'WARN', 'absent', 'present', '')
                   for d in STUDY_DRUGS if present and d not in present)
        info = [d for d in INFO_DRUGS if counts.get(d, (0, 0))[0]]
        out.append(SummaryRow('C1', f'{label} other sedatives', 'INFO',
                              f'{len(info)} of {len(INFO_DRUGS)} ({", ".join(INFO_DRUGS)})', '', ''))
        any_nmb = any_nmb or any(counts.get(d, (0, 0))[0] for d in NMB_DRUGS)
    out.append(SummaryRow('C1', 'paralytics', 'PASS' if any_nmb else 'WARN',
                          'charted' if any_nmb else 'none charted', 'charted',
                          '' if any_nmb else 'the study excludes stays on neuromuscular blockade, '
                                             'which needs paralytic rows'))
    return {'c1_presence': pl.DataFrame(rows)}, out


def _rare_values(source: str, col: str, known) -> list[str]:
    """Values of col outside known that fewer than 10 stays of source use (free text stays at the site)."""
    return [v for v, n in duckdb.sql(f'FROM {source} SELECT {col}, count(DISTINCT hospitalization_id) '
                                     'GROUP BY ALL').fetchall()
            if v is not None and v not in known and n < MIN_CELL]


def _collapsed(col: str, rare: list[str]) -> str:
    """SQL for col with each rare value shown as OTHER_VALUE."""
    return f'CASE WHEN {col} IN ({_in_list(rare)}) THEN {_sql_str(OTHER_VALUE)} ELSE {col} END' if rare else col


_EPIDURAL = f"regexp_matches(lower(coalesce(med_name, '')), {_sql_str(EPIDURAL_REGEX)})"


def check_mapping(ctx: Ctx) -> CheckResult:
    """C2: med_name keyword -> med_category and back; sedative med_category spelling; 3.0 med_group.

    A name that also names a local anaesthetic or a neuraxial route (EPIDURAL_REGEX) is an
    epidural mix: it is left out of the name -> category share (bupivacaine is the right
    category for it) and counts as not named for the drug when charted under the drug itself,
    where it would enter the drug's exposure.
    """
    rows, out = [], []
    keywords = ', '.join(f'({_sql_str(d)}, {_sql_str(_keyword_pattern(d))})' for d in STUDY_DRUGS)
    for which, table, label, _ in _ready_meds(ctx):
        duckdb.sql(f"""
            CREATE OR REPLACE VIEW qa_kw_{which} AS
            FROM qa_med_{which} m
            JOIN (VALUES {keywords}) k(keyword_drug, pattern)
                ON regexp_matches(lower(m.med_name), k.pattern)
            SELECT m.*, k.keyword_drug, epidural_mix: {_EPIDURAL}
        """)
        rare = _rare_values(f'qa_med_{which}', 'med_category', KNOWN_MED_CATEGORIES)
        frame = duckdb.sql(f"""
            FROM qa_kw_{which}
            SELECT
                "table": {_sql_str(label)}
                , keyword_drug
                , epidural_mix
                , med_category: {_collapsed('med_category', rare)}
                , n_hosp: count(DISTINCT hospitalization_id)
                , n_rows: count(*)
            GROUP BY ALL
            ORDER BY keyword_drug, epidural_mix, n_rows DESC
        """).pl()
        rows.append(frame)
        for drug in STUDY_DRUGS:
            d = _sql_str(drug)
            n, n_bad, h_bad, h_good = _sides(f'qa_kw_{which}', f'med_category IS DISTINCT FROM {d}',
                                             f'keyword_drug = {d} AND NOT epidural_mix')
            if n:
                share = (n - n_bad) / n
                n_epi = _scalar(f'FROM qa_kw_{which} SELECT count(*) WHERE keyword_drug = {d} AND epidural_mix')
                out.append(SummaryRow('C2', f'{label} {drug} name -> category', grade_good_share(share),
                                      share_text(share, h_good, h_bad, f'rows naming {drug} mapped to {drug}'),
                                      f'>= {100 * GOOD_SHARE[0]:.0f}% PASS, < {100 * GOOD_SHARE[1]:.0f}% FAIL',
                                      'epidural mixes with a local anaesthetic are left out' if n_epi else ''))
            pat = _sql_str(_keyword_pattern(drug))
            n, n_bad, h_bad, h_good = _sides(
                f'qa_med_{which}', f"NOT regexp_matches(lower(coalesce(med_name, '')), {pat}) OR {_EPIDURAL}",
                f'med_category = {d}')
            if n:
                share = n_bad / n
                out.append(SummaryRow('C2', f'{label} {drug} rows not named for the drug',
                                      'WARN' if share > OFF_NAME_WARN else 'PASS',
                                      share_text(share, h_bad, h_good, f'{drug} rows whose med_name does not name it'),
                                      f'<= {100 * OFF_NAME_WARN:.0f}% PASS, else WARN',
                                      'another drug (e.g. remifentanil) or an epidural mix under this med_category '
                                      'enters the study exposure: see h_med_names.csv' if n_bad else ''))
        n, n_bad, h_bad, h_good = _sides(f'qa_sed_{which}', 'med_category_raw <> med_category')
        share = n_bad / n if n else 0.0
        out.append(SummaryRow('C2', f'{label} med_category spelling', grade_bad_share(share),
                              share_text(share, h_bad, h_good, 'sedative rows not already lowercase without spaces'),
                              f'<= {100 * BAD_SHARE[0]:.0f}% PASS, > {100 * BAD_SHARE[1]:.0f}% FAIL',
                              'the study pipeline matches med_category exactly (e.g. propofol), '
                              'so these rows would be missed' if n_bad else ''))
        if ctx.clif_version == '3.0':
            if 'med_group' not in _cols(table):
                out.append(SummaryRow('C2', f'{label} med_group', 'WARN', 'missing', 'present', 'CLIF 3.0 column'))
                continue
            bad = []
            for d, g in sorted(MED_GROUP.items()):
                n, n_bad, h_bad, h_good = _sides(f'qa_sed_{which}', f'med_group IS DISTINCT FROM {_sql_str(g)}',
                                                 f'med_category = {_sql_str(d)}')
                if n and n_bad / n > BAD_SHARE[0]:
                    bad.append((d, n_bad / n, h_bad, h_good))
            out.extend(SummaryRow('C2', f'{label} {d} med_group', 'WARN',
                                  share_text(s, hb, hg, f'{d} rows not {MED_GROUP[d]}'), MED_GROUP[d], '')
                       for d, s, hb, hg in bad)
            if not bad:
                out.append(SummaryRow('C2', f'{label} med_group', 'PASS', 'as in the mCIDE', '', ''))
    schema = {'table': pl.String, 'keyword_drug': pl.String, 'epidural_mix': pl.Boolean, 'med_category': pl.String,
              'n_hosp': pl.Int64, 'n_rows': pl.Int64}
    frame = pl.concat([f.cast(schema) for f in rows]) if rows else pl.DataFrame(schema=schema)
    return {'c2_mapping': frame}, out


def check_mar_and_dose(ctx: Ctx) -> CheckResult:
    """A (on sedative rows): mar_action_category outside the mCIDE, and not_given spelled otherwise
    (intermittent); negative and unit-less doses."""
    mar_frames, dose_frames, out = [], [], []
    thr = f'<= {100 * BAD_SHARE[0]:.0f}% PASS, > {100 * BAD_SHARE[1]:.0f}% FAIL'
    known_mar = sorted(MAR_CONT | MAR_INTM)
    for which, table, label, mar in _ready_meds(ctx):
        rare = _rare_values(f'qa_sed_{which}', 'mar_action_category', known_mar)
        mv = duckdb.sql(f"""
            FROM qa_sed_{which}
            SELECT
                "table": {_sql_str(label)}
                , mar_action_category: {_collapsed('mar_action_category', rare)}
                , in_mcide: CASE WHEN mar_action_category IS NULL THEN NULL
                                 ELSE mar_action_category IN ({_in_list(sorted(mar))}) END
                , n_hosp: count(DISTINCT hospitalization_id)
                , n_rows: count(*)
            GROUP BY ALL
            ORDER BY n_rows DESC
        """).pl()
        mar_frames.append(mv)
        if 'mar_action_category' in _cols(table):
            n, n_out, h_bad, h_good = _sides(f'qa_sed_{which}',
                                             f'mar_action_category NOT IN ({_in_list(sorted(mar))})')
            share = n_out / n if n else 0.0
            out.append(SummaryRow('A', f'{label} mar_action_category values', grade_bad_share(share),
                                  share_text(share, h_bad, h_good, 'sedative rows outside the mCIDE set'), thr,
                                  f'allowed: {", ".join(sorted(mar))}'))
            if which == 'intm':
                n, n_bad, h_bad, h_good = _sides(
                    f'qa_sed_{which}', "mar_action_category = 'not_given' AND mar_action_category_raw <> 'not_given'")
                share = n_bad / n if n else 0.0
                out.append(SummaryRow('A', 'intermittent mar_action_category spelling', grade_bad_share(share),
                                      share_text(share, h_bad, h_good, 'sedative rows with not_given spelled otherwise'),
                                      thr, 'the study pipeline drops not_given doses by an exact, case-sensitive '
                                           'match, so these would count as doses given' if n_bad else ''))
        dv = duckdb.sql(f"""
            FROM qa_sed_{which}
            SELECT
                "table": {_sql_str(label)}
                , drug: med_category
                , n_rows_negative: count(*) FILTER (WHERE med_dose < 0)
                , n_hosp_negative: count(DISTINCT hospitalization_id) FILTER (WHERE med_dose < 0)
                , n_rows_no_unit: count(*) FILTER (WHERE med_dose IS NOT NULL
                                                   AND coalesce(trim(med_dose_unit), '') = '')
                , n_hosp_no_unit: count(DISTINCT hospitalization_id) FILTER (
                    WHERE med_dose IS NOT NULL AND coalesce(trim(med_dose_unit), '') = '')
                , n_hosp: count(DISTINCT hospitalization_id)
                , n_rows: count(*)
            GROUP BY ALL
            ORDER BY drug
        """).pl()
        dose_frames.append(dv)
        for metric, bad in (('negative doses', 'med_dose < 0'),
                            ('doses without a unit', "med_dose IS NOT NULL AND coalesce(trim(med_dose_unit), '') = ''")):
            n, n_bad, h_bad, h_good = _sides(f'qa_sed_{which}', bad)
            share = n_bad / n if n else 0.0
            out.append(SummaryRow('A', f'{label} {metric}', grade_bad_share(share),
                                  share_text(share, h_bad, h_good, 'sedative rows'), thr, ''))
    return {'a_mar_values': pl.concat(mar_frames, how='vertical_relaxed') if mar_frames else pl.DataFrame(),
            'a_dose_sanity': pl.concat(dose_frames, how='vertical_relaxed') if dose_frames else pl.DataFrame()}, out


def check_years(ctx: Ctx) -> CheckResult:
    """G: stays with each sedative by admission year (information only)."""
    frames, out = [], []
    for which, _, label, _ in _ready_meds(ctx):
        g = duckdb.sql(f"""
            FROM qa_sed_{which} JOIN qa_hospitalization USING (hospitalization_id)
            SELECT
                "table": {_sql_str(label)}
                , drug: med_category
                , admission_year: year(admission_dttm)
                , n_hosp: count(DISTINCT hospitalization_id)
            GROUP BY ALL
            ORDER BY drug, admission_year
        """).pl()
        frames.append(g)
        big = g.filter(pl.col('n_hosp') >= MIN_CELL)['admission_year']
        out.append(SummaryRow('G', f'{label} admission years', 'INFO',
                              f'{big.min()}-{big.max()}' if big.len() else 'no year with >= 10 stays',
                              '', 'years with >= 10 stays on any study sedative'))
    schema = {'table': pl.String, 'drug': pl.String, 'admission_year': pl.Int64, 'n_hosp': pl.Int64}
    return {'g_years': pl.concat([f.cast(schema) for f in frames]) if frames else pl.DataFrame(schema=schema)}, out


def check_crosswalks(ctx: Ctx) -> CheckResult:
    """H: med_name and mar_action_name strings used by >= 10 stays; route keywords in names.

    Per drug: the top TOP_NAMES names, plus every name that does not name the drug
    (names_the_drug false: another drug, or an epidural mix, under its med_category).
    """
    names, mars, flags, out = [], [], [], []
    pats = ', '.join(f'({_sql_str(d)}, {_sql_str(_keyword_pattern(d))})' for d in STUDY_DRUGS)
    for which, _, label, _ in _ready_meds(ctx):
        n = duckdb.sql(f"""
            WITH counts AS (
                FROM qa_sed_{which} s
                JOIN (VALUES {pats}) k(drug, pattern) ON k.drug = s.med_category
                SELECT med_category, med_name, pattern, n_hosp: count(DISTINCT hospitalization_id)
                GROUP BY ALL
                HAVING n_hosp >= {MIN_CELL}
            ), named AS (
                FROM counts
                SELECT "table": {_sql_str(label)}, med_category, med_name,
                    names_the_drug: regexp_matches(lower(coalesce(med_name, '')), pattern) AND NOT {_EPIDURAL},
                    n_hosp
            )
            FROM named
            SELECT *
            QUALIFY row_number() OVER (PARTITION BY med_category ORDER BY n_hosp DESC, med_name) <= {TOP_NAMES}
                OR NOT names_the_drug
            ORDER BY med_category, n_hosp DESC, med_name
        """).pl()
        names.append(n)
        mars.append(duckdb.sql(f"""
            FROM qa_sed_{which}
            SELECT "table": {_sql_str(label)}, mar_action_name, mar_action_category,
                n_hosp: count(DISTINCT hospitalization_id)
            GROUP BY ALL
            HAVING n_hosp >= {MIN_CELL}
            ORDER BY n_hosp DESC, mar_action_name
        """).pl())
        out.append(SummaryRow('H', f'{label} med_name strings', 'INFO',
                              f'{n.height} strings listed', '', f'top {TOP_NAMES} per drug, used by >= 10 stays'))
        for flag, pattern in KEYWORD_FLAGS[which].items():
            n_hosp, n_rows = duckdb.sql(f"""
                FROM qa_sed_{which}
                SELECT count(DISTINCT hospitalization_id), count(*)
                WHERE regexp_matches(lower(med_name), {_sql_str(pattern)})""").fetchone()
            flags.append({'table': label, 'flag': flag, 'n_hosp': n_hosp, 'n_rows': n_rows})
            out.append(SummaryRow('H', f'{label} names with "{flag}"', 'INFO',
                                  'see h_keyword_flags.csv' if n_hosp else 'none', '',
                                  'a bolus word in continuous, or an infusion word in intermittent, '
                                  'can mean a misrouted row'))
    s_names = {'table': pl.String, 'med_category': pl.String, 'med_name': pl.String, 'names_the_drug': pl.Boolean,
               'n_hosp': pl.Int64}
    s_mars = {'table': pl.String, 'mar_action_name': pl.String, 'mar_action_category': pl.String,
              'n_hosp': pl.Int64}
    return {'h_med_names': pl.concat([f.cast(s_names) for f in names]) if names else pl.DataFrame(schema=s_names),
            'h_mar_names': pl.concat([f.cast(s_mars) for f in mars]) if mars else pl.DataFrame(schema=s_mars),
            'h_keyword_flags': _frame(flags, {'table': pl.String, 'flag': pl.String, 'n_hosp': pl.Int64,
                                              'n_rows': pl.Int64})}, out


# ── The 3.0 converter; D routing; E conversion; F plausibility ──

PREFERRED = {'cont': CONT_PREFERRED, 'intm': INTM_PREFERRED}
CEILING = {'cont': CONT_CEILING, 'intm': INTM_CEILING}
DISPLAY = {'cont': CONT_DISPLAY, 'intm': INTM_DISPLAY}
# (issue label, the converter status that marks it, summary wording)
ROUTING = {'cont': ('amount unit in continuous', 'cannot convert amount to rate', 'rows with an amount unit'),
           'intm': ('rate unit in intermittent', 'cannot convert rate to amount', 'rows with a rate unit')}
VOLUME_STATUS = 'cannot convert volume to mass'
ALREADY_DETAILS = ('success: already the target unit', 'success: already the weight variant of the target')
# clifpy embeds the raw unit string in two statuses; it is replaced so rare strings stay at the site.
_UNIT_IN_STATUS = r'^original unit .+ (is not recognized|is a countable dosage form; not convertible)$'


def _refuse_clifpy(found: str):
    print(f"site_qa: run 'uv run --script code/qc/site_qa.py' "
          f"(found clifpy {found} without the 3.0 unit converter)", file=sys.stderr)
    raise SystemExit(3)


def check_clifpy() -> dict[str, str]:
    """The clifpy in use must carry the 3.0 unit converter; exit 3 otherwise."""
    import importlib.metadata as md
    import inspect
    try:
        version = md.version('clifpy')
    except md.PackageNotFoundError:
        _refuse_clifpy('(not installed)')
    if tuple(int(x) for x in re.findall(r'\d+', version)[:3]) < (3, 0, 0):
        _refuse_clifpy(version)
    try:
        import clifpy.utils.unit_converter as uc
    except Exception:
        _refuse_clifpy(version)
    if not (hasattr(uc, 'WEIGHT_FALLBACKS') and hasattr(uc, 'CONVERT_STATUS_DETAILS')
            and 'return_format' in inspect.signature(uc.convert_dose_units_by_med_category).parameters):
        _refuse_clifpy(version)
    try:
        direct = json.loads(md.distribution('clifpy').read_text('direct_url.json') or '{}')
    except Exception:
        direct = {}
    if direct.get('vcs_info', {}).get('commit_id'):
        source = direct['vcs_info']['commit_id']
    elif direct.get('dir_info', {}).get('editable'):
        source = 'editable install'
    else:
        source = 'installed package'
    return {'version': version, 'source': source}


def _table_exists(name: str) -> bool:
    return _scalar(f'SELECT count(*) FROM duckdb_tables() WHERE table_name = {_sql_str(name)}') > 0


def convert(ctx: Ctx, which: str) -> None:
    """qa_conv_<which>: qa_sed_<which> through clifpy's convert_dose_units_by_med_category."""
    if not _table_exists(f'qa_sed_{which}'):
        duckdb.sql(f'DROP TABLE IF EXISTS qa_conv_{which}')
        return
    if not _scalar(f'SELECT count(*) FROM qa_sed_{which}'):
        duckdb.sql(f"""
            CREATE OR REPLACE TEMP TABLE qa_conv_{which} AS
            FROM qa_sed_{which}
            SELECT *, med_dose_converted: NULL::DOUBLE, med_dose_unit_converted: NULL::VARCHAR,
                _convert_status: NULL::VARCHAR, _convert_status_details: NULL::VARCHAR,
                _unit_class: NULL::VARCHAR, _weight_source: NULL::VARCHAR
            WHERE false""")
        return
    from clifpy.utils.unit_converter import convert_dose_units_by_med_category
    vitals = None
    if _has(ctx, 'vitals', *REQUIRED_COLUMNS['vitals']):
        duckdb.sql("""
            CREATE OR REPLACE VIEW qa_weight AS
            FROM qa_vitals SEMI JOIN qa_cohort USING (hospitalization_id)
            SELECT hospitalization_id, recorded_dttm, vital_category: 'weight_kg',
                vital_value: TRY_CAST(vital_value AS DOUBLE)
            WHERE lower(trim(vital_category)) = 'weight_kg'""")
        vitals = duckdb.sql('FROM qa_weight')
    converted, _counts = convert_dose_units_by_med_category(
        duckdb.sql(f'FROM qa_sed_{which}'), vitals_df=vitals, preferred_units=PREFERRED[which],
        show_intermediate=True, override=True, weight_fallbacks=WEIGHT_FALLBACKS, return_format='duckdb')
    duckdb.sql(f'CREATE OR REPLACE TEMP TABLE qa_conv_{which} AS FROM converted')
    cols = {r[0] for r in duckdb.sql(f'DESCRIBE qa_conv_{which}').fetchall()}
    if '_convert_status_details' not in cols:
        _refuse_clifpy('output without _convert_status_details')
    for col in ('_unit_class', '_weight_source'):
        if col not in cols:
            duckdb.sql(f'ALTER TABLE qa_conv_{which} ADD COLUMN {col} VARCHAR')


def _conv_ready() -> list[tuple[str, str]]:
    return [(w, MEDS[w][1]) for w in MEDS if _table_exists(f'qa_conv_{w}')]


def _bad_thr() -> str:
    return f'<= {100 * BAD_SHARE[0]:.0f}% PASS, > {100 * BAD_SHARE[1]:.0f}% FAIL'


def _good_thr() -> str:
    return f'>= {100 * GOOD_SHARE[0]:.0f}% PASS, < {100 * GOOD_SHARE[1]:.0f}% FAIL'


def check_routing(ctx: Ctx) -> CheckResult:
    """D: continuous vs intermittent, read from the converter's status on dosed rows."""
    routing, info, ends, out = [], [], [], []
    ready = dict(_conv_ready())
    for which, label in ready.items():
        issue, status, wording = ROUTING[which]
        st = _sql_str(status)
        for drug, n_dosed, n_rows, n_hosp, h_good in duckdb.sql(f"""
                FROM qa_conv_{which}
                SELECT med_category, count(*),
                    count(*) FILTER (WHERE _convert_status = {st}),
                    count(DISTINCT hospitalization_id) FILTER (WHERE _convert_status = {st}),
                    count(DISTINCT hospitalization_id) FILTER (WHERE _convert_status IS DISTINCT FROM {st})
                WHERE is_dosed
                GROUP BY ALL ORDER BY ALL""").fetchall():
            share = n_rows / n_dosed
            routing.append({'table': label, 'drug': drug, 'issue': issue, 'n_hosp': n_hosp, 'n_rows': n_rows,
                            'pct_rows': round(100 * share, 1)})
            out.append(SummaryRow('D', f'{label} {drug} {wording}', grade_bad_share(share),
                                  share_text(share, n_hosp, h_good, 'dosed rows'), _bad_thr(),
                                  f'converter status: {status}'))
    if 'cont' in ready and 'intm' in ready:
        for drug, n_dosed, n_copy, h_copy, h_nocopy, n_same, h_same in duckdb.sql("""
                WITH c AS (
                    FROM qa_conv_cont
                    SELECT DISTINCT hospitalization_id, med_category, admin_dttm, med_dose,
                        unit: lower(trim(med_dose_unit)), _copy: true
                ), ct AS (
                    FROM qa_conv_cont SELECT DISTINCT hospitalization_id, med_category, admin_dttm, _same: true
                ), i AS (
                    FROM qa_conv_intm
                    SELECT hospitalization_id, med_category, admin_dttm, med_dose, unit: lower(trim(med_dose_unit))
                    WHERE is_dosed
                )
                FROM i
                LEFT JOIN c USING (hospitalization_id, med_category, admin_dttm, med_dose, unit)
                LEFT JOIN ct USING (hospitalization_id, med_category, admin_dttm)
                SELECT med_category, count(*),
                    count(*) FILTER (WHERE _copy), count(DISTINCT hospitalization_id) FILTER (WHERE _copy),
                    count(DISTINCT hospitalization_id) FILTER (WHERE _copy IS NULL),
                    count(*) FILTER (WHERE _same AND _copy IS NULL),
                    count(DISTINCT hospitalization_id) FILTER (WHERE _same AND _copy IS NULL)
                GROUP BY ALL ORDER BY ALL""").fetchall():
            share = n_copy / n_dosed
            routing.append({'table': 'intermittent', 'drug': drug, 'issue': 'copied in continuous',
                            'n_hosp': h_copy, 'n_rows': n_copy, 'pct_rows': round(100 * share, 1)})
            out.append(SummaryRow('D', f'intermittent {drug} rows copied in continuous', grade_bad_share(share),
                                  share_text(share, h_copy, h_nocopy, 'dosed rows'), _bad_thr(),
                                  'same stay, time, dose and unit in both tables would be counted twice'))
            info.append({'table': 'intermittent', 'drug': drug,
                         'item': 'same time as a continuous row, different unit or dose',
                         'n_hosp': h_same, 'n_rows': n_same, 'rows_per_stay': None})
    if 'cont' in ready:
        # NOTE: the last row per drug-stay comes from arg_max over a struct, not a CTE with
        # QUALIFY row_number(). A wrong-results issue first suspected in DuckDB 1.5.1 for the
        # QUALIFY form was not reproduced in a minimal case (2026-12-08); arg_max stays as the
        # simpler query.
        for drug, item, n in duckdb.sql(f"""
                WITH last_rows AS (
                    FROM qa_conv_cont
                    SELECT med_category, hospitalization_id,
                        last: arg_max({{'cat': mar_action_category, 'name': mar_action_name, 'dose': med_dose}},
                                      admin_dttm)
                    GROUP BY ALL
                )
                FROM last_rows
                SELECT med_category,
                    CASE WHEN last.cat = 'stop' OR (last.cat IS NULL
                              AND regexp_matches(lower(coalesce(last.name, '')), '{MAR_NAME_STOP_REGEX}'))
                         THEN 'stop action'
                         WHEN coalesce(last.dose, 0) = 0 THEN 'rate 0'
                         ELSE 'none' END,
                    count(*)
                GROUP BY ALL ORDER BY ALL""").fetchall():
            ends.append({'table': 'continuous', 'drug': drug, 'end_signal': item, 'n_hosp': n})
        for drug, n in duckdb.sql("""
                WITH s AS (FROM qa_conv_cont SELECT med_category, hospitalization_id, n: count(*) GROUP BY ALL)
                FROM s SELECT med_category, count(*) FILTER (WHERE n = 1) GROUP BY ALL ORDER BY ALL""").fetchall():
            info.append({'table': 'continuous', 'drug': drug, 'item': 'continuous drug-stays charted once',
                         'n_hosp': n, 'n_rows': n, 'rows_per_stay': None})
    if 'intm' in ready:
        for drug, n_rows, n_hosp in duckdb.sql("""
                FROM qa_conv_intm
                SELECT med_category, count(*), count(DISTINCT hospitalization_id)
                WHERE is_dosed AND _unit_class = 'amount'
                GROUP BY ALL ORDER BY ALL""").fetchall():
            info.append({'table': 'intermittent', 'drug': drug, 'item': 'amount-unit doses',
                         'n_hosp': n_hosp, 'n_rows': n_rows, 'rows_per_stay': round(n_rows / n_hosp, 1)})
    d_info = _frame(info, {'table': pl.String, 'drug': pl.String, 'item': pl.String, 'n_hosp': pl.Int64,
                           'n_rows': pl.Int64, 'rows_per_stay': pl.Float64})
    # counts stay in the CSVs: a total across drugs here would let a reader subtract their cells
    for item in ('continuous drug-stays charted once', 'same time as a continuous row, different unit or dose'):
        if not d_info.filter(pl.col('item') == item).is_empty():
            out.append(SummaryRow('D', item, 'INFO', 'per drug in d_info.csv', '',
                                  'a bolus from the bag also looks like this' if 'same time' in item else ''))
    if ends:
        out.append(SummaryRow('D', 'continuous end signals', 'INFO', 'per drug in d_end_signals.csv', '',
                              'how the last continuous row of each drug-stay ends: stop action, rate 0 or none'))
    routing_f = _frame(routing, {'table': pl.String, 'drug': pl.String, 'issue': pl.String, 'n_hosp': pl.Int64,
                                 'n_rows': pl.Int64, 'pct_rows': pl.Float64})
    ends_f = _frame(ends, {'table': pl.String, 'drug': pl.String, 'end_signal': pl.String, 'n_hosp': pl.Int64})
    return {'d_routing': routing_f, 'd_info': d_info, 'd_end_signals': ends_f}, out


def check_conversion(ctx: Ctx) -> CheckResult:
    """E: success share per drug (dosed rows), volume-only rates, how successes were reached."""
    status_f, details_f, units_f, weight_f, out = [], [], [], [], []
    generic = r"regexp_replace(_convert_status, " + _sql_str(_UNIT_IN_STATUS) + r", 'original unit <unit> \1')"
    for which, label in _conv_ready():
        lab = _sql_str(label)
        st = duckdb.sql(f"""
            FROM qa_conv_{which}
            SELECT "table": {lab}, drug: med_category, _convert_status: {generic},
                n_hosp: count(DISTINCT hospitalization_id), n_rows: count(*)
            WHERE is_dosed
            GROUP BY ALL ORDER BY drug, n_rows DESC""").pl()
        status_f.append(st)
        for drug in st['drug'].unique().sort().to_list():
            n, n_bad, h_bad, h_good = _sides(f'qa_conv_{which}', "_convert_status IS DISTINCT FROM 'success'",
                                             f'is_dosed AND med_category = {_sql_str(drug)}')
            share = (n - n_bad) / n
            out.append(SummaryRow('E', f'{label} {drug} conversion', grade_good_share(share),
                                  share_text(share, h_good, h_bad, f'dosed rows converting to {PREFERRED[which][drug]}'),
                                  _good_thr(), ''))
        n_all, n_vol, h_vol, h_novol = _sides(f'qa_conv_{which}', f"_convert_status = '{VOLUME_STATUS}'", 'is_dosed')
        share = n_vol / n_all if n_all else 0.0
        out.append(SummaryRow('E', f'{label} volume-only rates', grade_bad_share(share),
                              share_text(share, h_vol, h_novol, 'dosed rows'), _bad_thr(),
                              'a volume (e.g. mL/hr) cannot be turned into a dose without the concentration'))
        det = duckdb.sql(f"""
            FROM qa_conv_{which}
            SELECT "table": {lab}, drug: med_category, _convert_status_details,
                n_rows: count(*), n_hosp: count(DISTINCT hospitalization_id)
            WHERE is_dosed AND _convert_status = 'success'
            GROUP BY ALL ORDER BY drug, n_rows DESC""").pl()
        details_f.append(det)
        if not det.is_empty():
            n_ok, n_already, h_already, h_converted = _sides(
                f'qa_conv_{which}', f'_convert_status_details IN ({_in_list(ALREADY_DETAILS)})',
                "is_dosed AND _convert_status = 'success'")
            share = n_already / n_ok
            out.append(SummaryRow('E', f'{label} successes already in the target unit', 'INFO',
                                  share_text(share, h_already, h_converted, 'converted rows'), '',
                                  'high = the site charts in the study units already'))
        units_f.append(duckdb.sql(f"""
            WITH r AS (
                FROM qa_conv_{which} SELECT hospitalization_id, med_category, med_dose_unit, _unit_class
                WHERE is_dosed
            ), u AS (
                FROM r SELECT med_category, med_dose_unit, n: count(DISTINCT hospitalization_id) GROUP BY ALL
            )
            FROM r JOIN u ON r.med_category = u.med_category AND r.med_dose_unit IS NOT DISTINCT FROM u.med_dose_unit
            SELECT "table": {lab}, drug: r.med_category,
                med_dose_unit: CASE WHEN u.n < {MIN_CELL} THEN '(rare unit)' ELSE r.med_dose_unit END,
                r._unit_class, n_hosp: count(DISTINCT r.hospitalization_id)
            GROUP BY ALL ORDER BY drug, n_hosp DESC""").pl())
        weight_f.append(duckdb.sql(f"""
            FROM qa_conv_{which}
            SELECT "table": {lab}, drug: med_category, _weight_source: coalesce(_weight_source, 'none'),
                n_hosp: count(DISTINCT hospitalization_id), n_rows: count(*)
            WHERE is_dosed
            GROUP BY ALL ORDER BY drug, n_rows DESC""").pl())
        h_nowt = _scalar(f"FROM qa_conv_{which} SELECT count(DISTINCT hospitalization_id) "
                         "WHERE is_dosed AND _convert_status LIKE '%weight_kg is missing'")
        out.append(SummaryRow('E', f'{label} rows needing a weight without one', 'INFO',
                              'some (see e_status.csv)' if h_nowt else 'none',
                              '', "weight: last before the dose, else the stay's earliest"))
    schemas = {
        'e_status': {'table': pl.String, 'drug': pl.String, '_convert_status': pl.String,
                     'n_hosp': pl.Int64, 'n_rows': pl.Int64},
        'e_details': {'table': pl.String, 'drug': pl.String, '_convert_status_details': pl.String,
                      'n_rows': pl.Int64, 'n_hosp': pl.Int64},
        'e_units': {'table': pl.String, 'drug': pl.String, 'med_dose_unit': pl.String, '_unit_class': pl.String,
                    'n_hosp': pl.Int64},
        'e_weight': {'table': pl.String, 'drug': pl.String, '_weight_source': pl.String,
                     'n_hosp': pl.Int64, 'n_rows': pl.Int64},
    }
    parts = dict(zip(schemas, (status_f, details_f, units_f, weight_f)))
    return {k: pl.concat([f.cast(s) for f in parts[k]]) if parts[k] else pl.DataFrame(schema=s)
            for k, s in schemas.items()}, out


PCTILES = (('p1', 0.01), ('p5', 0.05), ('p25', 0.25), ('p50', 0.5), ('p75', 0.75), ('p95', 0.95), ('p99', 0.99))


def check_plausibility(ctx: Ctx) -> CheckResult:
    """F: converted doses (clinical units) against the pipeline's ceilings."""
    frames, out = [], []
    q = ', '.join(f'{name}: round(quantile_cont(med_dose_converted * factor, {p}), 4)' for name, p in PCTILES)
    for which, label in _conv_ready():
        drugs = ', '.join(f'({_sql_str(d)}, {f}, {_sql_str(u)}, {CEILING[which][d]})'
                          for d, (f, u) in DISPLAY[which].items())
        f = duckdb.sql(f"""
            FROM qa_conv_{which} r
            JOIN (VALUES {drugs}) d(drug, factor, display_unit, ceiling) ON r.med_category = d.drug
            SELECT
                "table": {_sql_str(label)}
                , drug
                , display_unit
                , ceiling_display: round(any_value(ceiling * factor), 4)
                , n_hosp: count(DISTINCT hospitalization_id)
                , {q}
                , pct_above_ceiling: round(100 * avg(CASE WHEN med_dose_converted > ceiling THEN 1.0 ELSE 0.0 END), 1)
                , n_hosp_above: count(DISTINCT hospitalization_id) FILTER (WHERE med_dose_converted > ceiling)
                , n_hosp_below: count(DISTINCT hospitalization_id) FILTER (WHERE med_dose_converted <= ceiling)
            WHERE r.is_dosed AND r._convert_status = 'success' AND r.med_dose_converted IS NOT NULL
            GROUP BY ALL
            ORDER BY drug""").pl()
        frames.append(f.drop('n_hosp_below'))
        for r in f.iter_rows(named=True):
            status = 'FAIL' if r['p50'] > r['ceiling_display'] else grade_bad_share(r['pct_above_ceiling'] / 100)
            value = ('n/a (<10 stays)' if r['n_hosp'] < MIN_CELL else
                     f"median {r['p50']:g} {r['display_unit']}; "
                     + share_text(r['pct_above_ceiling'] / 100, r['n_hosp_above'], r['n_hosp_below'],
                                  'doses above the ceiling'))
            out.append(SummaryRow('F', f"{label} {r['drug']} dose plausibility", status, value,
                                  f"ceiling {r['ceiling_display']:g} {r['display_unit']} (outlier config, "
                                  f'{CEILINGS_READ}); median above it FAIL', 'catches mg <-> mcg mix-ups'))
    schema = {'table': pl.String, 'drug': pl.String, 'display_unit': pl.String, 'ceiling_display': pl.Float64,
              'n_hosp': pl.Int64, **{n: pl.Float64 for n, _ in PCTILES}, 'pct_above_ceiling': pl.Float64,
              'n_hosp_above': pl.Int64}
    return {'f_doses': pl.concat([f.cast(schema) for f in frames]) if frames else pl.DataFrame(schema=schema)}, out


# ── Outputs: masking per CSV, summary, report, funnel figure ──

CHECK_ORDER = ['A', 'B', 'C1', 'C2', 'D', 'E', 'F', 'G', 'H']
CHECK_TITLES = {'A': 'Tables and columns', 'B': 'Cohort funnel and coverage', 'C1': 'Sedative presence',
                'C2': 'Name -> category mapping', 'D': 'Continuous vs intermittent routing',
                'E': 'Unit conversion (clifpy 3.0 converter)', 'F': 'Dose plausibility',
                'G': 'Coverage over time', 'H': 'Mapping crosswalks'}
STATUS_RANK = {'FAIL': 3, 'WARN': 2, 'PASS': 1, 'INFO': 0}
_PCTILE_NAMES = [n for n, _ in PCTILES]

# mask_frame keyword arguments per CSV stem; every frame a check returns must have one.
# 'ancestor' names the published population each row's counts nest in: 'cohort' (the light
# cohort) or ('drug', <column>), the stays on that row's drug in its table (c1_presence).
_DRUG = ('drug', 'drug')
MASK_SPECS: dict[str, dict] = {
    'a_tables': {'hosp_cols': {}},
    'a_datetime_types': {'hosp_cols': {}},
    'a_category_case': {'hosp_cols': {'n_rows_not_lowercase': []}},
    'a_mar_values': {'hosp_cols': {'n_hosp': ['n_rows']}, 'group_cols': ['table'], 'ancestor': 'cohort'},
    'a_dose_sanity': {'hosp_cols': {'n_hosp': ['n_rows'], 'n_hosp_negative': ['n_rows_negative'],
                                    'n_hosp_no_unit': ['n_rows_no_unit']},
                      'row_parents': {'n_hosp_negative': 'n_hosp', 'n_hosp_no_unit': 'n_hosp'}, 'ancestor': _DRUG},
    'b_years': {'hosp_cols': {}},
    'c1_presence': {'hosp_cols': {'n_hosp': ['n_rows']}, 'ancestor': 'cohort'},
    'c2_mapping': {'hosp_cols': {'n_hosp': ['n_rows']}, 'group_cols': ['table', 'keyword_drug'],
                   'ancestor': ('drug', 'med_category')},
    'd_routing': {'hosp_cols': {'n_hosp': ['n_rows']}, 'pct_cols': {'pct_rows': 'n_hosp'}, 'ancestor': _DRUG},
    'd_end_signals': {'hosp_cols': {'n_hosp': []}, 'group_cols': ['table', 'drug'], 'partition': True,
                      'ancestor': _DRUG},
    'd_info': {'hosp_cols': {'n_hosp': ['n_rows']}, 'pct_cols': {'rows_per_stay': 'n_hosp'}, 'ancestor': _DRUG},
    'e_status': {'hosp_cols': {'n_hosp': ['n_rows']}, 'group_cols': ['table', 'drug'], 'ancestor': _DRUG},
    'e_details': {'hosp_cols': {'n_hosp': ['n_rows']}, 'group_cols': ['table', 'drug'], 'ancestor': _DRUG},
    'e_units': {'hosp_cols': {'n_hosp': []}, 'group_cols': ['table', 'drug'], 'ancestor': _DRUG},
    'e_weight': {'hosp_cols': {'n_hosp': ['n_rows']}, 'group_cols': ['table', 'drug'], 'ancestor': _DRUG},
    'f_doses': {'hosp_cols': {'n_hosp': [], 'n_hosp_above': []}, 'row_parents': {'n_hosp_above': 'n_hosp'},
                'pct_cols': {'pct_above_ceiling': 'n_hosp_above'},
                'pctile_cols': _PCTILE_NAMES, 'pctile_n_col': 'n_hosp', 'ancestor': _DRUG},
    'g_years': {'hosp_cols': {'n_hosp': []}, 'group_cols': ['table', 'drug'], 'partition': True,
                'ancestor': _DRUG},
    'h_med_names': {'hosp_cols': {'n_hosp': []}, 'ancestor': ('drug', 'med_category')},
    'h_mar_names': {'hosp_cols': {'n_hosp': []}, 'ancestor': 'cohort'},
    'h_keyword_flags': {'hosp_cols': {'n_hosp': ['n_rows']}, 'ancestor': 'cohort'},
}
# Nested counts (each a subset of the one before, or of the light cohort): masked in _mask_all.
NESTED_SPECS = {'b_funnel': 'n_hosp', 'b_coverage': 'n_hosp'}


def _mask_all(frames: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Every frame as it may be written.

    The funnel is a chain; the light cohort's nearest exactly shown count is the ancestor of
    coverage, c1_presence and the cohort-wide frames, and each drug's stays (c1_presence, or
    the cohort's count where those are hidden) the ancestor of that drug's rows elsewhere.
    """
    masked: dict[str, pl.DataFrame] = {}
    cohort, cohort_exact, cohort_is_exact = None, None, False
    if 'b_funnel' in frames:
        f = frames['b_funnel']
        shown, exact_at = _chain(f['n_hosp'].to_list())
        masked['b_funnel'] = f.with_columns(pl.Series('n_hosp', shown, dtype=pl.String))
        idx = [i for i, s in enumerate(f['step'].to_list()) if s.startswith('any IMV')][0]
        cohort, cohort_exact = f['n_hosp'][idx], exact_at[idx]
        cohort_is_exact = shown[idx] == str(cohort)
    if 'b_coverage' in frames:
        c = frames['b_coverage']
        vals = c['n_hosp'].to_list()
        shown = [nest_mask(v, cohort_exact) for v in vals]
        # a share needs the count and the cohort shown exactly (then the stays without are >= 10 or 0)
        pct = [p if (v is not None and s == str(v) and cohort_is_exact) else None
               for p, v, s in zip(c['pct_of_cohort'].to_list(), vals, shown)]
        masked['b_coverage'] = c.with_columns(pl.Series('n_hosp', shown, dtype=pl.String),
                                              pl.Series('pct_of_cohort', pct, dtype=pl.Float64))
    drug_exact: dict[tuple, int | None] = {}

    def ancestors(df: pl.DataFrame, spec) -> list | None:
        if spec is None:
            return None
        if spec == 'cohort':
            return [cohort_exact] * df.height
        _, col = spec
        return [drug_exact.get((t, d), cohort_exact) for t, d in zip(df['table'].to_list(), df[col].to_list())]

    order = (['c1_presence'] if 'c1_presence' in frames else []) + [s for s in frames if s != 'c1_presence']
    for stem in order:
        df = frames[stem]
        if stem in NESTED_SPECS:
            continue
        if stem not in MASK_SPECS:
            raise KeyError(f'no mask spec for {stem}')
        spec = dict(MASK_SPECS[stem])
        anc = spec.pop('ancestor', None)
        masked[stem] = mask_frame(df, **spec, ancestors=ancestors(df, anc)) if df.width else df
        if stem == 'c1_presence' and df.height:
            for t, d, v, s in zip(df['table'].to_list(), df['drug'].to_list(), df['n_hosp'].to_list(),
                                  masked[stem]['n_hosp'].to_list()):
                drug_exact[(t, d)] = v if s == str(v) else cohort_exact
    return {s: masked[s] for s in frames}


def _md_table(headers: list[str], rows: list[list]) -> list[str]:
    def cell(x) -> str:
        return '' if x is None else str(x).replace('|', '\\|')

    return (['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
            + ['| ' + ' | '.join(cell(x) for x in r) + ' |' for r in rows])


def _funnel_png(funnel: pl.DataFrame, path: Path, site: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def length(s):
        # bars show only what the labels show: a masked step draws at its shown bound
        if s is None or s.startswith('<'):
            return 0
        return int(s.split(' ')[0])

    steps, shown = funnel['step'].to_list(), funnel['n_hosp'].to_list()
    fig, ax = plt.subplots(figsize=(7, 3))
    y = list(range(len(steps)))[::-1]
    ax.barh(y, [length(s) for s in shown], color='#0072B2')
    for yi, s in zip(y, shown):
        ax.text(0, yi, f' {s}', va='center', ha='left', color='white' if length(s) else 'black', fontsize=8)
    ax.set_yticks(y, steps, fontsize=8)
    ax.set_xlabel('hospitalizations')
    ax.set_title(f'Site eligibility QA — {site}: light cohort funnel', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _short_source(source: str) -> str:
    if re.fullmatch(r'[0-9a-f]{40}', source):
        return source[:7] + ('' if source == PIN_SHA else f' (not the pinned {PIN_SHA[:7]})')
    return source


def write_outputs(ctx: Ctx, results: list[CheckResult], provenance: dict[str, str]) -> Path:
    """Mask and write every frame, the summary, the report and the funnel figure; returns the report path."""
    out = ctx.out_dir
    out.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pl.DataFrame] = {}
    rows: list[SummaryRow] = []
    for f, r in results:
        frames.update(f)
        rows.extend(r)
    rows.sort(key=lambda r: CHECK_ORDER.index(r.check))
    masked = _mask_all(frames)
    for stem, df in masked.items():
        write_csv(df, out / f'{stem}.csv')
    write_csv(pl.DataFrame([vars(r) for r in rows], schema={k: pl.String for k in
                                                             ('check', 'metric', 'status', 'value', 'threshold',
                                                              'note')}, orient='row'),
              out / 'site_qa_summary.csv')
    n_fail = sum(r.status == 'FAIL' for r in rows)
    n_warn = sum(r.status == 'WARN' for r in rows)
    v = verdict(rows)
    hint = {'NOT YET ELIGIBLE': 'fix the FAIL items below and rerun',
            'ELIGIBLE PENDING REVIEW': 'the study team reviews the WARN items below',
            'ELIGIBLE': 'nothing to fix'}[v]
    lines = [f'# Site eligibility QA — {ctx.site}', '',
             f"clifpy {provenance['version']} @ {_short_source(provenance['source'])} · CLIF {ctx.clif_version}"
             f" · run {provenance['run_date']}", '',
             f'**Verdict: {v} ({n_fail} FAIL, {n_warn} WARN)**: {hint}.', '', '## Checks', '']
    table = []
    for c in CHECK_ORDER:
        rs = [r for r in rows if r.check == c]
        if not rs:
            continue
        worst = max(rs, key=lambda r: STATUS_RANK[r.status])
        graded = [r for r in rs if r.status != 'INFO']
        if worst.status in ('FAIL', 'WARN'):
            n = sum(r.status == worst.status for r in rs)
            key = f'{n} of {len(graded)} graded items {worst.status}; first: {worst.metric}: {worst.value}'
        elif worst.status == 'PASS':
            key = f'all {len(graded)} graded items pass'
        else:
            key = f'{worst.metric}: {worst.value}'
        table.append([f'{c} {CHECK_TITLES[c]}', worst.status, key])
    lines += _md_table(['Check', 'Status', 'Key result'], table)
    flagged = sorted((r for r in rows if r.status in ('FAIL', 'WARN')),
                     key=lambda r: (-STATUS_RANK[r.status], CHECK_ORDER.index(r.check)))
    if flagged:
        lines += ['', '## Items to fix or review', '']
        lines += _md_table(['Check', 'Item', 'Status', 'Result', 'Threshold', 'Note'],
                           [[r.check, r.metric, r.status, r.value, r.threshold, r.note] for r in flagged])
    if 'b_funnel' in masked:
        lines += ['', '## Light cohort funnel', '']
        lines += _md_table(['Step', 'Hospitalizations'], masked['b_funnel'].rows())
        _funnel_png(masked['b_funnel'], out / 'site_qa_funnel.png', ctx.site)
    lines += ['', '## Files', '',
              'Every row of every check is in site_qa_summary.csv; each check\'s detail is in its own CSV '
              'beside this report (a_*, b_*, c1_*, …). Counts of 1-9 hospitalizations are shown as <10; '
              'a count within 1-9 of the published count it belongs to as "<that count> minus <10"; '
              'a second count, hidden so that a small one cannot be recovered by subtraction, as "masked"; '
              'category strings used by fewer than 10 hospitalizations as "(other value)". '
              'No ID, timestamp or patient-level value is written.', '']
    report = out / 'site_qa_report.md'
    report.write_text('\n'.join(lines), encoding='utf-8')
    return report


def _setup_log(out_dir: Path):
    import logging
    log = logging.getLogger('site_qa')
    log.setLevel(logging.INFO)
    log.propagate = False
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    for h in (logging.FileHandler(out_dir / 'site_qa.log', mode='w', encoding='utf-8'), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def _skipped(reason: str) -> list[CheckResult]:
    return [({}, [SummaryRow(c, 'skipped', 'INFO', f'skipped: {reason}', '', '')])
            for c in ('C1', 'C2', 'D', 'E', 'F', 'G', 'H')]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', type=Path, default=PROJECT_ROOT / 'config' / 'config.json')
    ap.add_argument('--out-dir', type=Path, default=None)
    args = ap.parse_args(argv)
    try:
        ctx = load_config(args.config, args.out_dir)
        if not ctx.tables:
            raise QAConfigError(f'no CLIF tables (clif_<table>.{ctx.filetype}) found in {ctx.data_dir}')
    except QAConfigError as e:
        print(f'site_qa: {e}', file=sys.stderr)
        return 2
    try:
        clifpy = check_clifpy()
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 3
    from datetime import date
    provenance = {**clifpy, 'run_date': date.today().isoformat()}
    log = _setup_log(ctx.out_dir)
    log.info(f'site {ctx.site}: CLIF {ctx.clif_version}, {len(ctx.tables)} tables found')
    log.info(f"clifpy {clifpy['version']} @ {_short_source(clifpy['source'])}")
    duckdb.sql("SET TimeZone = 'UTC'")
    register_views(ctx)
    results = [check_tables(ctx)]
    if core_ready(ctx):
        build_cohort(ctx)
        results.append(check_funnel(ctx))
        n_cohort = _scalar('SELECT count(*) FROM qa_cohort')
    else:
        n_cohort = 0
        results.append(({}, [SummaryRow('B', 'light cohort', 'FAIL', 'cannot be built', '',
                                        'hospitalization, adt or respiratory_support lacks a required column')]))
    # counts live in b_funnel.csv, masked; the log says only whether the cohort exists
    log.info('light cohort built' if n_cohort else 'light cohort empty')
    if n_cohort:
        build_med_views(ctx)
        results += [check_presence(ctx), check_mapping(ctx), check_mar_and_dose(ctx)]
        for which in MEDS:
            try:
                convert(ctx, which)
            except SystemExit as e:
                return int(e.code) if isinstance(e.code, int) else 3
            log.info(f'converted {MEDS[which][1]} sedative rows')
        results += [check_routing(ctx), check_conversion(ctx), check_plausibility(ctx), check_years(ctx),
                    check_crosswalks(ctx)]
    else:
        results += _skipped('empty cohort')
    report = write_outputs(ctx, results, provenance)
    rows = [r for _, rs in results for r in rs]
    for c in CHECK_ORDER:
        st = [r.status for r in rows if r.check == c]
        if st:
            log.info(f'check {c}: {max(st, key=STATUS_RANK.get)}')
    log.info(f'verdict: {verdict(rows)} ({sum(r.status == "FAIL" for r in rows)} FAIL, '
             f'{sum(r.status == "WARN" for r in rows)} WARN)')
    log.info(f'report written: {report.name}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
