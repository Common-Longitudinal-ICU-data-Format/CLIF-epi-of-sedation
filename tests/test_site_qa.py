"""Tests for code/qc/site_qa.py (new-site eligibility QA).

The script runs in its own PEP 723 environment, so these tests load it by
path and never import clifpy: converter output is hand-built where needed.
Run: uv run --no-project --with pytest --with duckdb --with polars \
       --with pyyaml --with matplotlib pytest tests/test_site_qa.py
"""
import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path

import duckdb
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / 'code' / 'qc' / 'site_qa.py'


def load_module():
    spec = importlib.util.spec_from_file_location('site_qa', SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['site_qa'] = mod
    spec.loader.exec_module(mod)
    return mod


M = load_module()


def write_parquet(path: Path, sql: str) -> None:
    duckdb.sql(f"COPY ({sql}) TO '{path}' (FORMAT parquet)")


def write_config(tmp_path: Path, **over) -> Path:
    cfg = {
        'site_name': 'Test_Site',
        'data_directory': str(tmp_path / 'data'),
        'filetype': 'parquet',
        'timezone': 'US/Central',
    }
    cfg.update(over)
    (tmp_path / 'data').mkdir(parents=True, exist_ok=True)
    p = tmp_path / 'config.json'
    p.write_text(json.dumps(cfg))
    return p


# ── Task 1: header, config, discovery ─────────────────────────────────

def test_header_pins_full_sha():
    text = SCRIPT.read_text()
    block = re.search(r'^# /// script\n((?:#.*\n)+?)# ///$', text, re.M)
    assert block, 'no PEP 723 block'
    meta = tomllib.loads(''.join(line[2:] if line.startswith('# ') else line[1:]
                                 for line in block.group(1).splitlines(True)))
    clifpy = [d for d in meta['dependencies'] if d.startswith('clifpy')]
    assert len(clifpy) == 1
    sha = clifpy[0].rsplit('@', 1)[1]
    assert re.fullmatch(r'[0-9a-f]{40}', sha)
    assert sha == M.PIN_SHA
    assert meta['requires-python'] == '>=3.12'


def test_header_caps_the_tested_major_versions():
    # the lockfile resolved DuckDB 2 and Polars 2, which drop relation.fetchone(); the QA and the
    # converter were verified on DuckDB 1.x and Polars 1.x only
    text = SCRIPT.read_text(encoding='utf-8')
    block = re.search(r'^# /// script\n((?:#.*\n)+?)# ///$', text, re.M)
    meta = tomllib.loads(''.join(line[2:] if line.startswith('# ') else line[1:]
                                 for line in block.group(1).splitlines(True)))
    from packaging.requirements import Requirement
    reqs = {Requirement(d).name: Requirement(d).specifier for d in meta['dependencies']}
    for pkg, tested in (('duckdb', '1.5.1'), ('polars', '1.39.3')):
        assert tested in reqs[pkg], (pkg, str(reqs[pkg]))
        assert '2.0.1' not in reqs[pkg] and '2.0.0' not in reqs[pkg], (pkg, str(reqs[pkg]))


def test_load_config_missing_file(tmp_path):
    with pytest.raises(M.QAConfigError):
        M.load_config(tmp_path / 'nope.json', None)


def test_load_config_rejects_fst(tmp_path):
    with pytest.raises(M.QAConfigError, match='parquet'):
        M.load_config(write_config(tmp_path, filetype='fst'), None)


def test_load_config_missing_data_dir(tmp_path):
    with pytest.raises(M.QAConfigError):
        M.load_config(write_config(tmp_path, data_directory=str(tmp_path / 'missing')), None)


def test_load_config_default_out_dir(tmp_path):
    ctx = M.load_config(write_config(tmp_path), None)
    assert ctx.site == 'test_site'
    assert ctx.out_dir == M.PROJECT_ROOT / 'output_to_share' / 'test_site' / 'site_qa'
    assert M.load_config(write_config(tmp_path), tmp_path / 'o').out_dir == tmp_path / 'o'


def test_discover_both_file_names(tmp_path):
    d = tmp_path / 'data'
    d.mkdir()
    write_parquet(d / 'clif_patient.parquet', "SELECT 'p1' AS patient_id")
    write_parquet(d / 'medication_admin_continuous.parquet', "SELECT 'h1' AS hospitalization_id")
    found = M.discover_tables(d, 'parquet')
    assert found['patient'] == d / 'clif_patient.parquet'
    assert found['medication_admin_continuous'] == d / 'medication_admin_continuous.parquet'
    assert 'adt' not in found


def test_clif_version_inferred(tmp_path):
    cfg = write_config(tmp_path)
    d = tmp_path / 'data'
    write_parquet(d / 'clif_medication_admin_continuous.parquet',
                  "SELECT 'h1' AS hospitalization_id, 'given' AS mar_action_category")
    assert M.load_config(cfg, None).clif_version == '2.1'
    write_parquet(d / 'clif_medication_admin_continuous.parquet',
                  "SELECT 'h1' AS hospitalization_id, 'administered' AS mar_action_group")
    assert M.load_config(cfg, None).clif_version == '3.0'
    # the config value wins over the inference (the file above infers '3.0')
    assert M.load_config(write_config(tmp_path, clif_version='2.1'), None).clif_version == '2.1'


# ── Task 2: privacy layer, grading, verdict ──────────────────────────

def test_mask_small_counts_and_paired_rows():
    df = pl.DataFrame({'drug': ['a', 'b'], 'n_hosp': [7, 25], 'n_rows': [40, 300]})
    out = M.mask_frame(df, hosp_cols={'n_hosp': ['n_rows']})
    assert out['n_hosp'].to_list() == ['<10', '25'] and out['n_rows'].to_list() == ['masked', '300']


def test_zero_is_not_masked():
    out = M.mask_frame(pl.DataFrame({'n_hosp': [0], 'n_rows': [0]}), hosp_cols={'n_hosp': ['n_rows']})
    assert out['n_hosp'].to_list() == ['0']


def test_complementary_mask_hides_next_smallest():
    df = pl.DataFrame({'drug': ['p'] * 3, 'unit': ['mg', 'mcg', 'ml'], 'n_hosp': [5, 40, 12], 'n_rows': [9, 99, 30]})
    out = M.mask_frame(df, hosp_cols={'n_hosp': ['n_rows']}, group_cols=['drug'])
    assert out['n_hosp'].to_list() == ['<10', '40', 'masked']
    assert out['n_rows'].to_list() == ['masked', '99', 'masked']


def test_complementary_mask_whole_frame_group():
    df = pl.DataFrame({'year': [2020, 2021, 2022], 'n_hosp': [3, 50, 20]})
    out = M.mask_frame(df, hosp_cols={'n_hosp': []}, group_cols=[])
    assert out['n_hosp'].to_list() == ['<10', '50', 'masked']
    # no group_cols: no complementary masking
    assert M.mask_frame(df, hosp_cols={'n_hosp': []})['n_hosp'].to_list() == ['<10', '50', '20']


def test_pct_blank_when_numerator_small():
    df = pl.DataFrame({'n_hosp_flag': [4, 30], 'pct_rows_flag': [1.2, 3.4]})
    out = M.mask_frame(df, hosp_cols={'n_hosp_flag': []}, pct_cols={'pct_rows_flag': 'n_hosp_flag'})
    assert out['pct_rows_flag'].to_list() == [None, 3.4]


def test_pct_blank_when_numerator_complement_masked():
    df = pl.DataFrame({'g': ['x', 'x'], 'n_hosp': [4, 30], 'pct': [10.0, 90.0]})
    out = M.mask_frame(df, hosp_cols={'n_hosp': []}, group_cols=['g'], pct_cols={'pct': 'n_hosp'})
    assert out['n_hosp'].to_list() == ['<10', 'masked']
    assert out['pct'].to_list() == [None, None]


def test_percentiles_need_ten_hosp():
    df = pl.DataFrame({'n_hosp': [9, 10], 'p50': [1.0, 2.0]})
    out = M.mask_frame(df, hosp_cols={'n_hosp': []}, pctile_cols=['p50'], pctile_n_col='n_hosp')
    assert out['p50'].to_list() == [None, 2.0]


@pytest.mark.parametrize('col', ['hospitalization_id', 'patient_id', 'id', 'MRN', 'admin_dttm'])
def test_writer_refuses_id_columns(tmp_path, col):
    with pytest.raises(ValueError):
        M.write_csv(pl.DataFrame({col: [1]}), tmp_path / 'x.csv')


def test_writer_writes_clean_frame(tmp_path):
    M.write_csv(pl.DataFrame({'drug': ['p'], 'n_hosp': ['<10']}), tmp_path / 'sub' / 'x.csv')
    assert (tmp_path / 'sub' / 'x.csv').read_text().splitlines() == ['drug,n_hosp', 'p,<10']


def test_grades():
    assert [M.grade_bad_share(s) for s in (0.01, 0.02, 0.051)] == ['PASS', 'WARN', 'FAIL']
    assert [M.grade_good_share(s) for s in (0.98, 0.95, 0.89)] == ['PASS', 'WARN', 'FAIL']


def test_verdict():
    r = lambda s: M.SummaryRow('X', 'm', s, '', '', '')
    assert M.verdict([r('PASS'), r('INFO')]) == 'ELIGIBLE'
    assert M.verdict([r('PASS'), r('WARN')]) == 'ELIGIBLE PENDING REVIEW'
    assert M.verdict([r('WARN'), r('FAIL')]) == 'NOT YET ELIGIBLE'


# ── Fixture: a small synthetic CLIF 2.1-shaped site ───────────────────

def _stays(n: int) -> str:
    return (f"FROM range({n}) t(i) SELECT i, hospitalization_id: 'H' || lpad(i::VARCHAR, 3, '0'), "
            "patient_id: 'P' || lpad(i::VARCHAR, 3, '0'), "
            "t0: TIMESTAMPTZ '2024-03-01 08:00:00+00' + to_days(i::INTEGER)")


CONT_ROWS = [('propofol', 'PROPOFOL 10 MG/ML IV EMULSION', 30, 'mcg/kg/min', 'sedation'),
             ('midazolam', 'MIDAZOLAM 1 MG/ML INFUSION', 2, 'mg/hr', 'sedation'),
             ('fentanyl', 'FENTANYL CITRATE INFUSION', 50, 'mcg/hr', 'analgesia'),
             ('hydromorphone', 'HYDROMORPHONE INFUSION', 0.5, 'mg/hr', 'analgesia'),
             ('lorazepam', 'LORAZEPAM INFUSION', 1, 'mg/hr', 'sedation'),
             ('cisatracurium', 'CISATRACURIUM INFUSION', 3, 'mcg/kg/min', 'paralytics'),
             ('dexmedetomidine', 'DEXMEDETOMIDINE IN NS', 0.5, 'mcg/kg/hr', 'sedation')]
INTM_ROWS = [('propofol', 'PROPOFOL 10 MG/ML INJ', 20, 'mg', 'sedation'),
             ('midazolam', 'MIDAZOLAM 2 MG/2 ML INJ', 2, 'mg', 'sedation'),
             ('fentanyl', 'FENTANYL 50 MCG/ML INJ', 50, 'mcg', 'analgesia'),
             ('hydromorphone', 'HYDROMORPHONE 1 MG/ML INJ', 0.5, 'mg', 'analgesia'),
             ('lorazepam', 'LORAZEPAM 2 MG/ML INJ', 1, 'mg', 'sedation'),
             ('vecuronium', 'VECURONIUM 10 MG INJ', 10, 'mg', 'paralytics')]


def _values(rows) -> str:
    return ', '.join("('%s', '%s', %s, '%s', '%s')" % r for r in rows)


def base_tables(n: int) -> dict[str, str]:
    S = _stays(n)
    return {
        'patient': f"FROM ({S}) SELECT patient_id, sex_category: CASE WHEN i % 2 = 0 THEN 'Female' ELSE 'Male' END",
        'hospitalization': (f"FROM ({S}) SELECT patient_id, hospitalization_id, admission_dttm: t0, "
                            "discharge_dttm: t0 + INTERVAL 10 DAY, discharge_category: 'Home', "
                            "age_at_admission: 40 + i"),
        'adt': (f"FROM ({S}) SELECT hospitalization_id, in_dttm: t0, out_dttm: t0 + INTERVAL 5 DAY, "
                "location_category: 'icu'"),
        # hourly IMV rows for 0..30 h, then nasal cannula at 31 h: 31 h of IMV
        'respiratory_support': (f"FROM ({S}) CROSS JOIN range(32) h(k) SELECT hospitalization_id, "
                                "recorded_dttm: t0 + to_hours(k::INTEGER), "
                                "device_category: CASE WHEN k < 31 THEN 'IMV' ELSE 'Nasal Cannula' END, "
                                "mode_category: CASE WHEN k < 31 THEN 'Assist Control-Volume Control' END"),
        'vitals': (f"(FROM ({S}) SELECT hospitalization_id, recorded_dttm: t0 - INTERVAL 1 HOUR, "
                   "vital_category: 'weight_kg', vital_value: 80.0) UNION ALL BY NAME "
                   f"(FROM ({S}) SELECT hospitalization_id, recorded_dttm: t0 + INTERVAL 2 HOUR, "
                   "vital_category: 'heart_rate', vital_value: 90.0)"),
        'medication_admin_continuous': (
            f"FROM ({S}) CROSS JOIN (VALUES {_values(CONT_ROWS)}) d(cat, nm, dose, unit, grp) "
            "CROSS JOIN (VALUES (1, 'New Bag', 'start'), (6, 'Rate Change', 'dose_change'), "
            "(12, 'Stopped', 'stop')) a(h, act_name, act_cat) "
            "SELECT hospitalization_id, admin_dttm: t0 + to_hours(h), med_name: nm, med_category: cat, "
            "med_group: grp, med_dose: CASE WHEN act_cat = 'stop' THEN 0.0 "
            "WHEN act_cat = 'dose_change' THEN dose * 1.5 ELSE dose END::DOUBLE, "
            "med_dose_unit: unit, mar_action_name: act_name, mar_action_category: act_cat"),
        'medication_admin_intermittent': (
            f"FROM ({S}) CROSS JOIN (VALUES {_values(INTM_ROWS)}) d(cat, nm, dose, unit, grp) "
            "CROSS JOIN (VALUES (3), (9)) a(h) "
            "SELECT hospitalization_id, admin_dttm: t0 + to_hours(h), med_name: nm, med_category: cat, "
            "med_group: grp, med_dose: dose::DOUBLE, med_dose_unit: unit, "
            "mar_action_name: 'Given', mar_action_category: 'given'"),
        'labs': (f"FROM ({S}) CROSS JOIN (VALUES ('ph_arterial', 7.38), ('po2_arterial', 85.0)) v(cat, val) "
                 "SELECT hospitalization_id, lab_result_dttm: t0 + INTERVAL 3 HOUR, lab_category: cat, "
                 "lab_value_numeric: val::DOUBLE"),
        'code_status': f"FROM ({S}) SELECT patient_id, start_dttm: t0, code_status_category: 'Full'",
        'patient_assessments': (f"FROM ({S}) SELECT hospitalization_id, recorded_dttm: t0 + INTERVAL 4 HOUR, "
                                "assessment_category: 'RASS', numerical_value: -2.0"),
        'hospital_diagnosis': (f"FROM ({S}) SELECT hospitalization_id, diagnosis_code: 'J96.00', "
                               "diagnosis_code_format: 'ICD10CM'"),
    }


def drop_cols(*cols):
    return lambda q: f"FROM ({q}) SELECT * EXCLUDE ({', '.join(cols)})"


def add_rows(extra_sql: str):
    return lambda q: f"({q}) UNION ALL BY NAME ({extra_sql})"


def write_table(path: Path, sql: str, filetype: str) -> None:
    if filetype == 'parquet':
        duckdb.sql(f"COPY ({sql}) TO '{path}' (FORMAT parquet)")
        return
    # CSV sites export naive local-time strings
    tz_cols = [r[0] for r in duckdb.sql(f'DESCRIBE {sql}').fetchall() if r[1] == 'TIMESTAMP WITH TIME ZONE']
    rep = ', '.join(f"strftime(timezone('UTC', {c}), '%Y-%m-%d %H:%M:%S') AS {c}" for c in tz_cols)
    sel = f'SELECT * REPLACE ({rep}) FROM ({sql})' if rep else sql
    duckdb.sql(f"COPY ({sel}) TO '{path}' (FORMAT csv, HEADER)")


def make_site(tmp_path: Path, *, filetype: str = 'parquet', n_stays: int = 12, cfg: dict | None = None,
              **overrides) -> Path:
    """Write a valid synthetic site; an override drops (None), replaces (str) or rewrites (callable) a table."""
    data = tmp_path / 'data'
    data.mkdir(parents=True, exist_ok=True)
    tables = base_tables(n_stays)
    for name, ov in overrides.items():
        if ov is None:
            tables.pop(name)
        elif callable(ov):
            tables[name] = ov(tables[name])
        else:
            tables[name] = ov
    ext = 'parquet' if filetype == 'parquet' else 'csv'
    for name, sql in tables.items():
        write_table(data / f'clif_{name}.{ext}', sql, filetype)
    return write_config(tmp_path, filetype=filetype, **(cfg or {}))


def site_ctx(tmp_path: Path, **kw):
    ctx = M.load_config(make_site(tmp_path, **kw), tmp_path / 'out')
    M.register_views(ctx)
    return ctx


def rows_of(rows, check, status=None):
    return [r for r in rows if r.check == check and (status is None or r.status == status)]


def funnel_n(frames, step_prefix):
    f = frames['b_funnel']
    return f.filter(pl.col('step').str.starts_with(step_prefix))['n_hosp'].item()


# ── Task 3: check A, the light cohort, check B ───────────────────────

def test_valid_site_passes_check_a(tmp_path):
    frames, rows = M.check_tables(site_ctx(tmp_path))
    assert rows_of(rows, 'A', 'FAIL') == [] and rows_of(rows, 'A', 'WARN') == []
    assert frames['a_tables'].filter(pl.col('core'))['found'].all()


def test_missing_core_column_fails(tmp_path):
    _, rows = M.check_tables(site_ctx(tmp_path, adt=drop_cols('location_category')))
    assert any('location_category' in r.value for r in rows_of(rows, 'A', 'FAIL'))


def test_empty_core_table_fails(tmp_path):
    _, rows = M.check_tables(site_ctx(tmp_path, adt=lambda q: f'FROM ({q}) LIMIT 0'))
    assert any(r.metric == 'table adt' for r in rows_of(rows, 'A', 'FAIL'))


def test_missing_optional_table_warns(tmp_path):
    _, rows = M.check_tables(site_ctx(tmp_path, labs=None))
    assert [r.metric for r in rows_of(rows, 'A', 'WARN')] == ['table labs']


def test_intm_mar_missing_fails(tmp_path):
    _, rows = M.check_tables(site_ctx(tmp_path, medication_admin_intermittent=drop_cols('mar_action_category')))
    assert any('mar_action_category' in r.value for r in rows_of(rows, 'A', 'FAIL'))
    # present but NULL on > 5 % of rows
    nulls = lambda q: (f"FROM ({q}) SELECT * REPLACE (CASE WHEN hospitalization_id < 'H002' "
                       "THEN NULL ELSE mar_action_category END AS mar_action_category)")
    _, rows = M.check_tables(site_ctx(tmp_path / 'b', medication_admin_intermittent=nulls))
    assert [r.metric for r in rows_of(rows, 'A', 'FAIL')] == ['intermittent mar_action_category NULL share']


def test_cont_mar_missing_warns_or_fails(tmp_path):
    _, rows = M.check_tables(site_ctx(tmp_path, medication_admin_continuous=drop_cols('mar_action_category')))
    assert [r.metric for r in rows_of(rows, 'A', 'WARN')] == ['continuous mar_action_category']
    _, rows = M.check_tables(site_ctx(tmp_path / 'b', medication_admin_continuous=drop_cols(
        'mar_action_category', 'mar_action_name')))
    assert [r.metric for r in rows_of(rows, 'A', 'FAIL')] == ['continuous mar_action_category']


def test_naive_parquet_timestamp_warns(tmp_path):
    naive = lambda q: f"FROM ({q}) SELECT * REPLACE (timezone('UTC', recorded_dttm) AS recorded_dttm)"
    frames, rows = M.check_tables(site_ctx(tmp_path, vitals=naive))
    dt = frames['a_datetime_types']
    assert dt.filter((pl.col('table') == 'vitals') & (pl.col('column') == 'recorded_dttm'))['tz_aware'].item() is False
    assert dt.filter(pl.col('table') == 'adt')['tz_aware'].all()
    assert [r.metric for r in rows_of(rows, 'A', 'WARN')] == ['datetime time zones']


def test_category_case_is_info(tmp_path):
    upper = lambda q: f"FROM ({q}) SELECT * REPLACE (upper(location_category) AS location_category)"
    frames, rows = M.check_tables(site_ctx(tmp_path, adt=upper))
    case = frames['a_category_case']
    assert case.filter(pl.col('column') == 'location_category')['n_rows_not_lowercase'].item() == 12
    assert rows_of(rows, 'A', 'WARN') == [] and rows_of(rows, 'A', 'FAIL') == []


def test_cohort_ignores_case_and_padding(tmp_path):
    pad = lambda q: f"FROM ({q}) SELECT * REPLACE ('ICU ' AS location_category)"
    ctx = site_ctx(tmp_path, adt=pad)
    assert M.core_ready(ctx)
    M.build_cohort(ctx)
    assert duckdb.sql('SELECT count(*) FROM qa_cohort').fetchone()[0] == 12


def test_cohort_adults_only(tmp_path):
    young = lambda q: (f"FROM ({q}) SELECT * REPLACE (CASE WHEN hospitalization_id = 'H000' THEN 17 "
                       "ELSE age_at_admission END AS age_at_admission)")
    ctx = site_ctx(tmp_path, hospitalization=young)
    M.build_cohort(ctx)
    ids = {r[0] for r in duckdb.sql('FROM qa_cohort SELECT hospitalization_id').fetchall()}
    assert len(ids) == 11 and 'H000' not in ids


def test_core_ready_false_without_adt(tmp_path):
    assert not M.core_ready(site_ctx(tmp_path, adt=None))


def test_imv_hours_capped(tmp_path):
    S = _stays(12)
    gappy = (f"FROM ({S}) CROSS JOIN (VALUES (0, 'IMV'), (30, 'IMV'), (31, 'Nasal Cannula')) v(k, dev) "
             "SELECT hospitalization_id, recorded_dttm: t0 + to_hours(k), device_category: dev, "
             "mode_category: NULL::VARCHAR")
    ctx = site_ctx(tmp_path, respiratory_support=gappy)
    M.build_cohort(ctx)
    frames, _ = M.check_funnel(ctx)
    assert funnel_n(frames, 'any IMV') == 12
    assert funnel_n(frames, 'IMV >= 24 h') == 0      # 12 h (capped) + 1 h = 13 h
    ctx = site_ctx(tmp_path / 'b')                    # hourly IMV for 31 h
    M.build_cohort(ctx)
    frames, _ = M.check_funnel(ctx)
    assert funnel_n(frames, 'IMV >= 24 h') == 12


def test_funnel_steps_in_order(tmp_path):
    ctx = site_ctx(tmp_path)
    M.build_cohort(ctx)
    frames, rows = M.check_funnel(ctx)
    assert frames['b_funnel']['n_hosp'].to_list() == [12, 12, 12, 12, 12]
    assert frames['b_years'].row(0) == (2024, 2024)
    cov = dict(frames['b_coverage'].select('item', 'n_hosp').iter_rows())
    assert cov == {'weight_kg': 12, 'rass': 12, 'ph_arterial': 12, 'po2_arterial': 12, 'code_status': 12}
    assert [r.status for r in rows if r.metric == 'weight coverage'] == ['PASS']


def test_weight_coverage_grades(tmp_path):
    some = lambda q: f"FROM ({q}) WHERE NOT (vital_category = 'weight_kg' AND hospitalization_id >= 'H048')"
    ctx = site_ctx(tmp_path, n_stays=60, vitals=some)
    M.build_cohort(ctx)
    _, rows = M.check_funnel(ctx)
    w = [r for r in rows if r.metric == 'weight coverage']
    assert [r.status for r in w] == ['WARN'] and '80.0%' in w[0].value


def test_empty_cohort_funnel_fails(tmp_path):
    no_imv = lambda q: f"FROM ({q}) SELECT * REPLACE ('Nasal Cannula' AS device_category)"
    ctx = site_ctx(tmp_path, respiratory_support=no_imv)
    M.build_cohort(ctx)
    _, rows = M.check_funnel(ctx)
    assert [r.metric for r in rows_of(rows, 'B', 'FAIL')] == ['light cohort']


def test_csv_site_runs_and_warns_naive(tmp_path):
    ctx = site_ctx(tmp_path, filetype='csv')
    _, rows = M.check_tables(ctx)
    assert [r.metric for r in rows_of(rows, 'A', 'WARN')] == ['datetime time zones', 'pipeline file layout']
    M.build_cohort(ctx)
    frames, _ = M.check_funnel(ctx)
    assert funnel_n(frames, 'IMV >= 24 h') == 12


# ── Task 4: sedative rows, C1, C2, MAR and dose sanity, G, H ─────────

def med_ctx(tmp_path, **kw):
    ctx = site_ctx(tmp_path, **kw)
    M.build_cohort(ctx)
    M.build_med_views(ctx)
    return ctx


def set_where(col: str, value: str, where: str):
    return lambda q: f"FROM ({q}) SELECT * REPLACE (CASE WHEN {where} THEN {value} ELSE {col} END AS {col})"


def test_med_views_lowercase_and_restrict_to_cohort(tmp_path):
    med_ctx(tmp_path, medication_admin_continuous=set_where(
        'med_category', "'Propofol '", "med_category = 'propofol'"))
    cats = {r[0] for r in duckdb.sql('FROM qa_sed_cont SELECT DISTINCT med_category').fetchall()}
    assert cats == set(M.STUDY_DRUGS)
    assert duckdb.sql('SELECT count(*) FROM qa_sed_intm').fetchone()[0] == 12 * 5 * 2


def test_presence_fails_without_intm_sedatives(tmp_path):
    ctx = med_ctx(tmp_path, medication_admin_intermittent=lambda q: f"FROM ({q}) WHERE med_category = 'vecuronium'")
    frames, rows = M.check_presence(ctx)
    assert [r.metric for r in rows_of(rows, 'C1', 'FAIL')] == ['study sedatives in intermittent']
    p = frames['c1_presence']
    assert p.filter((pl.col('table') == 'continuous') & (pl.col('drug') == 'propofol'))['n_hosp'].item() == 12


def test_presence_warns_absent_drug(tmp_path):
    ctx = med_ctx(tmp_path, medication_admin_continuous=lambda q: f"FROM ({q}) WHERE med_category <> 'lorazepam'")
    _, rows = M.check_presence(ctx)
    assert [r.metric for r in rows_of(rows, 'C1', 'WARN')] == ['continuous lorazepam']
    assert rows_of(rows, 'C1', 'FAIL') == []


def test_presence_warns_without_paralytics(tmp_path):
    no_nmb = lambda q: f"FROM ({q}) WHERE med_category NOT IN ('cisatracurium', 'vecuronium')"
    ctx = med_ctx(tmp_path, medication_admin_continuous=no_nmb, medication_admin_intermittent=no_nmb)
    _, rows = M.check_presence(ctx)
    assert [r.metric for r in rows_of(rows, 'C1', 'WARN')] == ['paralytics']


def test_mapping_catches_fentanyl_under_other(tmp_path):
    S = _stays(12)
    extra = (f"FROM ({S}) SELECT hospitalization_id, admin_dttm: t0 + INTERVAL 5 HOUR, "
             "med_name: 'FENTANYL 50 MCG PUSH', med_category: 'other', med_group: 'other', med_dose: 50.0, "
             "med_dose_unit: 'mcg', mar_action_name: 'Given', mar_action_category: 'given'")
    ctx = med_ctx(tmp_path, medication_admin_intermittent=add_rows(extra))
    frames, rows = M.check_mapping(ctx)
    fail = rows_of(rows, 'C2', 'FAIL')
    assert [r.metric for r in fail] == ['intermittent fentanyl name -> category']
    assert '66.7%' in fail[0].value
    m = frames['c2_mapping'].filter((pl.col('table') == 'intermittent') & (pl.col('keyword_drug') == 'fentanyl'))
    assert dict(m.select('med_category', 'n_rows').iter_rows()) == {'fentanyl': 24, 'other': 12}


def test_mapping_ignores_remifentanil(tmp_path):
    S = _stays(12)
    extra = (f"FROM ({S}) SELECT hospitalization_id, admin_dttm: t0 + INTERVAL 5 HOUR, "
             "med_name: 'REMIFENTANIL 1 MG INFUSION', med_category: 'remifentanil', med_group: 'analgesia', "
             "med_dose: 0.1::DOUBLE, med_dose_unit: 'mcg/kg/min', mar_action_name: 'New Bag', "
             "mar_action_category: 'start'")
    ctx = med_ctx(tmp_path, medication_admin_continuous=add_rows(extra))
    frames, rows = M.check_mapping(ctx)
    assert rows_of(rows, 'C2', 'FAIL') == [] and rows_of(rows, 'C2', 'WARN') == []
    assert 'remifentanil' not in frames['c2_mapping']['med_category'].to_list()


def test_sedative_category_spelling_graded(tmp_path):
    ctx = med_ctx(tmp_path, medication_admin_continuous=set_where(
        'med_category', "'Propofol'", "med_category = 'propofol'"))
    _, rows = M.check_mapping(ctx)
    assert [r.metric for r in rows_of(rows, 'C2', 'FAIL')] == ['continuous med_category spelling']
    assert rows_of(rows, 'C2', 'WARN') == []


def test_med_group_checked_only_on_30(tmp_path):
    wrong = set_where('med_group', "'sedation'", "med_category = 'fentanyl'")
    _, rows = M.check_mapping(med_ctx(tmp_path, medication_admin_continuous=wrong))
    assert not [r for r in rows if 'med_group' in r.metric]
    _, rows = M.check_mapping(med_ctx(tmp_path / 'b', medication_admin_continuous=wrong,
                                      cfg={'clif_version': '3.0'}))
    assert [r.metric for r in rows_of(rows, 'C2', 'WARN')] == ['continuous fentanyl med_group']


def test_mar_out_of_set_graded(tmp_path):
    given = set_where('mar_action_category', "'given'",
                      "med_category = 'fentanyl' AND mar_action_category = 'start' AND hospitalization_id < 'H006'")
    frames, rows = M.check_mar_and_dose(med_ctx(tmp_path, medication_admin_continuous=given))
    assert [r.metric for r in rows_of(rows, 'A', 'WARN')] == ['continuous mar_action_category values']
    mv = frames['a_mar_values'].filter(pl.col('table') == 'continuous')
    assert mv.filter(pl.col('mar_action_category') == 'given')['in_mcide'].item() is False
    assert mv.filter(pl.col('mar_action_category') == 'start')['in_mcide'].item() is True


def test_dosed_rows_fall_back_to_mar_action_name(tmp_path):
    stop_dosed = lambda q: (f"FROM ({q}) SELECT * EXCLUDE (mar_action_category) REPLACE "
                            "(CASE WHEN mar_action_name = 'Stopped' THEN 5.0 ELSE med_dose END AS med_dose)")
    med_ctx(tmp_path, medication_admin_continuous=stop_dosed)
    got = dict(duckdb.sql('FROM qa_sed_cont SELECT mar_action_name, bool_or(is_dosed) '
                          'GROUP BY mar_action_name').fetchall())
    assert got == {'New Bag': True, 'Rate Change': True, 'Stopped': False}


def test_stop_and_zero_rows_not_dosed(tmp_path):
    med_ctx(tmp_path)
    got = dict(duckdb.sql('FROM qa_sed_cont SELECT mar_action_category, bool_or(is_dosed) '
                          'GROUP BY ALL').fetchall())
    assert got == {'start': True, 'dose_change': True, 'stop': False}
    not_given = set_where('mar_action_category', "'not_given'", "hospitalization_id = 'H000'")
    med_ctx(tmp_path / 'b', medication_admin_intermittent=not_given)
    assert duckdb.sql("SELECT count(*) FROM qa_sed_intm WHERE is_dosed AND hospitalization_id = 'H000'"
                      ).fetchone()[0] == 0


def test_negative_dose_counted(tmp_path):
    neg = set_where('med_dose', '-30.0', "med_category = 'propofol' AND hospitalization_id = 'H000' "
                    "AND mar_action_category = 'start'")
    nounit = set_where('med_dose_unit', 'NULL', "med_category = 'midazolam' AND hospitalization_id = 'H001'")
    frames, rows = M.check_mar_and_dose(med_ctx(tmp_path, medication_admin_continuous=lambda q: nounit(neg(q))))
    d = frames['a_dose_sanity'].filter(pl.col('table') == 'continuous')
    assert d.filter(pl.col('drug') == 'propofol').select('n_rows_negative', 'n_hosp_negative').row(0) == (1, 1)
    assert d.filter(pl.col('drug') == 'midazolam').select('n_rows_no_unit', 'n_hosp_no_unit').row(0) == (3, 1)
    assert [r.status for r in rows if r.metric == 'continuous negative doses'] == ['PASS']


def test_crosswalk_drops_rare_names(tmp_path):
    rename = lambda q: (f"FROM ({q}) SELECT * REPLACE (CASE WHEN med_category = 'propofol' AND "
                        "hospitalization_id < 'H009' THEN 'PROPOFOL NINE' WHEN med_category = 'propofol' AND "
                        "hospitalization_id < 'H019' THEN 'PROPOFOL TEN' ELSE med_name END AS med_name)")
    frames, rows = M.check_crosswalks(med_ctx(tmp_path, n_stays=20, medication_admin_continuous=rename))
    names = frames['h_med_names'].filter((pl.col('table') == 'continuous') & (pl.col('med_category') == 'propofol'))
    assert dict(names.select('med_name', 'n_hosp').iter_rows()) == {'PROPOFOL TEN': 10}
    assert all(r.status == 'INFO' for r in rows)
    mar = frames['h_mar_names'].filter(pl.col('table') == 'continuous')
    assert set(mar['mar_action_name']) == {'New Bag', 'Rate Change', 'Stopped'}


def test_keyword_flags(tmp_path):
    push = set_where('med_name', "'FENTANYL PUSH'", "med_category = 'fentanyl' AND hospitalization_id < 'H010'")
    frames, _ = M.check_crosswalks(med_ctx(tmp_path, medication_admin_continuous=push))
    f = frames['h_keyword_flags']
    got = f.filter((pl.col('table') == 'continuous') & (pl.col('flag') == 'push')).select('n_hosp', 'n_rows').row(0)
    assert got == (10, 30)


def test_years_frame_shape(tmp_path):
    frames, rows = M.check_years(med_ctx(tmp_path))
    g = frames['g_years']
    assert g.columns == ['table', 'drug', 'admission_year', 'n_hosp']
    assert g.height == 10 and set(g['admission_year']) == {2024} and set(g['n_hosp']) == {12}
    assert all(r.status == 'INFO' for r in rows)


# ── Task 5: conversion checks D, E, F (hand-built converter output) ──

from datetime import datetime, timedelta, timezone

CONV_SCHEMA = {'hospitalization_id': pl.String, 'admin_dttm': pl.Datetime('us', 'UTC'),
               'med_category': pl.String, 'med_dose': pl.Float64, 'med_dose_unit': pl.String,
               'is_dosed': pl.Boolean, 'mar_action_category': pl.String, 'mar_action_name': pl.String,
               '_convert_status': pl.String, '_convert_status_details': pl.String, '_unit_class': pl.String,
               'med_dose_converted': pl.Float64, 'med_dose_unit_converted': pl.String,
               '_weight_source': pl.String}
T0 = datetime(2024, 3, 1, 8, tzinfo=timezone.utc)


def conv_rows(n: int, *, drug: str, start: int = 0, per: int = 1, **cols) -> list[dict]:
    base = {'med_category': drug, 'med_dose': 1.0, 'med_dose_unit': 'mg/hr', 'is_dosed': True,
            'mar_action_category': 'start', 'mar_action_name': 'New Bag', '_convert_status': 'success',
            '_convert_status_details': 'success: converted to the target unit', '_unit_class': 'rate',
            'med_dose_converted': 1.0, 'med_dose_unit_converted': 'mg/min', '_weight_source': None}
    base.update(cols)
    return [{**base, 'hospitalization_id': f'H{i:03d}', 'admin_dttm': T0 + timedelta(hours=k)}
            for i in range(start, start + n) for k in range(per)]


def load_conv(cont: list[dict] | None = None, intm: list[dict] | None = None) -> None:
    for which, rows in (('cont', cont or []), ('intm', intm or [])):
        df = pl.DataFrame(rows, schema=CONV_SCHEMA)
        duckdb.register('_conv_tmp', df)
        duckdb.sql(f'CREATE OR REPLACE TEMP TABLE qa_conv_{which} AS FROM _conv_tmp')
        duckdb.unregister('_conv_tmp')


def conv_ctx(tmp_path):
    ctx = M.load_config(write_config(tmp_path), tmp_path / 'out')
    return ctx


def status_of(rows, metric):
    return [r.status for r in rows if r.metric == metric]


def test_routing_amount_in_continuous(tmp_path):
    load_conv(cont=conv_rows(94, drug='propofol') + conv_rows(
        6, drug='propofol', start=94, med_dose_unit='mg', _unit_class='amount',
        _convert_status='cannot convert amount to rate', _convert_status_details='cannot convert amount to rate'))
    frames, rows = M.check_routing(conv_ctx(tmp_path))
    assert status_of(rows, 'continuous propofol rows with an amount unit') == ['FAIL']
    d = frames['d_routing'].filter((pl.col('drug') == 'propofol') & (pl.col('issue') == 'amount unit in continuous'))
    assert d.select('n_hosp', 'n_rows', 'pct_rows').row(0) == (6, 6, 6.0)


def test_routing_ignores_undosed_rows(tmp_path):
    # a stop row with an amount unit is not a misrouted dose
    load_conv(cont=conv_rows(100, drug='propofol') + conv_rows(
        20, drug='propofol', start=100, is_dosed=False, med_dose=0.0, med_dose_unit='mg', _unit_class='amount',
        _convert_status='cannot convert amount to rate', _convert_status_details='cannot convert amount to rate'))
    _, rows = M.check_routing(conv_ctx(tmp_path))
    assert status_of(rows, 'continuous propofol rows with an amount unit') == ['PASS']


def test_routing_rate_in_intermittent(tmp_path):
    load_conv(intm=conv_rows(98, drug='fentanyl', med_dose_unit='mcg', _unit_class='amount') + conv_rows(
        2, drug='fentanyl', start=98, med_dose_unit='mcg/hr', _unit_class='rate',
        _convert_status='cannot convert rate to amount', _convert_status_details='cannot convert rate to amount'))
    _, rows = M.check_routing(conv_ctx(tmp_path))
    assert status_of(rows, 'intermittent fentanyl rows with a rate unit') == ['WARN']


def test_exact_copy_graded_bolus_from_bag_not(tmp_path):
    cont = conv_rows(100, drug='midazolam', med_dose=2.0, med_dose_unit='mg/hr')
    copies = conv_rows(10, drug='midazolam', med_dose=2.0, med_dose_unit='MG/HR ', _unit_class='rate',
                       _convert_status='cannot convert rate to amount',
                       _convert_status_details='cannot convert rate to amount')
    bag = conv_rows(20, drug='midazolam', start=10, med_dose=2.0, med_dose_unit='mg', _unit_class='amount')
    rest = conv_rows(70, drug='midazolam', start=30, med_dose=2.0, med_dose_unit='mg', _unit_class='amount',
                     per=1, admin_dttm=None)
    for r in rest:
        r['admin_dttm'] = T0 + timedelta(minutes=30)
    load_conv(cont=cont, intm=copies + bag + rest)
    frames, rows = M.check_routing(conv_ctx(tmp_path))
    assert status_of(rows, 'intermittent midazolam rows copied in continuous') == ['FAIL']   # 10 %
    info = frames['d_info'].filter((pl.col('drug') == 'midazolam')
                                   & (pl.col('item') == 'same time as a continuous row, different unit or dose'))
    assert info['n_rows'].item() == 20


def test_routing_info_items(tmp_path):
    once = conv_rows(12, drug='fentanyl')
    ended = conv_rows(12, drug='propofol', per=2)
    for r in ended[1::2]:
        r.update(mar_action_category='stop', med_dose=0.0, is_dosed=False)
    load_conv(cont=once + ended)
    frames, rows = M.check_routing(conv_ctx(tmp_path))
    info = frames['d_info']
    got = {(r['drug'], r['item']): r['n_hosp'] for r in info.iter_rows(named=True)}
    assert got[('fentanyl', 'continuous drug-stays charted once')] == 12
    ends = {(r['drug'], r['end_signal']): r['n_hosp'] for r in frames['d_end_signals'].iter_rows(named=True)}
    assert ends[('propofol', 'stop action')] == 12 and ends[('fentanyl', 'none')] == 12
    assert all(r.status in ('PASS', 'INFO') for r in rows)


def test_conversion_success_share(tmp_path):
    load_conv(cont=conv_rows(97, drug='propofol') + conv_rows(
        3, drug='propofol', start=97, _convert_status="original unit 'mg/kg/dose' is not recognized",
        _convert_status_details="original unit 'mg/kg/dose' is not recognized", _unit_class='unrecognized'))
    frames, rows = M.check_conversion(conv_ctx(tmp_path))
    assert status_of(rows, 'continuous propofol conversion') == ['WARN']
    st = frames['e_status']
    assert "original unit 'mg/kg/dose' is not recognized" not in st['_convert_status'].to_list()
    assert 'original unit <unit> is not recognized' in st['_convert_status'].to_list()


def test_conversion_ignores_undosed_failures(tmp_path):
    load_conv(cont=conv_rows(50, drug='propofol') + conv_rows(
        50, drug='propofol', start=50, is_dosed=False, med_dose=0.0,
        _convert_status='original unit is missing', _convert_status_details='original unit is missing'))
    _, rows = M.check_conversion(conv_ctx(tmp_path))
    assert status_of(rows, 'continuous propofol conversion') == ['PASS']


def test_volume_rates_own_line(tmp_path):
    load_conv(cont=conv_rows(94, drug='fentanyl') + conv_rows(
        6, drug='fentanyl', start=94, med_dose_unit='mL/hr',
        _convert_status='cannot convert volume to mass', _convert_status_details='cannot convert volume to mass'))
    _, rows = M.check_conversion(conv_ctx(tmp_path))
    assert status_of(rows, 'continuous volume-only rates') == ['FAIL']
    assert status_of(rows, 'intermittent volume-only rates') == ['PASS']


def test_success_details_split(tmp_path):
    load_conv(cont=conv_rows(30, drug='propofol', _convert_status_details='success: already the target unit')
              + conv_rows(20, drug='propofol', start=30))
    frames, rows = M.check_conversion(conv_ctx(tmp_path))
    det = dict(frames['e_details'].select('_convert_status_details', 'n_rows').iter_rows())
    assert det == {'success: already the target unit': 30, 'success: converted to the target unit': 20}
    assert [r.value for r in rows if r.metric == 'continuous successes already in the target unit'] == \
        ['60.0% of converted rows']


def test_units_collapse_rare(tmp_path):
    load_conv(cont=conv_rows(20, drug='propofol', med_dose_unit='mcg/kg/min')
              + conv_rows(5, drug='propofol', start=20, med_dose_unit='mcg/kg/min ', _unit_class='rate'))
    frames, _ = M.check_conversion(conv_ctx(tmp_path))
    units = dict(frames['e_units'].select('med_dose_unit', 'n_hosp').iter_rows())
    assert units == {'mcg/kg/min': 20, '(rare unit)': 5}


def test_plausibility_median_above_ceiling_fails(tmp_path):
    load_conv(cont=conv_rows(20, drug='propofol', med_dose_converted=250.0,
                             med_dose_unit_converted='mcg/kg/min'))
    frames, rows = M.check_plausibility(conv_ctx(tmp_path))
    assert status_of(rows, 'continuous propofol dose plausibility') == ['FAIL']
    f = frames['f_doses'].filter(pl.col('drug') == 'propofol')
    assert f.select('p50', 'ceiling_display', 'pct_above_ceiling').row(0) == (250.0, 200.0, 100.0)


def test_plausibility_display_units(tmp_path):
    load_conv(cont=conv_rows(20, drug='fentanyl', med_dose_converted=2.0, med_dose_unit_converted='mcg/min'),
              intm=conv_rows(20, drug='propofol', med_dose_converted=20000.0, med_dose_unit_converted='mcg',
                             _unit_class='amount'))
    frames, rows = M.check_plausibility(conv_ctx(tmp_path))
    f = frames['f_doses']
    fen = f.filter((pl.col('table') == 'continuous') & (pl.col('drug') == 'fentanyl'))
    assert fen.select('display_unit', 'p50', 'ceiling_display').row(0) == ('mcg/hr', 120.0, 510.0)
    pro = f.filter((pl.col('table') == 'intermittent') & (pl.col('drug') == 'propofol'))
    assert pro.select('display_unit', 'p50', 'ceiling_display').row(0) == ('mg', 20.0, 400.0)
    assert status_of(rows, 'continuous fentanyl dose plausibility') == ['PASS']


def test_plausibility_uses_success_rows_only(tmp_path):
    load_conv(cont=conv_rows(20, drug='propofol', med_dose_converted=30.0)
              + conv_rows(30, drug='propofol', start=20, med_dose_converted=None,
                          _convert_status='cannot convert amount to rate'))
    frames, _ = M.check_plausibility(conv_ctx(tmp_path))
    assert frames['f_doses'].filter(pl.col('drug') == 'propofol')['n_hosp'].item() == 20


def test_check_clifpy_refuses_old(monkeypatch):
    import importlib.metadata
    monkeypatch.setattr(importlib.metadata, 'version', lambda name: '2.1.0')
    with pytest.raises(SystemExit) as e:
        M.check_clifpy()
    assert e.value.code == 3


def test_check_clifpy_accepts_current():
    pytest.importorskip('clifpy.utils.unit_converter')
    info = M.check_clifpy()
    assert info['version'].startswith('3.') and info['source']


# ── Task 6: outputs, main, end to end (converter faked) ──────────────

def fake_convert(ctx, which):
    if which == 'cont':
        dose = "CASE med_category WHEN 'propofol' THEN med_dose ELSE med_dose / 60 END"
        unit = "CASE med_category WHEN 'propofol' THEN 'mcg/kg/min' WHEN 'fentanyl' THEN 'mcg/min' ELSE 'mg/min' END"
        cls = 'rate'
    else:
        dose = "CASE med_category WHEN 'propofol' THEN med_dose * 1000 ELSE med_dose END"
        unit = "CASE WHEN med_category IN ('propofol', 'fentanyl') THEN 'mcg' ELSE 'mg' END"
        cls = 'amount'
    duckdb.sql(f"""CREATE OR REPLACE TEMP TABLE qa_conv_{which} AS FROM qa_sed_{which}
        SELECT *, med_dose_converted: {dose}, med_dose_unit_converted: {unit}, _convert_status: 'success',
            _convert_status_details: 'success: converted to the target unit', _unit_class: '{cls}',
            _weight_source: NULL::VARCHAR""")


@pytest.fixture
def no_clifpy(monkeypatch):
    monkeypatch.setattr(M, 'check_clifpy', lambda: {'version': '3.0.0', 'source': M.PIN_SHA})
    monkeypatch.setattr(M, 'convert', fake_convert)


def run_main(cfg, out):
    return M.main(['--config', str(cfg), '--out-dir', str(out)])


def test_mask_nested():
    assert M.mask_nested([1000, 995, 400, 5]) == ['1000', '1000 minus <10', '400', '<10']
    assert M.mask_nested([50, 50]) == ['50', '50']


def test_main_end_to_end_without_clifpy(tmp_path, no_clifpy):
    out = tmp_path / 'out'
    assert run_main(make_site(tmp_path), out) == 0
    report = (out / 'site_qa_report.md').read_text()
    assert report.startswith('# Site eligibility QA — test_site')
    assert 'Verdict: ' in report and M.PIN_SHA[:7] in report
    summary = pl.read_csv(out / 'site_qa_summary.csv')
    assert set(summary['check']) == {'A', 'B', 'C1', 'C2', 'D', 'E', 'F', 'G', 'H'}
    assert summary['check'].to_list() == sorted(summary['check'].to_list(), key=M.CHECK_ORDER.index)
    assert (out / 'site_qa_funnel.png').stat().st_size > 0
    assert (out / 'site_qa.log').read_text().strip()
    assert (out / 'e_status.csv').exists() and (out / 'f_doses.csv').exists()


def test_every_csv_is_masked_and_id_free(tmp_path, no_clifpy):
    S = _stays(3)
    ket = (f"FROM ({S}) SELECT hospitalization_id, admin_dttm: t0 + INTERVAL 2 HOUR, med_name: 'KETAMINE DRIP', "
           "med_category: 'ketamine', med_group: 'sedation', med_dose: 1.0::DOUBLE, med_dose_unit: 'mg/kg/hr', "
           "mar_action_name: 'New Bag', mar_action_category: 'start'")
    out = tmp_path / 'out'
    assert run_main(make_site(tmp_path, n_stays=15, medication_admin_continuous=add_rows(ket)), out) == 0
    seen_mask = False
    for csv in out.glob('*.csv'):
        df = pl.read_csv(csv, infer_schema_length=0)
        assert not [c for c in df.columns if re.search(M.ID_COLUMN_REGEX, c)], csv.name
        for c in df.columns:
            if c.startswith('n_hosp'):
                vals = [v for v in df[c].to_list() if v is not None]
                assert not [v for v in vals if re.fullmatch(r'[1-9]', v)], (csv.name, c)
                seen_mask = seen_mask or '<10' in vals
    assert seen_mask


def test_empty_cohort_still_writes_report(tmp_path, no_clifpy):
    no_imv = lambda q: f"FROM ({q}) SELECT * REPLACE ('Nasal Cannula' AS device_category)"
    out = tmp_path / 'out'
    assert run_main(make_site(tmp_path, respiratory_support=no_imv), out) == 0
    summary = pl.read_csv(out / 'site_qa_summary.csv')
    assert summary.filter((pl.col('check') == 'B') & (pl.col('status') == 'FAIL')).height == 1
    skipped = summary.filter(pl.col('metric') == 'skipped')
    assert set(skipped['check']) == {'C1', 'C2', 'D', 'E', 'F', 'G', 'H'} and set(skipped['status']) == {'INFO'}
    assert 'Verdict: NOT YET ELIGIBLE' in (out / 'site_qa_report.md').read_text()


def test_main_core_missing_still_writes_report(tmp_path, no_clifpy):
    out = tmp_path / 'out'
    assert run_main(make_site(tmp_path, adt=None), out) == 0
    summary = pl.read_csv(out / 'site_qa_summary.csv')
    assert summary.filter((pl.col('check') == 'B') & (pl.col('status') == 'FAIL'))['metric'].to_list() == ['light cohort']


def test_main_exit_2_on_fst(tmp_path):
    assert run_main(write_config(tmp_path, filetype='fst'), tmp_path / 'out') == 2


def test_main_exit_2_on_empty_folder(tmp_path):
    assert run_main(write_config(tmp_path), tmp_path / 'out') == 2


def test_main_exit_3_on_old_clifpy(tmp_path, monkeypatch):
    import importlib.metadata
    monkeypatch.setattr(importlib.metadata, 'version', lambda name: '2.1.0')
    assert run_main(make_site(tmp_path), tmp_path / 'out') == 3


def test_every_frame_has_a_mask_spec(tmp_path, no_clifpy):
    out = tmp_path / 'out'
    run_main(make_site(tmp_path), out)
    stems = {p.stem for p in out.glob('*.csv')} - {'site_qa_summary'}
    assert stems == set(M.MASK_SPECS) | set(M.NESTED_SPECS)



def test_report_key_results(tmp_path, no_clifpy):
    out = tmp_path / 'out'
    run_main(make_site(tmp_path), out)
    report = (out / 'site_qa_report.md').read_text()
    a_line = [line for line in report.splitlines() if line.startswith('| A Tables')][0]
    assert 'graded items pass' in a_line
    f = pl.read_csv(out / 'site_qa_summary.csv').filter(pl.col('check') == 'F')
    assert all('of doses above the ceiling' in v for v in f['value'])


# ── Final review fixes (privacy surface, mapping, layout, robustness) ──

def summary_of(out):
    return pl.read_csv(out / 'site_qa_summary.csv', infer_schema_length=0)


def value_of(summary, metric):
    return summary.filter(pl.col('metric') == metric)['value'].item()


def test_summary_coverage_hides_small_complement(tmp_path, no_clifpy):
    # 2 of 59 stays lack arterial pH: neither the CSV nor the summary may let 57 / 59 be read back
    no_ph = lambda q: f"FROM ({q}) WHERE NOT (lab_category = 'ph_arterial' AND hospitalization_id >= 'H057')"
    out = tmp_path / 'out'
    assert run_main(make_site(tmp_path, n_stays=59, labs=no_ph), out) == 0
    v = value_of(summary_of(out), 'coverage ph_arterial')
    assert '%' not in v and '57' not in v and '59 minus <10' in v
    cov = pl.read_csv(out / 'b_coverage.csv', infer_schema_length=0)
    assert cov.filter(pl.col('item') == 'ph_arterial').select('n_hosp', 'pct_of_cohort').row(0) == ('59 minus <10', None)


def test_summary_funnel_uses_masked_counts(tmp_path, no_clifpy):
    # 3 of 15 stays have short IMV: the summary shows the funnel's masked string, never 12
    short = lambda q: (f"FROM ({q}) QUALIFY NOT (hospitalization_id >= 'H012' AND device_category = 'IMV' "
                       "AND row_number() OVER (PARTITION BY hospitalization_id ORDER BY recorded_dttm) > 5)")
    out = tmp_path / 'out'
    assert run_main(make_site(tmp_path, n_stays=15, respiratory_support=short), out) == 0
    s = summary_of(out)
    assert value_of(s, 'IMV >= 24 h (approximate)') == '15 minus <10 stays'
    assert value_of(s, 'light cohort') == '15 adult ICU stays with IMV'


def test_summary_quotes_stay_counts_only_from_the_funnel(tmp_path, no_clifpy):
    # cross-drug totals (D) and per-table counts (E, H) would let a reader subtract the CSV cells
    out = tmp_path / 'out'
    assert run_main(make_site(tmp_path), out) == 0
    s = summary_of(out)
    counted = s.filter((pl.col('check') != 'B') & pl.col('value').str.contains(r'\d+ (drug-)?stays'))
    assert counted.height == 0, counted.select('metric', 'value').rows()
    assert not [v for v in s.filter((pl.col('check') == 'D') & (pl.col('status') == 'INFO'))['value']
                if re.search(r'\d', v)]


def test_mask_nested_compares_with_last_shown():
    # a step equal to a hidden step must not reveal it
    assert M.mask_nested([100, 95, 95, 60]) == ['100', '100 minus <10', '100 minus <10', '60']


def test_complementary_mask_until_masked_sum_reaches_ten():
    # two small cells (4 + 3 = 7) are no cover against a published total: 207 - 200 = 7
    df = pl.DataFrame({'drug': ['p'] * 3, 'year': [2022, 2023, 2024], 'n_hosp': [4, 3, 200]})
    out = M.mask_frame(df, hosp_cols={'n_hosp': []}, group_cols=['drug'])
    assert out['n_hosp'].to_list() == ['<10', '<10', 'masked']


def test_end_signals_are_their_own_partition(tmp_path):
    # the cover for a small end signal is another end signal, never "charted once"
    stop = conv_rows(30, drug='propofol', per=2)
    for r in stop[1::2]:
        r.update(mar_action_category='stop', med_dose=0.0, is_dosed=False)
    zero = conv_rows(5, drug='propofol', start=30, per=2)
    for r in zero[1::2]:
        r.update(mar_action_category='dose_change', med_dose=0.0, is_dosed=False)
    load_conv(cont=stop + zero + conv_rows(40, drug='propofol', start=35, per=2)
              + conv_rows(12, drug='propofol', start=75))
    frames, _ = M.check_routing(conv_ctx(tmp_path))
    masked = M._mask_all(frames)
    ends = dict(masked['d_end_signals'].select('end_signal', 'n_hosp').iter_rows())
    assert ends == {'stop action': 'masked', 'rate 0': '<10', 'none': '52'}
    once = masked['d_info'].filter(pl.col('item') == 'continuous drug-stays charted once')
    assert once['n_hosp'].item() == '12'


def test_counts_within_nine_of_their_total_are_masked():
    # a drug given to 57 of a 59-stay cohort would leave "2 without" readable; its years must not add back to 57
    frames = {
        'b_funnel': pl.DataFrame({'step': ['hospitalizations', 'adults (age >= 18)', 'with an ICU stay',
                                           'any IMV (light cohort)', 'IMV >= 24 h (approximate)'],
                                  'n_hosp': [80, 80, 80, 59, 40]}),
        'c1_presence': pl.DataFrame({'table': ['continuous'] * 2, 'drug': ['propofol', 'fentanyl'],
                                     'drug_set': ['study'] * 2, 'n_hosp': [57, 30], 'n_rows': [900, 400]}),
        'g_years': pl.DataFrame({'table': ['continuous'] * 2, 'drug': ['propofol'] * 2,
                                 'admission_year': [2023, 2024], 'n_hosp': [30, 27]}),
        'a_dose_sanity': pl.DataFrame({'table': ['continuous'], 'drug': ['fentanyl'], 'n_rows_negative': [300],
                                       'n_hosp_negative': [25], 'n_rows_no_unit': [0], 'n_hosp_no_unit': [0],
                                       'n_hosp': [30], 'n_rows': [400]}),
    }
    m = M._mask_all(frames)
    c1 = {r['drug']: (r['n_hosp'], r['n_rows']) for r in m['c1_presence'].iter_rows(named=True)}
    assert c1 == {'propofol': ('59 minus <10', 'masked'), 'fentanyl': ('30', '400')}
    assert m['g_years']['n_hosp'].to_list() == ['30', 'masked']
    assert m['a_dose_sanity'].select('n_hosp_negative', 'n_hosp').row(0) == ('30 minus <10', '30')


def test_rare_category_strings_collapse(tmp_path):
    # free text in a category column, used by < 10 stays, stays at the site
    S = _stays(12)
    odd_cat = (f"FROM ({S}) SELECT hospitalization_id, admin_dttm: t0 + INTERVAL 5 HOUR, "
               "med_name: 'FENTANYL 50 MCG PUSH', med_category: 'fentanyl per dr house', med_group: 'other', "
               "med_dose: 50.0, med_dose_unit: 'mcg', mar_action_name: 'Given', mar_action_category: 'given' "
               "WHERE i < 3")
    odd_mar = (f"FROM ({S}) SELECT hospitalization_id, admin_dttm: t0 + INTERVAL 7 HOUR, "
               "med_name: 'FENTANYL 50 MCG/ML INJ', med_category: 'fentanyl', med_group: 'analgesia', "
               "med_dose: 50.0, med_dose_unit: 'mcg', mar_action_name: 'Given', "
               "mar_action_category: 'given by rn smith' WHERE i < 3")
    ctx = med_ctx(tmp_path, medication_admin_intermittent=lambda q: add_rows(odd_mar)(add_rows(odd_cat)(q)))
    frames, _ = M.check_mapping(ctx)
    cats = set(frames['c2_mapping']['med_category'])
    assert 'fentanyl per dr house' not in cats and '(other value)' in cats
    frames, _ = M.check_mar_and_dose(ctx)
    mars = set(frames['a_mar_values']['mar_action_category'])
    assert 'given by rn smith' not in mars and '(other value)' in mars


def test_summary_shares_hide_small_sides(tmp_path):
    # a share whose bad side has 1-9 stays is not printed (row totals would give the bad rows back)
    neg = set_where('med_dose', '-30.0', "med_category = 'propofol' AND hospitalization_id < 'H003' "
                    "AND mar_action_category = 'start'")
    _, rows = M.check_mar_and_dose(med_ctx(tmp_path, medication_admin_continuous=neg))
    assert '%' not in [r.value for r in rows if r.metric == 'continuous negative doses'][0]
    load_conv(cont=conv_rows(97, drug='propofol') + conv_rows(
        3, drug='propofol', start=97, _convert_status='original unit is missing',
        _convert_status_details='original unit is missing'))
    _, rows = M.check_conversion(conv_ctx(tmp_path))
    assert '%' not in [r.value for r in rows if r.metric == 'continuous propofol conversion'][0]


def test_reverse_mapping_warns(tmp_path):
    # remifentanil charted under med_category fentanyl would enter fentanyl-equivalent exposure
    remi = set_where('med_name', "'REMIFENTANIL 5 MG/100 ML INFUSION'",
                     "med_category = 'fentanyl' AND hospitalization_id < 'H010'")
    ctx = med_ctx(tmp_path, n_stays=20, medication_admin_continuous=remi)
    _, rows = M.check_mapping(ctx)
    assert status_of(rows, 'continuous fentanyl rows not named for the drug') == ['WARN']
    assert status_of(rows, 'continuous propofol rows not named for the drug') == ['PASS']
    frames, _ = M.check_crosswalks(ctx)
    names = frames['h_med_names'].filter((pl.col('table') == 'continuous') & (pl.col('med_category') == 'fentanyl'))
    assert dict(names.select('med_name', 'names_the_drug').iter_rows())['REMIFENTANIL 5 MG/100 ML INFUSION'] is False


def test_epidural_mix_is_not_a_mapping_failure(tmp_path):
    S = _stays(20)
    epi = lambda cat: (f"FROM ({S}) SELECT hospitalization_id, admin_dttm: t0 + INTERVAL 7 HOUR, "
                       "med_name: 'BUPIVACAINE 0.1% - FENTANYL 2 MCG/ML EPIDURAL', "
                       f"med_category: '{cat}', med_group: 'other', med_dose: 8.0, med_dose_unit: 'mcg/hr', "
                       "mar_action_name: 'New Bag', mar_action_category: 'start' WHERE i < 4")
    _, rows = M.check_mapping(med_ctx(tmp_path, n_stays=20, medication_admin_continuous=add_rows(epi('bupivacaine'))))
    assert status_of(rows, 'continuous fentanyl name -> category') == ['PASS']
    # the same mix charted as fentanyl is the reverse error
    _, rows = M.check_mapping(med_ctx(tmp_path / 'b', n_stays=20,
                                      medication_admin_continuous=add_rows(epi('fentanyl'))))
    assert status_of(rows, 'continuous fentanyl rows not named for the drug') == ['WARN']


def test_pipeline_file_layout_warns(tmp_path):
    assert status_of(M.check_tables(site_ctx(tmp_path))[1], 'pipeline file layout') == ['PASS']
    assert status_of(M.check_tables(site_ctx(tmp_path / 'b', filetype='csv'))[1], 'pipeline file layout') == ['WARN']
    cfg = make_site(tmp_path / 'c')
    d = tmp_path / 'c' / 'data'
    (d / 'clif_adt.parquet').rename(d / 'adt.parquet')
    ctx = M.load_config(cfg, tmp_path / 'c' / 'out')
    M.register_views(ctx)
    assert status_of(M.check_tables(ctx)[1], 'pipeline file layout') == ['WARN']


def test_intermittent_mar_spelling_graded(tmp_path):
    # 02 drops not_given boluses by exact match before lowercasing: 'Not_Given' would count as doses
    ng = set_where('mar_action_category', "'Not_Given'", "hospitalization_id < 'H006'")
    _, rows = M.check_mar_and_dose(med_ctx(tmp_path, medication_admin_intermittent=ng))
    assert status_of(rows, 'intermittent mar_action_category spelling') == ['FAIL']
    _, rows = M.check_mar_and_dose(med_ctx(tmp_path / 'b'))
    assert status_of(rows, 'intermittent mar_action_category spelling') == ['PASS']


def test_text_timestamps_do_not_crash(tmp_path, no_clifpy):
    as_text = lambda q: (f"FROM ({q}) SELECT * REPLACE "
                         "(strftime(timezone('UTC', recorded_dttm), '%Y-%m-%d %H:%M:%S') AS recorded_dttm)")
    out = tmp_path / 'out'
    assert run_main(make_site(tmp_path, respiratory_support=as_text), out) == 0
    s = summary_of(out)
    assert s.filter(pl.col('metric') == 'datetime types')['status'].to_list() == ['FAIL']
    funnel = pl.read_csv(out / 'b_funnel.csv', infer_schema_length=0)
    assert funnel.filter(pl.col('step').str.starts_with('IMV'))['n_hosp'].item() == '12'


def test_log_carries_no_local_paths(tmp_path, no_clifpy):
    out = tmp_path / 'out'
    assert run_main(make_site(tmp_path), out) == 0
    assert str(tmp_path) not in (out / 'site_qa.log').read_text(encoding='utf-8')


def test_text_files_use_utf8():
    # a non-UTF-8 Windows locale cannot encode '≥' and would stop before the report is written
    calls = [line for line in SCRIPT.read_text(encoding='utf-8').splitlines()
             if re.search(r'\.(write_text|read_text)\(|FileHandler\(', line) and 'direct_url' not in line]
    assert calls and all("encoding='utf-8'" in line for line in calls), calls
