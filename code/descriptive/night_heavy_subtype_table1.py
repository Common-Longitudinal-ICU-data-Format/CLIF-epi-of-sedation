"""Stage 2 — night-heavy subtypes: assignment + stratified Table 1.

Consumes Stage 1's per-hospitalization fraction parquet, assigns each
hospitalization to an ordered subgroup (Never / Occasional / Frequent / Every
night) for every definition × scope × denominator combo, then compares baseline
characteristics across subgroups with a stratified Table 1.

The subgroup cut for the open interval (0, 1) is population-derived (the
distribution median by default; one knob — `SUBTYPE_SCHEME` in `_night_heavy.py`).
Inspect the Stage-1 histograms first, then retune that constant if desired and
rerun this stage.

Inputs:
    output/{site}/night_heavy_fraction_by_id.parquet   (from Stage 1)
    output/{site}/cohort_meta_by_id.parquet            (per-stay baseline)
    output/{site}/model_input_by_id_imvday.parquet     (sex_category lookup)

Outputs:
    output_to_share/{site}/descriptive/night_heavy_subtype_table1_{key}.csv
        Stratified Table 1, one per combo (up to 16). Columns = subgroups
        present + Overall; rows = baseline vars (continuous median [IQR] /
        mean (SD); categorical n (%)). Best-effort: a combo whose subgroups are
        too sparse for tableone's p-value is retried without p-values.

    output_to_share/{site}/descriptive/night_heavy_subtype_counts.csv
        One row per (combo × subgroup) with n_patients, plus an
        "Excluded (no eligible days)" row per combo and the interior cut used.
        Shows how stable subgroup membership is across the 16 definitional
        choices — a key methodological output. Federation-clean (counts only).

Usage:
    uv run python code/descriptive/night_heavy_subtype_table1.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tableone

from clifpy.utils.logging_config import get_logger

logger = get_logger("epi_sedation.descriptive.night_heavy_subtype_table1")

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))  # for _table1_schema

from _night_heavy import (  # noqa: E402
    COMBOS,
    SUBTYPE_LABELS,
    assign_subtypes,
    interior_cut,
)
from _shared import (  # noqa: E402
    SITE_NAME,
    TABLES_DIR,
    ensure_dirs,
)
from _table1_schema import (  # noqa: E402
    BINARY_DISPLAY_LEVEL,
    CATEGORICAL_VARS_PER_STAY,
    CONTINUOUS_VARS,
    NONNORMAL_VARS,
)


def _yes_no(series: pd.Series) -> pd.Series:
    """Map a binary flag (bool / 0-1 / truthy) to 'Yes'/'No', preserving NaN."""
    return series.map(
        lambda v: ("Yes" if bool(v) else "No") if pd.notna(v) else np.nan
    )


def _build_baseline() -> pd.DataFrame:
    """Per-hospitalization baseline frame: cohort_meta + sex + fractions."""
    meta = pd.read_parquet(f"output/{SITE_NAME}/cohort_meta_by_id.parquet")

    # sex_category lives on the per-day model input, not cohort_meta. Take the
    # earliest-day value per hospitalization (mirrors 06_table1.py's day-1 join,
    # but min-day is robust if a hosp has no _nth_day == 1 row).
    mi = pd.read_parquet(
        f"output/{SITE_NAME}/model_input_by_id_imvday.parquet",
        columns=["hospitalization_id", "_nth_day", "sex_category"],
    )
    sex = (
        mi.sort_values(["hospitalization_id", "_nth_day"])
        .drop_duplicates("hospitalization_id")[["hospitalization_id", "sex_category"]]
    )
    meta = meta.merge(sex, on="hospitalization_id", how="left")

    # Derived mortality flags (identical predicate to 06_table1.py:144-146).
    _dc = meta["discharge_category"].astype("string").str.lower()
    meta["died_in_hospital"] = _dc.eq("expired")
    meta["died_or_hospice"] = _dc.isin(["expired", "hospice"])

    frac = pd.read_parquet(f"output/{SITE_NAME}/night_heavy_fraction_by_id.parquet")
    meta = meta.merge(frac, on="hospitalization_id", how="left")
    return meta


# Binary flags that should render as a single Yes/No row in tableone.
_BINARY_FLAGS = [c for c in BINARY_DISPLAY_LEVEL if c in CATEGORICAL_VARS_PER_STAY]


def _build_tableone(d: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Stratified Table 1 across the subgroup column; flattened to a CSV frame.

    Returns the flattened tableone frame (MultiIndex columns collapsed to the
    group labels). Raises if tableone cannot be built at all.
    """
    d = d.copy()
    # tableone's internal pivots break on a Categorical groupby (InvalidIndexError);
    # pass plain strings and supply ordering via `order=` (see archived
    # dose_pattern_6group_table1.py:84-87).
    d[group_col] = d[group_col].astype(str)
    for c in _BINARY_FLAGS:
        if c in d.columns:
            d[c] = _yes_no(d[c])

    cont = [c for c in CONTINUOUS_VARS if c in d.columns]
    nonnormal = [c for c in NONNORMAL_VARS if c in d.columns]
    cat = [c for c in CATEGORICAL_VARS_PER_STAY if c in d.columns]

    present = [lbl for lbl in SUBTYPE_LABELS if (d[group_col] == lbl).any()]
    # p-values need ≥ 2 non-empty groups.
    want_pval = len(present) >= 2

    try:
        t1 = tableone.TableOne(
            data=d, continuous=cont, categorical=cat, nonnormal=nonnormal,
            groupby=group_col, order={group_col: present}, pval=want_pval,
        )
    except Exception as exc:  # noqa: BLE001 — sparse-cell p-value failures
        logger.warning(f"  tableone with pval={want_pval} failed ({exc}); retrying without pval")
        t1 = tableone.TableOne(
            data=d, continuous=cont, categorical=cat, nonnormal=nonnormal,
            groupby=group_col, order={group_col: present}, pval=False,
        )

    out = t1.tableone.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(-1)
    return out


def main() -> None:
    ensure_dirs()
    base = _build_baseline()
    logger.info(f"Baseline frame: {len(base):,} hospitalizations")

    count_rows: list[dict] = []

    for combo in COMBOS:
        frac_col = f"frac_{combo.key}"
        s = base[frac_col]
        cut = interior_cut(s)
        subtype = assign_subtypes(s, cut=cut)

        d = base.copy()
        d["_subtype"] = subtype
        n_excluded = int(d["_subtype"].isna().sum())
        d_grp = d.dropna(subset=["_subtype"])

        # Subgroup-size overview rows (always computable).
        vc = (
            pd.Series(d["_subtype"]).value_counts().reindex(SUBTYPE_LABELS, fill_value=0)
        )
        for lbl in SUBTYPE_LABELS:
            count_rows.append({
                "scope": combo.scope, "definition": combo.definition,
                "denom": combo.denom, "key": combo.key,
                "subtype": lbl, "n_patients": int(vc[lbl]),
                "interior_cut": round(float(cut), 4),
            })
        count_rows.append({
            "scope": combo.scope, "definition": combo.definition,
            "denom": combo.denom, "key": combo.key,
            "subtype": "Excluded (no eligible days)", "n_patients": n_excluded,
            "interior_cut": round(float(cut), 4),
        })

        n_groups = d_grp["_subtype"].nunique()
        if len(d_grp) == 0 or n_groups < 1:
            logger.info(f"[{combo.key}] no subtyped patients — skipping Table 1")
            continue

        try:
            out_df = _build_tableone(d_grp, "_subtype")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[{combo.key}] Table 1 build failed entirely: {exc}")
            continue

        path = f"{TABLES_DIR}/night_heavy_subtype_table1_{combo.key}.csv"
        out_df.to_csv(path)
        logger.info(
            f"[{combo.key}] cut={cut:.3f}  groups={n_groups}  "
            f"excluded={n_excluded:,}  → {Path(path).name}"
        )

    counts_df = pd.DataFrame(count_rows)
    counts_path = f"{TABLES_DIR}/night_heavy_subtype_counts.csv"
    counts_df.to_csv(counts_path, index=False)
    logger.info(f"Wrote {counts_path}  ({len(counts_df)} rows)")


if __name__ == "__main__":
    main()
