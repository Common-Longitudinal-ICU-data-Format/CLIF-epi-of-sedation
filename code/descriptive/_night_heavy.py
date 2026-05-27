"""Patient-level "night-heavy sedation" phenotyping primitives.

Aggregates the patient-DAY night-vs-day dose signal up to the
hospitalization level: of a patient's eligible full-24h ICU days, what
fraction show higher sedation at night? That fraction is then binned into
discrete subgroups (Never / Occasional / Frequent / Every night) so the
baseline characteristics of different phenotypes can be compared — separating
patients who run hotter at night on one or two nights from those who do it
every night.

Shared core for the two-stage analysis:

  Stage 1  code/descriptive/night_heavy_fraction_hist.py
           — compute per-hospitalization fractions + distribution figures.
  Stage 2  code/descriptive/night_heavy_subtype_table1.py
           — assign subgroups + stratified Table 1.

The analysis spans a full grid so the night-heavy definition / drug scope /
denominator can each be examined "every way":

  definition ∈ {thr, pos}
      thr  — night−day diff exceeds the clinical threshold (_shared.THRESHOLDS):
             the "Markedly higher at night" band of categorize_diff_6way.
      pos  — night−day diff > 0 (any positive difference, no threshold).
  scope      ∈ {anysed, prop, fenteq, midazeq}
      anysed — a day is night-heavy if ANY of the three sedatives qualifies.
  denom      ∈ {all, ondrug}
      all    — denominator = all of the patient's full-24h days.
      ondrug — denominator = full-24h days the patient was on the drug (for
               anysed: on ANY sedative). Measures night-leaning AMONG dosed days.

Every figure/table keys outputs off the canonical `key` string
``f"{scope}_{definition}_{denom}"`` (e.g. "anysed_thr_all", "prop_pos_ondrug").

Unit of analysis is the HOSPITALIZATION (the cohort is built per qualifying
IMV episode; a patient with two qualifying admissions appears twice). All
aggregation groups by `hospitalization_id`.

Terminology note (inherited from _shared.py): we deliberately avoid
"up-titration" (implies goal-directed dose change). "Night-heavy" == a
descriptively higher dose on the night shift than the day shift, no mechanism
implied.
"""

from __future__ import annotations

import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from _shared import (  # noqa: E402
    DIFF_COLS,
    DRUG_COLORS,
    DRUGS,
    ON_DRUG_FLAGS,
    THRESHOLDS,
)


# ── Grid axes ───────────────────────────────────────────────────────────────
DEFINITIONS = ("thr", "pos")
DENOMS = ("all", "ondrug")
# anysed first so the combined phenotype reads as the headline; per-drug after.
SCOPES = ("anysed",) + DRUGS

SCOPE_LABELS = {
    "anysed": "Any sedative",
    "prop": "Propofol",
    "fenteq": "Fentanyl eq.",
    "midazeq": "Midazolam eq.",
}
# Neutral slate for the combined scope; reuse the per-drug palette otherwise.
SCOPE_COLORS = {"anysed": "#607d8b", **DRUG_COLORS}

DEFINITION_LABELS = {"thr": "above threshold", "pos": "any positive diff"}
DENOM_LABELS = {"all": "all full-24h days", "ondrug": "on-drug days"}


Combo = namedtuple("Combo", ["scope", "definition", "denom", "key", "label"])


def _build_combos() -> list[Combo]:
    combos: list[Combo] = []
    for scope in SCOPES:
        for definition in DEFINITIONS:
            for denom in DENOMS:
                key = f"{scope}_{definition}_{denom}"
                label = (
                    f"{SCOPE_LABELS[scope]} — {DEFINITION_LABELS[definition]} "
                    f"({DENOM_LABELS[denom]})"
                )
                combos.append(Combo(scope, definition, denom, key, label))
    return combos


# 4 scopes × 2 definitions × 2 denominators = 16 combos.
COMBOS: list[Combo] = _build_combos()

# The combination featured in the PDF report and treated as the primary lens:
# any sedative, threshold definition, all full-24h days.
HEADLINE_KEY = "anysed_thr_all"


# ── Per-day flags ─────────────────────────────────────────────────────────────
def _drug_night_heavy(df: pd.DataFrame, drug: str, definition: str) -> pd.Series:
    """Per patient-day boolean: is `drug` higher at night under `definition`?"""
    diff = df[DIFF_COLS[drug]]
    if definition == "thr":
        return diff > THRESHOLDS[drug]
    if definition == "pos":
        return diff > 0
    raise ValueError(f"unknown definition {definition!r} (expected 'thr' or 'pos')")


def night_heavy_day_flag(df: pd.DataFrame, scope: str, definition: str) -> pd.Series:
    """Per patient-day boolean night-heavy flag for a scope.

    For `anysed`, the day is night-heavy if ANY of the three sedatives is
    higher at night under `definition`.
    """
    if scope == "anysed":
        out = pd.Series(False, index=df.index)
        for drug in DRUGS:
            out = out | _drug_night_heavy(df, drug, definition)
        return out
    return _drug_night_heavy(df, scope, definition)


def on_drug_day_flag(df: pd.DataFrame, scope: str) -> pd.Series:
    """Per patient-day boolean: was the drug (or, for anysed, ANY sedative) given?

    Uses the canonical hurdle flags `_X_any` (= day_rate > 0 OR night_rate > 0).
    """
    if scope == "anysed":
        out = pd.Series(False, index=df.index)
        for drug in DRUGS:
            out = out | df[ON_DRUG_FLAGS[drug]].astype(bool)
        return out
    return df[ON_DRUG_FLAGS[scope]].astype(bool)


# ── Per-hospitalization fractions ─────────────────────────────────────────────
def compute_fractions(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate full-24h patient-days to one row per hospitalization.

    Expects `df` already filtered to full-24h days (caller applies
    `_is_full_24h_day`). For every combo emits:

      n_elig_{key}   — eligible days (all full-24h days, or on-drug days)
      n_heavy_{key}  — eligible days that are night-heavy
      frac_{key}     — n_heavy / n_elig  (NaN when n_elig == 0, e.g. on-drug
                       denominator for a patient never on the drug)

    Plus `n_full24h_days` = total full-24h days for the hospitalization.
    """
    df = df.copy()

    # Materialize per-day flags once, then a single groupby with named aggs.
    agg_spec: dict[str, tuple[str, str]] = {}
    for scope in SCOPES:
        df[f"_od_{scope}"] = on_drug_day_flag(df, scope).astype(int)
        for definition in DEFINITIONS:
            df[f"_nh_{scope}_{definition}"] = night_heavy_day_flag(
                df, scope, definition
            ).astype(int)

    for combo in COMBOS:
        elig_col = f"_elig_{combo.key}"
        heavy_col = f"_heavy_{combo.key}"
        if combo.denom == "all":
            df[elig_col] = 1
        else:  # ondrug
            df[elig_col] = df[f"_od_{combo.scope}"]
        df[heavy_col] = df[f"_nh_{combo.scope}_{combo.definition}"] * df[elig_col]
        agg_spec[f"n_elig_{combo.key}"] = (elig_col, "sum")
        agg_spec[f"n_heavy_{combo.key}"] = (heavy_col, "sum")

    grouped = df.groupby("hospitalization_id")
    out = grouped.agg(**agg_spec)
    out["n_full24h_days"] = grouped.size()
    out = out.reset_index()

    for combo in COMBOS:
        n_elig = out[f"n_elig_{combo.key}"]
        out[f"frac_{combo.key}"] = np.where(
            n_elig > 0, out[f"n_heavy_{combo.key}"] / n_elig, np.nan
        )
    return out


# ── Subgroup assignment ───────────────────────────────────────────────────────
# Ordered subgroup labels. "Never" and "Every night" are the exact-0 / exact-1
# spikes; the open interval (0,1) is split at a single population-derived cut
# into Occasional / Frequent.
SUBTYPE_LABELS = ("Never", "Occasional", "Frequent", "Every night")

# The single tunable knob for where the interior split lands. "median" is
# data-driven (population median of the open-interval fractions). Set to a
# float in (0,1) to pin a fixed cut after eyeballing the Stage-1 histogram.
SUBTYPE_SCHEME: str | float = "median"


def interior_cut(frac_series: pd.Series, scheme: str | float = SUBTYPE_SCHEME) -> float:
    """Return the interior cut point for the open interval (0, 1).

    Data-driven default: the population median of fractions strictly between
    0 and 1 (i.e. patients who are night-heavy on some-but-not-all eligible
    days). The Stage-1 histogram draws this so the choice is visible before it
    feeds the Stage-2 subgrouping.
    """
    if isinstance(scheme, (int, float)) and not isinstance(scheme, bool):
        return float(scheme)
    interior = frac_series[(frac_series > 0) & (frac_series < 1)].dropna()
    if len(interior) == 0:
        return 0.5  # degenerate fallback — every patient is Never/Every night
    if scheme == "median":
        return float(interior.median())
    raise ValueError(f"unknown SUBTYPE_SCHEME {scheme!r} (expected 'median' or a float)")


def assign_subtypes(
    frac_series: pd.Series, cut: float | None = None
) -> pd.Categorical:
    """Bin the per-patient night-heavy fraction into ordered subgroups.

      Never        frac == 0
      Occasional   0 < frac <= cut
      Frequent     cut < frac < 1
      Every night  frac == 1

    `cut` defaults to `interior_cut(frac_series)` (population median). Patients
    with NaN frac (no eligible days under that combo's denominator) map to NaN
    and are excluded from the stratified comparison.
    """
    if cut is None:
        cut = interior_cut(frac_series)
    s = frac_series
    out = pd.Series(pd.NA, index=s.index, dtype="object")
    out[s == 0] = SUBTYPE_LABELS[0]
    out[(s > 0) & (s <= cut)] = SUBTYPE_LABELS[1]
    out[(s > cut) & (s < 1)] = SUBTYPE_LABELS[2]
    out[s == 1] = SUBTYPE_LABELS[3]
    return pd.Categorical(out, categories=list(SUBTYPE_LABELS), ordered=True)
