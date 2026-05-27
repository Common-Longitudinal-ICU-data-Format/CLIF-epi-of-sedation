"""Daytime covariate distributions by 6-group dose pattern — box + violin.

Asks: on a patient-day, given the night-vs-day dose pattern for a drug, what did
the patient's DAYTIME clinical state look like? If the "markedly higher at night"
days were already sicker during the day (lower P/F, higher SOFA, rising pressors),
the overnight increase looks reactive/justified; if their daytime state matches the
"no change" days, it looks circadian/staffing-driven.

For each drug, patient-days (the modeling cohort — the exact set the regression
controlled for) are classified into the 6 dose-pattern groups via
`categorize_diff_6way`, and each daytime model covariate is shown as a box plot AND
a violin plot, x = group, y = covariate value.

Covariates (13 per drug), in 4 blocks:
  - Daytime physiology @7pm (going into the night): P/F, pH, NEE.
  - Daytime trajectory Δ(7pm−7am): ΔP/F, ΔpH, ΔNEE — intra-day deterioration.
  - Severity: SOFA total.
  - Daytime sedative rates: propofol / fentanyl-eq / midazolam-eq.
  - Static baseline (context / negative control): age, CCI, weight.

Inputs:
    output/{site}/model_input_by_id_imvday.parquet  (via load_modeling())

Outputs:
    output_to_share/{site}/descriptive/daytime_covariates_by_6group_box_{drug}.png
    output_to_share/{site}/descriptive/daytime_covariates_by_6group_violin_{drug}.png
        6 figures (3 drugs × {box, violin}); 13 covariate panels each.
    output_to_share/{site}/descriptive/daytime_covariates_by_6group_stats.csv
        Federation-clean (drug, covariate, group, n, mean, sd, median, q1, q3).

All outputs are group-level aggregates — no IDs surface.

Usage:
    uv run python code/descriptive/daytime_covariates_by_6group.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from clifpy.utils.logging_config import get_logger

logger = get_logger("epi_sedation.descriptive.daytime_covariates_by_6group")

sys.path.insert(0, str(Path(__file__).parent))

from _shared import (  # noqa: E402
    DAY_COLS,
    DIFF_COLS,
    DOSE_PATTERN_COLORS,
    DOSE_PATTERN_LABELS,
    DRUG_LABELS,
    DRUGS,
    NIGHT_COLS,
    THRESHOLDS,
    apply_style,
    categorize_diff_6way,
    load_modeling,
    save_csv,
    save_fig,
)

# Two-line x-axis labels for the 6 dose-pattern groups (spelled out — no
# cryptic "Slt." abbreviation). "Markedly" = night−day diff beyond the clinical
# threshold; "Slightly" = nonzero diff but within the threshold.
GROUP_ABBREV = {
    "Not receiving that day": "Not on\ndrug",
    "Markedly higher at day": "Markedly\nhigher day",
    "Slightly higher at day": "Slightly\nhigher day",
    "Receiving and equal": "Equal\n(on drug)",
    "Slightly higher at night": "Slightly\nhigher night",
    "Markedly higher at night": "Markedly\nhigher night",
}

# X-axis order: "Not on drug" leftmost, then the day → night gradient.
# Local to this figure — does NOT change the global DOSE_PATTERN_LABELS order
# used elsewhere (stacked bars etc.).
PLOT_GROUP_ORDER = (
    "Not receiving that day",
    "Markedly higher at day",
    "Slightly higher at day",
    "Receiving and equal",
    "Slightly higher at night",
    "Markedly higher at night",
)

# Covariate panels (df column → display label). Δ columns are derived in main().
# `is_delta` panels get a y=0 reference line. Order defines the grid reading order.
COVARIATES: list[tuple[str, str, bool]] = [
    ("_pf_7pm",  "P/F ratio @7pm",            False),
    ("_ph_7pm",  "pH @7pm",                   False),
    ("nee_7pm",  "NEE @7pm (mcg/kg/min)",     False),
    ("_d_pf",    "Δ P/F (7pm − 7am)",         True),
    ("_d_ph",    "Δ pH (7pm − 7am)",          True),
    ("_d_nee",   "Δ NEE (7pm − 7am)",         True),
    ("sofa_total",                  "SOFA total",                     False),
    ("_prop_day_mcg_kg_min_total",  "Daytime propofol (mcg/kg/min)",  False),
    ("_fenteq_day_mcg_hr_total",    "Daytime fentanyl eq (mcg/hr)",   False),
    ("_midazeq_day_mg_hr_total",    "Daytime midazolam eq (mg/hr)",   False),
    ("age",        "Age (yr)",        False),
    ("cci_score",  "Charlson CCI",    False),
    ("weight_kg",  "Weight (kg)",     False),
]


def _robust_range(s: pd.Series) -> tuple[float, float]:
    """1st–99th pct display window; pads a hair so medians aren't on the edge."""
    v = s.dropna().to_numpy()
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, [1, 99])
    if lo == hi:  # near-constant (e.g. NEE mostly 0) — give it a sliver of height
        hi = lo + (abs(lo) * 0.05 + 1.0)
    return float(lo), float(hi)


def _group_series(df: pd.DataFrame, drug: str) -> pd.Series:
    """Ordered 6-group membership for one drug, as a plain (non-categorical) Series."""
    cat = categorize_diff_6way(
        df[DIFF_COLS[drug]], df[DAY_COLS[drug]], df[NIGHT_COLS[drug]], THRESHOLDS[drug],
    )
    return pd.Series(cat, index=df.index).astype("object")


def _stats_rows(df: pd.DataFrame, g: pd.Series, drug: str) -> list[dict]:
    """Per (covariate × group) summary stats on UNCLIPPED values (federation CSV)."""
    rows: list[dict] = []
    for col, label, _is_delta in COVARIATES:
        for lab in DOSE_PATTERN_LABELS:
            v = df.loc[g == lab, col].dropna()
            n = len(v)
            rows.append({
                "drug": drug, "covariate": col, "covariate_label": label,
                "group": lab, "n": int(n),
                "mean":   float(v.mean())   if n else float("nan"),
                "sd":     float(v.std(ddof=1)) if n > 1 else float("nan"),
                "median": float(v.median()) if n else float("nan"),
                "q1":     float(v.quantile(0.25)) if n else float("nan"),
                "q3":     float(v.quantile(0.75)) if n else float("nan"),
            })
    return rows


def _render(df: pd.DataFrame, g: pd.Series, drug: str, kind: str):
    """One figure (box or violin) — 13 covariate panels for a drug."""
    ncov = len(COVARIATES)
    ncols = 4
    nrows = math.ceil(ncov / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.7 * nrows))
    axes = axes.flatten()
    positions = np.arange(len(PLOT_GROUP_ORDER))
    colors = [DOSE_PATTERN_COLORS[lab] for lab in PLOT_GROUP_ORDER]

    for ax, (col, label, is_delta) in zip(axes, COVARIATES):
        lo, hi = _robust_range(df[col])
        per_group = [df.loc[g == lab, col].dropna().clip(lo, hi).to_numpy()
                     for lab in PLOT_GROUP_ORDER]

        if kind == "violin":
            valid = [i for i, d in enumerate(per_group) if len(d) >= 2 and np.ptp(d) > 0]
            if valid:
                vp = ax.violinplot([per_group[i] for i in valid],
                                   positions=positions[valid], widths=0.85,
                                   showmedians=True, showextrema=False)
                for body, i in zip(vp["bodies"], valid):
                    body.set_facecolor(colors[i]); body.set_alpha(0.75)
                    body.set_edgecolor("dimgray")
                if "cmedians" in vp:
                    vp["cmedians"].set_color("black"); vp["cmedians"].set_linewidth(1.0)
        else:  # box
            valid = [i for i, d in enumerate(per_group) if len(d) >= 1]
            if valid:
                bp = ax.boxplot([per_group[i] for i in valid],
                                positions=positions[valid], widths=0.6,
                                patch_artist=True, showfliers=False,
                                medianprops=dict(color="black", linewidth=1.0))
                for patch, i in zip(bp["boxes"], valid):
                    patch.set_facecolor(colors[i]); patch.set_alpha(0.85)

        if is_delta:
            ax.axhline(0, color="black", linestyle="--", linewidth=0.7, alpha=0.6)
        ax.set_xticks(positions)
        ax.set_xticklabels([GROUP_ABBREV[lab] for lab in PLOT_GROUP_ORDER], fontsize=6.5)
        ax.set_xlim(-0.6, len(PLOT_GROUP_ORDER) - 0.4)
        ax.set_ylim(lo, hi)
        ax.set_title(label, fontsize=9.5)

    for ax in axes[ncov:]:
        ax.set_visible(False)

    # Per-group totals (constant across panels for this drug; missingness per
    # covariate lives in the stats CSV, not here, to keep panels uncluttered).
    totals = g.value_counts().reindex(PLOT_GROUP_ORDER, fill_value=0)
    totals_line = "   ".join(
        f"{GROUP_ABBREV[lab].replace(chr(10), ' ')}={int(totals[lab]):,}"
        for lab in PLOT_GROUP_ORDER
    )
    kind_title = "violin" if kind == "violin" else "box"
    fig.suptitle(
        f"{DRUG_LABELS[drug]} — daytime covariates by 6-group dose pattern "
        f"({kind_title}; modeling-cohort patient-days)\n"
        f"Group n:  {totals_line}",
        fontsize=12, y=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_fig(fig, f"daytime_covariates_by_6group_{kind}_{drug}")
    plt.close(fig)


def main() -> None:
    apply_style()

    df = load_modeling().copy()
    logger.info(
        f"Modeling cohort: {len(df):,} patient-days across "
        f"{df['hospitalization_id'].nunique():,} hospitalizations"
    )

    # Δ(7pm − 7am) trajectory covariates (NaN if either boundary missing).
    df["_d_pf"] = df["_pf_7pm"] - df["_pf_7am"]
    df["_d_ph"] = df["_ph_7pm"] - df["_ph_7am"]
    df["_d_nee"] = df["nee_7pm"] - df["nee_7am"]

    all_stats: list[dict] = []
    for drug in DRUGS:
        g = _group_series(df, drug)
        all_stats.extend(_stats_rows(df, g, drug))
        _render(df, g, drug, "box")
        _render(df, g, drug, "violin")
        # Headline log: SOFA + 7pm-P/F medians for the two extreme groups.
        for col in ("sofa_total", "_pf_7pm", "_d_pf"):
            med_day = df.loc[g == "Markedly higher at day", col].median()
            med_night = df.loc[g == "Markedly higher at night", col].median()
            logger.info(f"  [{drug}] {col}: median(mark.day)={med_day:.1f}  "
                        f"median(mark.night)={med_night:.1f}")

    save_csv(pd.DataFrame(all_stats), "daytime_covariates_by_6group_stats")


if __name__ == "__main__":
    main()
