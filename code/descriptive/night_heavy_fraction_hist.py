"""Stage 1 — per-patient night-heavy fraction: distribution + figures.

For each hospitalization, computes the fraction of eligible full-24h ICU days
on which the patient runs hotter at night (see `_night_heavy.py` for the
definition/scope/denominator grid). Produces the distribution figures the
analyst inspects BEFORE committing to subgroup cutoffs, plus the
federation-clean summaries that Stage 2 and any future cross-site pooler read.

Inputs:
    output/{site}/model_input_by_id_imvday.parquet  (filtered to _is_full_24h_day)

Outputs:
    output/{site}/night_heavy_fraction_by_id.parquet
        PHI-tier — one row per hospitalization with n_elig/n_heavy/frac per
        combo. Carries `hospitalization_id`, so it stays under output/ and is
        NEVER shared. Stage 2 reads it.

    output_to_share/{site}/descriptive/night_heavy_fraction_hist_all.png
    output_to_share/{site}/descriptive/night_heavy_fraction_hist_ondrug.png
        4×2 grids (rows = drug scope, cols = night-heavy definition) of the
        per-patient fraction histogram, one figure per denominator. Vertical
        lines mark population mean / median / the data-driven interior cut.

    output_to_share/{site}/descriptive/night_heavy_fraction_stats.csv
        One row per combo: n_patients, mean, median, q1, q3, pct_zero,
        pct_full, interior_cut. Federation-clean (group-level only).

    output_to_share/{site}/descriptive/night_heavy_fraction_hist_bins.csv
        Long-format (key, scope, definition, denom, bin_left, bin_right,
        count) on a shared 0–1 grid (20 bins of width 0.05). Cross-site
        pooling is a pure sum-of-counts, mirroring los_histogram_bins.csv.

Usage:
    uv run python code/descriptive/night_heavy_fraction_hist.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from clifpy.utils.logging_config import get_logger

logger = get_logger("epi_sedation.descriptive.night_heavy_fraction_hist")

sys.path.insert(0, str(Path(__file__).parent))

from _night_heavy import (  # noqa: E402
    COMBOS,
    DEFINITION_LABELS,
    DEFINITIONS,
    DENOMS,
    SCOPE_COLORS,
    SCOPE_LABELS,
    SCOPES,
    compute_fractions,
    interior_cut,
)
from _shared import (  # noqa: E402
    SITE_NAME,
    apply_style,
    load_model_input,
    save_csv,
    save_fig,
)


# Shared 0–1 bin grid: 20 bins of width 0.05. frac==0 falls in the first bin,
# frac==1 in the last (np.histogram includes the rightmost edge). The exact
# spike masses at 0 and 1 are reported separately in the stats CSV.
_FRAC_BIN_EDGES = np.round(np.linspace(0.0, 1.0, 21), 4)


def _stats_long(frac_df: pd.DataFrame) -> pd.DataFrame:
    """One row per combo of population-level distribution summaries."""
    rows: list[dict] = []
    for combo in COMBOS:
        s = frac_df[f"frac_{combo.key}"].dropna()
        n = len(s)
        rows.append({
            "scope": combo.scope,
            "definition": combo.definition,
            "denom": combo.denom,
            "key": combo.key,
            "n_patients": int(n),
            "mean": float(s.mean()) if n else float("nan"),
            "median": float(s.median()) if n else float("nan"),
            "q1": float(s.quantile(0.25)) if n else float("nan"),
            "q3": float(s.quantile(0.75)) if n else float("nan"),
            "pct_zero": float((s == 0).mean() * 100) if n else float("nan"),
            "pct_full": float((s == 1).mean() * 100) if n else float("nan"),
            "interior_cut": float(interior_cut(s)) if n else float("nan"),
        })
    return pd.DataFrame(rows)


def _bins_long(frac_df: pd.DataFrame) -> pd.DataFrame:
    """Long-format bin counts on the shared 0–1 grid, one row group per combo."""
    rows: list[dict] = []
    for combo in COMBOS:
        s = frac_df[f"frac_{combo.key}"].dropna().astype(float)
        counts, _ = np.histogram(s, bins=_FRAC_BIN_EDGES)
        for i, c in enumerate(counts):
            rows.append({
                "key": combo.key,
                "scope": combo.scope,
                "definition": combo.definition,
                "denom": combo.denom,
                "bin_left": float(_FRAC_BIN_EDGES[i]),
                "bin_right": float(_FRAC_BIN_EDGES[i + 1]),
                "count": int(c),
            })
    return pd.DataFrame(rows)


def _plot_grid(frac_df: pd.DataFrame, denom: str):
    """4×2 grid (rows = scope, cols = definition) of fraction histograms."""
    fig, axes = plt.subplots(
        len(SCOPES), len(DEFINITIONS), figsize=(10, 13), sharex=True
    )
    for r, scope in enumerate(SCOPES):
        for c, definition in enumerate(DEFINITIONS):
            ax = axes[r, c]
            key = f"{scope}_{definition}_{denom}"
            s = frac_df[f"frac_{key}"].dropna().astype(float)
            n = len(s)
            ax.hist(
                s, bins=_FRAC_BIN_EDGES, color=SCOPE_COLORS[scope],
                edgecolor="white", linewidth=0.4,
            )
            if n:
                mean_v, med_v, cut_v = s.mean(), s.median(), interior_cut(s)
                ax.axvline(mean_v, color="black", linestyle="--", linewidth=1.0)
                ax.axvline(med_v, color="#1b7837", linestyle="-", linewidth=1.0)
                ax.axvline(cut_v, color="#762a83", linestyle=":", linewidth=1.2)
                pct0, pct1 = (s == 0).mean() * 100, (s == 1).mean() * 100
                subtitle = (
                    f"n={n:,}  |  @0%={pct0:.0f}%  @100%={pct1:.0f}%  |  "
                    f"mean={mean_v:.2f}"
                )
            else:
                subtitle = "no eligible patients"
            ax.set_title(
                f"{SCOPE_LABELS[scope]} — {DEFINITION_LABELS[definition]}\n{subtitle}",
                fontsize=8.5,
            )
            if r == len(SCOPES) - 1:
                ax.set_xlabel("Fraction of eligible days night-heavy")
            if c == 0:
                ax.set_ylabel("Hospitalizations")
            ax.set_xlim(0, 1)

    legend_handles = [
        Line2D([0], [0], color="black", linestyle="--", label="mean"),
        Line2D([0], [0], color="#1b7837", linestyle="-", label="median"),
        Line2D([0], [0], color="#762a83", linestyle=":", label="interior cut (Occasional|Frequent)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        f"{SITE_NAME.upper()} — per-patient night-heavy fraction "
        f"(denominator: {'all full-24h days' if denom == 'all' else 'on-drug days'})\n"
        "Each panel: distribution across hospitalizations of the share of eligible "
        "days with higher sedation at night.",
        fontsize=11, y=0.997,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.99))
    return fig


def main() -> None:
    apply_style()

    df = load_model_input()
    n_rows_all = len(df)
    df = df[df["_is_full_24h_day"]].copy()
    logger.info(
        f"Loaded model_input: {n_rows_all:,} day-rows → "
        f"{len(df):,} full-24h day-rows across "
        f"{df['hospitalization_id'].nunique():,} hospitalizations"
    )

    frac_df = compute_fractions(df)
    logger.info(f"Computed fractions for {len(frac_df):,} hospitalizations")

    # PHI-tier — keeps hospitalization_id; stays under output/, never shared.
    phi_path = f"output/{SITE_NAME}/night_heavy_fraction_by_id.parquet"
    frac_df.to_parquet(phi_path, index=False)
    logger.info(f"Wrote {phi_path}")

    save_csv(_stats_long(frac_df), "night_heavy_fraction_stats")
    save_csv(_bins_long(frac_df), "night_heavy_fraction_hist_bins")

    for denom in DENOMS:
        fig = _plot_grid(frac_df, denom)
        save_fig(fig, f"night_heavy_fraction_hist_{denom}")
        plt.close(fig)


if __name__ == "__main__":
    main()
