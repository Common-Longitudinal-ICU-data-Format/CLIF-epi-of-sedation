"""Pooled day-level proportion of full-24h patient-days that are night-higher.

The patient-DAY companion to the patient-level subtyping (`night_heavy_*`):
of ALL full-24h patient-days (pooled across patients, not per-patient), what
fraction show higher sedation at night, and markedly higher? This is the
clean headline statistic — immune to the length-of-stay confound that
complicates the per-patient "Every night" subgroup.

For every scope × definition × denominator combo it reports the proportion
`n_night_higher / n_eligible_days`:

  definition ∈ {pos, thr}  — pos = night−day diff > 0; thr = diff above the
                             clinical THRESHOLDS ("markedly higher at night").
  scope      ∈ {anysed, prop, fenteq, midazeq}  — anysed = ANY sedative qualifies.
  denom      ∈ {all, ondrug}  — all = every full-24h day; ondrug = full-24h days
                                the drug (for anysed, any sedative) was given.

Inputs:
    output/{site}/model_input_by_id_imvday.parquet  (filtered to _is_full_24h_day)

Outputs:
    output_to_share/{site}/descriptive/night_higher_day_proportion.csv
        Federation-clean — one row per (scope, definition, denom):
        (n_night_higher, n_eligible_days, prop, ci_low, ci_high, n_full24h_days).
        Counts are the pooling primitives; the cross-site pooler recomputes
        Wilson CIs on summed counts.
    output_to_share/{site}/descriptive/night_higher_day_proportion.png
        1×2 grouped bars (cols = denominator), x = scope, two bars/scope
        (any-positive vs markedly) with Wilson 95% CI error bars.

This is a pure day-count aggregate — no IDs surface.

Usage:
    uv run python code/descriptive/night_higher_day_proportion.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from statsmodels.stats.proportion import proportion_confint

from clifpy.utils.logging_config import get_logger

logger = get_logger("epi_sedation.descriptive.night_higher_day_proportion")

sys.path.insert(0, str(Path(__file__).parent))

from _night_heavy import (  # noqa: E402
    DEFINITIONS,
    DENOMS,
    SCOPE_LABELS,
    SCOPES,
    night_heavy_day_flag,
    on_drug_day_flag,
)
from _shared import (  # noqa: E402
    SITE_NAME,
    apply_style,
    save_csv,
    save_fig,
)

# Bars within a scope: "any positive" (lighter) vs "markedly" (darker).
_DEF_BAR_COLORS = {"pos": "#9ecae1", "thr": "#08519c"}
_DENOM_TITLE = {"all": "Denominator: all full-24h days",
                "ondrug": "Denominator: on-drug days"}


def _wilson(k: int, n: int) -> tuple[float, float, float]:
    """Point estimate + Wilson 95% CI as proportions. (0,0,0) when n == 0."""
    if n == 0:
        return 0.0, 0.0, 0.0
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return k / n, float(lo), float(hi)


def _compute(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (scope, definition, denom) with counts + Wilson CI."""
    n_full24h = len(df)
    rows: list[dict] = []
    for scope in SCOPES:
        on_drug = on_drug_day_flag(df, scope)
        for definition in DEFINITIONS:
            nh = night_heavy_day_flag(df, scope, definition)
            for denom in DENOMS:
                elig = pd.Series(True, index=df.index) if denom == "all" else on_drug
                n_elig = int(elig.sum())
                k = int((nh & elig).sum())
                prop, lo, hi = _wilson(k, n_elig)
                rows.append({
                    "scope": scope,
                    "definition": definition,
                    "denom": denom,
                    "n_night_higher": k,
                    "n_eligible_days": n_elig,
                    "prop": prop,
                    "ci_low": lo,
                    "ci_high": hi,
                    "n_full24h_days": n_full24h,
                })
    return pd.DataFrame(rows)


def _plot(stats: pd.DataFrame):
    """1×2 grouped bars (one panel per denominator)."""
    fig, axes = plt.subplots(1, len(DENOMS), figsize=(13, 5.5), sharey=True)
    x = np.arange(len(SCOPES))
    width = 0.38

    for ax, denom in zip(axes, DENOMS):
        for di, definition in enumerate(DEFINITIONS):
            sub = stats[(stats["denom"] == denom) & (stats["definition"] == definition)]
            sub = sub.set_index("scope").reindex(SCOPES)
            props = sub["prop"].to_numpy() * 100
            lo = sub["ci_low"].to_numpy() * 100
            hi = sub["ci_high"].to_numpy() * 100
            yerr = np.vstack([props - lo, hi - props])
            offset = (di - (len(DEFINITIONS) - 1) / 2) * width
            bars = ax.bar(
                x + offset, props, width, yerr=yerr, capsize=3,
                color=_DEF_BAR_COLORS[definition],
                label="Any positive (night > day)" if definition == "pos"
                else "Markedly higher (> threshold)",
                edgecolor="white", linewidth=0.5,
            )
            for rect, p in zip(bars, props):
                ax.text(rect.get_x() + rect.get_width() / 2, p, f"{p:.0f}%",
                        ha="center", va="bottom", fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels([SCOPE_LABELS[s] for s in SCOPES], rotation=15, ha="right")
        ax.set_title(_DENOM_TITLE[denom], fontsize=10)
        ax.set_ylim(0, max(60, stats["ci_high"].max() * 100 * 1.1))
    axes[0].set_ylabel("% of patient-days night-higher")

    handles = [Patch(facecolor=_DEF_BAR_COLORS["pos"], label="Any positive (night > day)"),
               Patch(facecolor=_DEF_BAR_COLORS["thr"], label="Markedly higher (> threshold)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        f"{SITE_NAME.upper()} — share of full-24h patient-days with higher sedation at night\n"
        "Pooled across all patients; error bars = Wilson 95% CI.",
        fontsize=12, y=1.0,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    return fig


def main() -> None:
    apply_style()

    df = pd.read_parquet(f"output/{SITE_NAME}/model_input_by_id_imvday.parquet")
    df = df[df["_is_full_24h_day"]].copy()
    logger.info(
        f"Loaded {len(df):,} full-24h patient-days across "
        f"{df['hospitalization_id'].nunique():,} hospitalizations"
    )

    stats = _compute(df)
    save_csv(stats, "night_higher_day_proportion")

    # Headline log line (any sedative, all-days denominator).
    for definition in DEFINITIONS:
        r = stats[(stats.scope == "anysed") & (stats.definition == definition)
                  & (stats.denom == "all")].iloc[0]
        logger.info(
            f"  anysed/{definition}/all: {r.n_night_higher:,} / "
            f"{r.n_eligible_days:,} = {100*r.prop:.1f}%"
        )

    fig = _plot(stats)
    save_fig(fig, "night_higher_day_proportion")
    plt.close(fig)


if __name__ == "__main__":
    main()
