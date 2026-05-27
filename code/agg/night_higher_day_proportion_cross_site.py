"""Cross-site pooled day-level night-higher proportion.

Pools each site's `night_higher_day_proportion.csv` (federation-clean —
per-(scope × definition × denominator) counts of full-24h patient-days that
run higher at night). Master-cohort (fixed-effects) pooling: sum the
night-higher count and the eligible-day count across sites, then Wilson 95%
CI on the summed counts — the same `_pool_proportion` idiom as
`dose_pattern_summary_panels_cross_site.py`.

  definition ∈ {pos, thr}  — pos = night−day diff > 0; thr = markedly (> threshold).
  scope      ∈ {anysed, prop, fenteq, midazeq}.
  denom      ∈ {all, ondrug}.

Outputs:
  - output_to_agg/descriptive/night_higher_day_proportion_cross_site.csv
        Long format `(scope, definition, denom, site_or_pooled, k, n, prop,
        ci_lo, ci_hi)` — one row per site plus a `Pooled` row per cell.
  - output_to_agg/descriptive/night_higher_day_proportion_cross_site.png
        2×2 grid (rows = definition, cols = denominator); x = scope; per-site
        jittered colored markers + bold black master-cohort, Wilson 95% CI.

Color stability via `SITE_PALETTE` (alphabetical `list_sites()`); blinding via
`ANONYMIZE_SITES=1` (`site_label`). NOT DerSimonian–Laird (random-effects stays
deferred).

Usage:
    uv run python code/agg/night_higher_day_proportion_cross_site.py
    ANONYMIZE_SITES=1 uv run python code/agg/night_higher_day_proportion_cross_site.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from clifpy.utils.logging_config import get_logger

logger = get_logger("epi_sedation.agg.night_higher_day_proportion")

sys.path.insert(0, str(Path(__file__).parent))

from _shared import (  # noqa: E402
    SITE_PALETTE,
    add_salient_headline,
    apply_style,
    list_sites,
    load_site_descriptive_csv,
    save_agg_csv,
    save_agg_fig,
    site_label,
    wilson_ci,
)

# Local label maps (mirror code/descriptive/_night_heavy.py) — keeps the agg
# script self-contained and reading only the federation CSV.
SCOPE_ORDER = ("anysed", "prop", "fenteq", "midazeq")
SCOPE_LABELS = {"anysed": "Any sedative", "prop": "Propofol",
                "fenteq": "Fentanyl eq.", "midazeq": "Midazolam eq."}
DEFINITIONS = ("thr", "pos")
DEFINITION_TITLES = {"thr": "Markedly higher at night (> threshold)",
                     "pos": "Higher at night (any positive diff)"}
DENOMS = ("all", "ondrug")
DENOM_TITLES = {"all": "all full-24h days", "ondrug": "on-drug days"}

POOLED_COLOR = "#000000"
POOLED_LABEL = "Master cohort (all sites)"
JITTER = 0.18

CSV_STEM = "night_higher_day_proportion"


def main() -> None:
    apply_style()

    sites = list_sites()
    if not sites:
        logger.info("No sites under output_to_share/. Nothing to pool.")
        return
    logger.info(f"Discovered sites: {sites}")

    per_site: dict[str, pd.DataFrame] = {}
    for s in sites:
        try:
            per_site[s] = load_site_descriptive_csv(s, CSV_STEM)
        except FileNotFoundError:
            logger.info(
                f"  SKIP {s}: {CSV_STEM}.csv not found — "
                f"re-run code/descriptive/night_higher_day_proportion.py."
            )
    if not per_site:
        logger.info("No usable per-site CSVs; nothing to render.")
        return
    valid = list(per_site.keys())

    # ── Pool + long-format CSV ──────────────────────────────────────────
    out_rows: list[dict] = []
    for scope in SCOPE_ORDER:
        for definition in DEFINITIONS:
            for denom in DENOMS:
                k_sum = n_sum = 0
                for s in valid:
                    df = per_site[s]
                    cell = df[(df.scope == scope) & (df.definition == definition)
                              & (df.denom == denom)]
                    if cell.empty:
                        continue
                    k = int(cell["n_night_higher"].iloc[0])
                    n = int(cell["n_eligible_days"].iloc[0])
                    p, lo, hi = wilson_ci(k, n)
                    out_rows.append({
                        "scope": scope, "definition": definition, "denom": denom,
                        "site_or_pooled": site_label(s), "k": k, "n": n,
                        "prop": p, "ci_lo": lo, "ci_hi": hi,
                    })
                    k_sum += k
                    n_sum += n
                p, lo, hi = wilson_ci(k_sum, n_sum)
                out_rows.append({
                    "scope": scope, "definition": definition, "denom": denom,
                    "site_or_pooled": "Pooled", "k": k_sum, "n": n_sum,
                    "prop": p, "ci_lo": lo, "ci_hi": hi,
                })
    out_df = pd.DataFrame(out_rows)
    save_agg_csv(out_df, f"{CSV_STEM}_cross_site", category="descriptive")

    # ── Figure: 2×2 (rows = definition, cols = denom) ───────────────────
    # sharey=False: the on-drug denominator pushes proportions well above the
    # all-days panel (e.g. anysed/pos/ondrug ≈ 0.6), so a shared row y-range
    # would clip the on-drug markers. Each panel autoscales to its own data.
    fig, axes = plt.subplots(len(DEFINITIONS), len(DENOMS),
                             figsize=(13, 9), sharex=True, sharey=False)
    x = np.arange(len(SCOPE_ORDER))
    n_sites = len(valid)
    offsets = (np.arange(n_sites) - (n_sites - 1) / 2.0) * JITTER

    for ri, definition in enumerate(DEFINITIONS):
        for cidx, denom in enumerate(DENOMS):
            ax = axes[ri, cidx]
            # Per-site jittered markers.
            for si, s in enumerate(valid):
                df = per_site[s]
                ys, los, his, xs = [], [], [], []
                for xi, scope in enumerate(SCOPE_ORDER):
                    cell = df[(df.scope == scope) & (df.definition == definition)
                              & (df.denom == denom)]
                    if cell.empty:
                        continue
                    k = int(cell["n_night_higher"].iloc[0])
                    n = int(cell["n_eligible_days"].iloc[0])
                    if n == 0:
                        continue
                    p, lo, hi = wilson_ci(k, n)
                    xs.append(xi + offsets[si]); ys.append(p * 100)
                    los.append(lo * 100); his.append(hi * 100)
                if not xs:
                    continue
                ya, loa, hia = np.array(ys), np.array(los), np.array(his)
                ax.errorbar(xs, ya, yerr=np.vstack([ya - loa, hia - ya]),
                            fmt="o", color=SITE_PALETTE[si % len(SITE_PALETTE)],
                            markersize=5, elinewidth=1.1, capsize=2.5, alpha=0.9,
                            label=site_label(s) if (ri == 0 and cidx == 0) else None)
            # Pooled master-cohort markers (from out_df).
            pooled = out_df[(out_df.definition == definition) & (out_df.denom == denom)
                            & (out_df.site_or_pooled == "Pooled")].set_index("scope")
            pys = [pooled.loc[sc, "prop"] * 100 for sc in SCOPE_ORDER]
            plo = [pooled.loc[sc, "ci_lo"] * 100 for sc in SCOPE_ORDER]
            phi = [pooled.loc[sc, "ci_hi"] * 100 for sc in SCOPE_ORDER]
            pya, ploa, phia = np.array(pys), np.array(plo), np.array(phi)
            ax.errorbar(x, pya, yerr=np.vstack([pya - ploa, phia - pya]),
                        fmt="D", color=POOLED_COLOR, markersize=7, elinewidth=1.6,
                        capsize=3.5, zorder=5,
                        label=POOLED_LABEL if (ri == 0 and cidx == 0) else None)

            ax.set_xticks(x)
            ax.set_xticklabels([SCOPE_LABELS[s] for s in SCOPE_ORDER],
                               rotation=15, ha="right")
            if cidx == 0:
                ax.set_ylabel(f"{DEFINITION_TITLES[definition]}\n% patient-days")
            if ri == 0:
                ax.set_title(f"Denominator: {DENOM_TITLES[denom]}", fontsize=10)
            ax.set_ylim(bottom=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=min(len(handles), 6), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.01))
    add_salient_headline(
        fig,
        title="Higher sedation at night, per full-24h patient-day",
        subtitle=f"Master-cohort + per-site Wilson 95% CI; k={len(valid)} sites",
        y_title=1.02,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save_agg_fig(fig, f"{CSV_STEM}_cross_site", category="descriptive")
    plt.close(fig)


if __name__ == "__main__":
    main()
