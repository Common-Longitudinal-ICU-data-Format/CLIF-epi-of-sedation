"""Cross-site forest plot: night–day diff dose-rate effects.

Stacks each site's `output_to_share/{site}/models/models_coeffs.csv` and
renders a 3×2 figure of per-site ORs (10→90 percentile shift) for the
2 manuscript outcomes × 3 night–day diff predictors × 2 manuscript
linear specs.

Layout (3 rows × 2 cols):
  - Rows: sedative — Δ propofol, Δ fentanyl eq, Δ midazolam eq.
  - Cols: outcome — SBT delivered (multiday), Successful extub.
  - Per-panel y-positions: one per site (top = first alphabetically).
  - Per-site: TWO dots side-by-side at tight ±0.08 jitter.
        - filled circle  → daydose
        - open  circle   → daydose_physio
  - X-axis: log-scaled OR with major ticks at sparse round values
            (0.5/0.6/.../1.0/.../2.0) and minor gridlines every 0.05.
  - Reference dashed vertical line at OR=1.

Site colors via SITE_PALETTE (alphabetical mapping → consistent with
night_day_diff_mean_cross_site.py). Site labels respect ANONYMIZE_SITES
through site_label().

No pooled marker — same deferral convention as
`night_day_diff_mean_cross_site.py`.

Outputs:
  - output_to_agg/forest_night_day_cross_site.csv   (long-format stacked data)
  - output_to_agg/figures/forest_night_day_cross_site.png

Usage:
    uv run python code/agg/forest_night_day_cross_site.py
    ANONYMIZE_SITES=1 uv run python code/agg/forest_night_day_cross_site.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter

from clifpy.utils.logging_config import get_logger
logger = get_logger("epi_sedation.agg.forest_night_day")

sys.path.insert(0, str(Path(__file__).parent))

from _forest_helpers import (  # noqa: E402
    add_or_reference_line,
    apply_or_xaxis,
    stack_per_site,
)
from _shared import (  # noqa: E402
    SITE_PALETTE,
    add_audit_badge,
    add_salient_headline,
    presentation_only_mode,
    save_agg_csv,
    save_agg_fig,
    site_label,
)
# Pull the pool primitives from meta_analysis_cross_site so this script
# can render the Pooled diamond without relying on the meta_pooled.csv
# file existing first (Makefile glob runs scripts alphabetically;
# forest_* lands before meta_analysis_*).
from meta_analysis_cross_site import (  # noqa: E402
    PRESENTATIONS,
    build_pooled_table,
)


# ── Figure-fixed selectors ────────────────────────────────────────────────
# Each tuple: (outcome_key, model_type, display_label). model_type matches
# the meta-analysis pool scope (logit_asym for extub, gee for SBT) so the
# per-site dots and the Pooled diamond reflect the SAME model-type fit.
OUTCOMES: list[tuple[str, str, str]] = [
    ("sbt_done_multiday_next_day", "gee",        "SBT delivered (multiday)"),
    ("success_extub_next_day",     "logit_asym", "Successful extubation"),
]

# Spec → (display label, marker spec). Filled = daydose, hollow = daydose_physio.
SPECS: list[tuple[str, str, dict]] = [
    ("daydose",        "daydose",        {"marker": "o", "fillstyle": "full"}),
    ("daydose_physio", "daydose_physio", {"marker": "o", "fillstyle": "none"}),
]

# 3 sedatives → 3 panel rows. SHORT y-axis label kept as a row identifier
# (e.g. "Δ propofol"); the full predictor description with units lives in
# `ROW_TITLES` and is rendered as a centered row-spanning title above each
# row pair, replacing the prior compressed `units_line` in the salient
# headline.
PREDICTORS: list[tuple[str, str]] = [
    ("prop_dif_mcg_kg_min", "Δ propofol"),
    ("fenteq_dif_mcg_hr",   "Δ fentanyl eq"),
    ("midazeq_dif_mg_hr",   "Δ midazolam eq"),
]

# Per-row presentation titles — one per drug, full predictor description
# with the +Δ increment unit. Rendered via fig.text above each row.
ROW_TITLES: list[str] = [
    "Per +10 mcg/kg/min increase of propofol from day to night shift",
    "Per +25 mcg/hr increase of fentanyl eq from day to night shift",
    "Per +1 mg/hr increase of midazolam eq from day to night shift",
]

# Per-site row spacing inside each panel. 0.6 (instead of the
# matplotlib-default integer step of 1.0) condenses the vertical density
# so the forest plot fits a presentation slide without each row stretching
# out across the panel. Spec-jitter and ylim scale with this constant so
# the relative geometry stays the same.
Y_STEP = 0.6


# ── Forest plot text + line sizes (presentation tuning) ────────────────
# Edit these to scale text and line thickness for the conference-hall
# presentation. Bigger = more legible from the back of a large room.
# These apply to BOTH the regular (per_unit + audit) figures and the
# presentation variant produced by `_render(... show_legend=False, ...)`.
FONT_FOREST_XLABEL     = 16   # "Odds ratio (per fixed clinical unit, log scale)"
FONT_FOREST_XTICK      = 20   # x-tick numbers (0.7, 0.8, 0.9, 1.0, 1.1)
FONT_FOREST_YTICK      = 10   # site labels on y-axis (Site A, MIMIC-IV, ...)
FONT_FOREST_COLTITLE   = 15   # column titles (outcome names)
FONT_FOREST_ROWTITLE   = 13   # row-spanning predictor titles
FONT_FOREST_ROW_YLABEL = 13   # optional row y-axis label ("Δ propofol" etc.)
FONT_FOREST_LEGEND     = 11   # legend (only used when show_legend=True)

# Marker + error-bar geometry. Per-site uses one set; the pooled diamond
# uses another (slightly bigger by convention to emphasize the headline).
LINE_FOREST_SITE_MARKER  = 10    # per-site dot diameter
LINE_FOREST_SITE_MEW     = 2.0   # per-site marker edge width
LINE_FOREST_SITE_ELW     = 2.2   # per-site CI line width
LINE_FOREST_SITE_CAPSIZE = 4     # per-site CI end cap
LINE_FOREST_POOL_MARKER  = 13    # pooled diamond diameter
LINE_FOREST_POOL_MEW     = 2.2   # pooled diamond edge width
LINE_FOREST_POOL_ELW     = 2.4   # pooled CI line width
LINE_FOREST_POOL_CAPSIZE = 5     # pooled CI end cap

# Single-drug split-figure tuning (one figure per predictor row, for
# easy slide insertion). The row title becomes the FIGURE title, so it
# gets its own larger font constant. Figsize is wider/shorter than the
# combined 3-row layout since each split figure is just 1×2.
FONT_FOREST_FIG_TITLE = 20        # row title acting as the new figure title
FOREST_SINGLE_FIGSIZE = (12.0, 4.5)

# ── Stacked 3-panel variant (super simple slide asset) ────────────────
# 3 drug panels stacked vertically (1 column), one outcome only. No
# inter-panel gap (hspace=0), no titles, no y-axis labels, x-ticks on
# bottom panel only. Tuned for conference-hall readability — bigger
# markers and a clearly visible OR=1 reference line.
FOREST_STACKED_FIGSIZE    = (8.0, 10.0)
LINE_STACKED_SITE_MARKER  = 16     # per-site dot diameter
LINE_STACKED_SITE_MEW     = 3.5    # per-site marker edge width
LINE_STACKED_SITE_ELW     = 4.5    # per-site CI line width
LINE_STACKED_SITE_CAPSIZE = 8      # per-site CI end cap
LINE_STACKED_POOL_MARKER  = 20     # pooled diamond diameter
LINE_STACKED_POOL_MEW     = 3.8    # pooled diamond edge width
LINE_STACKED_POOL_ELW     = 5.0    # pooled CI line width
LINE_STACKED_POOL_CAPSIZE = 10     # pooled CI end cap
LINE_STACKED_REFLINE      = 3.5    # OR=1 dashed reference line width
FONT_STACKED_XLABEL       = 18     # bottom-panel x-axis label
FONT_STACKED_XTICK        = 30     # x-tick numbers

# Lookup: predictor key → row-title text (the bold caption above each row
# in the combined view; becomes the figure title in the split view).
_ROW_TITLE_BY_PREDICTOR: dict[str, str] = dict(zip(
    (k for k, _ in PREDICTORS),
    ROW_TITLES,
))

# Per-presentation labels for the headline italic line + x-axis label.
PRES_UNITS_LINE: dict[str, str] = {
    "per_unit": "OR per +10 mcg/kg/min · +25 mcg/hr · +1 mg/hr (prop / fent eq / midaz eq)",
    "p10_p90":  "OR per (10th→90th percentile shift); shift sizes vary by site",
}
PRES_AXIS_LABEL: dict[str, str] = {
    "per_unit": "Odds ratio (per fixed clinical unit, log scale)",
    "p10_p90":  "Odds ratio (10th→90th percentile shift, log scale)",
}
# Tight presentation-specific xlim clamp — the prior universal floor of
# 0.05 let one wide CI balloon the visible range. Manuscript-standard
# ranges per presentation:
PRES_XLIM_BOUNDS: dict[str, tuple[float, float]] = {
    "per_unit": (0.6, 1.6),
    "p10_p90":  (0.4, 2.5),
}


def _filter(df_all: pd.DataFrame) -> pd.DataFrame:
    if df_all.empty:
        return df_all
    # Match (outcome, model_type) pairs since each outcome carries its own
    # preferred model type (sbt_done_multiday → gee; success_extub → logit).
    allowed_om = {(o, mt) for o, mt, _ in OUTCOMES}
    om_pairs = list(zip(df_all["outcome"], df_all["model_type"]))
    keep = df_all[
        pd.Series([p in allowed_om for p in om_pairs], index=df_all.index)
        & df_all["spec"].isin([s for s, *_ in SPECS])
        & df_all["predictor"].isin([p for p, _ in PREDICTORS])
    ].copy()
    return keep


def _render(
    per_site_df: pd.DataFrame,
    pooled_df: pd.DataFrame,
    presentation: str,
    *,
    specs_filter: list[str] | None = None,
    predictors_filter: list[str] | None = None,
    show_legend: bool = True,
    show_row_ylabel: bool = True,
    show_yticklabels: bool = True,
    show_headline: bool = True,
    row_title_as_fig_title: bool = False,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Forest with per-site dots + Pooled diamond row (presentation = per_unit / p10_p90).

    Optional simplifications for the presentation/slide variant:
      `specs_filter`: list of spec keys to keep (default: all SPECS). Pass
        e.g. `["daydose_physio"]` to render only the adjusted spec.
      `show_legend`: when False, the fig-level legend (sites + Pooled +
        spec markers) is omitted. Useful when the per-row tick labels
        already identify the sites and the figure has only one spec.
      `show_row_ylabel`: when False, the per-row left-edge predictor
        labels ("Δ propofol" / "Δ fentanyl eq" / "Δ midazolam eq") are
        skipped. The row-spanning ROW_TITLES above each panel pair still
        identify the predictor, so this just removes the redundant
        rotated y-axis label and frees horizontal margin.
    """
    cols = PRESENTATIONS[presentation]
    sites = sorted(per_site_df["site"].unique().tolist()) if not per_site_df.empty else []
    n_sites = len(sites)
    n_y = n_sites + 1  # +1 for Pooled row at the bottom

    # Restrict to the spec subset requested by the caller (default = all).
    specs_active = [
        (k, lbl, mk) for (k, lbl, mk) in SPECS
        if specs_filter is None or k in specs_filter
    ]

    # Restrict to the predictor subset (default = all 3 drugs).
    predictors_active = [
        (k, lbl) for (k, lbl) in PREDICTORS
        if predictors_filter is None or k in predictors_filter
    ]

    n_rows, n_cols = len(predictors_active), len(OUTCOMES)
    if figsize is None:
        figsize = (10.5, 7.0) if n_rows > 1 else FOREST_SINGLE_FIGSIZE
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=figsize,
        sharex=True, sharey=True,
    )
    axes = np.atleast_2d(axes)

    pres_pool = pooled_df[pooled_df["presentation"] == presentation]

    if presentation == "per_unit":
        # Presentation mode: pin xlim to (0.7, 1.1) — a tight clinically
        # interpretable window centered on OR=1.0. Dense 0.1-step labels
        # (0.7, 0.8, 0.9, 1.0, 1.1) render on every panel. CIs extending
        # past the window are clipped visually but their endpoints are
        # in the CSV for any reviewer who needs exact values.
        xlim = (0.7, 1.1)
    else:
        # Audit mode (p10_p90): keep the data-driven xlim so reviewers
        # see the full CI spread; ranges vary widely across percentile
        # shifts so a fixed window would clip.
        los = np.concatenate([
            per_site_df[cols["or_lo"]].to_numpy(dtype=float),
            pres_pool["pooled_or_lo"].to_numpy(dtype=float),
        ])
        his = np.concatenate([
            per_site_df[cols["or_hi"]].to_numpy(dtype=float),
            pres_pool["pooled_or_hi"].to_numpy(dtype=float),
        ])
        los = los[np.isfinite(los)]
        his = his[np.isfinite(his)]
        if len(los) and len(his):
            lo = float(min(los.min(), 1.0))
            hi = float(max(his.max(), 1.0))
            span = hi - lo
            pad = max(span * 0.08, 0.005)
            floor, ceil = PRES_XLIM_BOUNDS[presentation]
            xlim = (max(lo - pad, floor), min(hi + pad, ceil))
        else:
            xlim = (0.85, 1.05)

    # ±0.08 jitter scaled by Y_STEP so the visual gap between the two
    # spec dots stays proportional to the per-site row spacing. With a
    # single active spec there's nothing to jitter against → zeros.
    spec_jitter = (
        np.linspace(-0.08 * Y_STEP, 0.08 * Y_STEP, len(specs_active))
        if len(specs_active) > 1 else np.zeros(1)
    )

    pooled_y = 0  # bottom of panel
    site_y = {s: (n_sites - i) * Y_STEP for i, s in enumerate(sites)}  # site 0 at top

    for ri, (pred_key, _pred_label) in enumerate(predictors_active):
        for ci, (outcome_key, outcome_mt, outcome_label) in enumerate(OUTCOMES):
            ax = axes[ri, ci]
            add_or_reference_line(ax)

            # Per-site dots (one per site × spec, jittered).
            for si, s in enumerate(sites):
                color = SITE_PALETTE[si % len(SITE_PALETTE)]
                for sj, (spec_key, _spec_label, marker_kw) in enumerate(specs_active):
                    cell = per_site_df[
                        (per_site_df["site"] == s)
                        & (per_site_df["spec"] == spec_key)
                        & (per_site_df["predictor"] == pred_key)
                        & (per_site_df["outcome"] == outcome_key)
                        & (per_site_df["model_type"] == outcome_mt)
                    ]
                    if cell.empty:
                        continue
                    r = cell.iloc[0]
                    _or = r[cols["or"]]
                    _lo = r[cols["or_lo"]]
                    _hi = r[cols["or_hi"]]
                    if not (np.isfinite(_or) and np.isfinite(_lo) and np.isfinite(_hi)):
                        continue
                    fillstyle = marker_kw.get("fillstyle", "full")
                    mfc = color if fillstyle == "full" else "white"
                    y = site_y[s] + spec_jitter[sj]
                    ax.errorbar(
                        _or, y,
                        xerr=[[_or - _lo], [_hi - _or]],
                        fmt=marker_kw.get("marker", "o"),
                        color=color, ecolor=color,
                        markerfacecolor=mfc, markeredgecolor=color,
                        markersize=LINE_FOREST_SITE_MARKER,
                        markeredgewidth=LINE_FOREST_SITE_MEW,
                        capsize=LINE_FOREST_SITE_CAPSIZE,
                        elinewidth=LINE_FOREST_SITE_ELW,
                    )

            # Pooled diamonds (one per spec, jittered) at the bottom row.
            for sj, (spec_key, _spec_label, marker_kw) in enumerate(specs_active):
                pooled_row = pres_pool[
                    (pres_pool["outcome"] == outcome_key)
                    & (pres_pool["model_type"] == outcome_mt)
                    & (pres_pool["spec"] == spec_key)
                    & (pres_pool["predictor"] == pred_key)
                ]
                if pooled_row.empty:
                    continue
                pr = pooled_row.iloc[0]
                p_or = pr["pooled_or"]
                p_lo = pr["pooled_or_lo"]
                p_hi = pr["pooled_or_hi"]
                if not (np.isfinite(p_or) and np.isfinite(p_lo) and np.isfinite(p_hi)):
                    continue
                fillstyle = marker_kw.get("fillstyle", "full")
                mfc = "black" if fillstyle == "full" else "white"
                y = pooled_y + spec_jitter[sj]
                ax.errorbar(
                    p_or, y,
                    xerr=[[p_or - p_lo], [p_hi - p_or]],
                    fmt="D", color="black", ecolor="black",
                    markerfacecolor=mfc, markeredgecolor="black",
                    markersize=LINE_FOREST_POOL_MARKER,
                    markeredgewidth=LINE_FOREST_POOL_MEW,
                    capsize=LINE_FOREST_POOL_CAPSIZE,
                    elinewidth=LINE_FOREST_POOL_ELW,
                )

            ax.set_ylim(-0.6 * Y_STEP, n_sites * Y_STEP + 0.4 * Y_STEP)
            apply_or_xaxis(ax, xlim)

            # Override the helper's sparse major-tick selection with
            # presentation-density labels every 0.1 OR within xlim. The
            # 0.05 minor-grid stays put (set by apply_or_xaxis) so readers
            # still get a finer visual reference between labeled ticks.
            dense_majors = [
                round(v, 2) for v in np.arange(0.5, 2.0 + 0.0001, 0.1)
                if xlim[0] <= v <= xlim[1]
            ]
            if dense_majors:
                ax.xaxis.set_major_locator(FixedLocator(dense_majors))
                ax.xaxis.set_major_formatter(
                    FuncFormatter(lambda v, _pos: f"{v:g}")
                )

            if ri == 0:
                ax.set_title(outcome_label, fontsize=FONT_FOREST_COLTITLE, pad=10)
            if ri == n_rows - 1:
                ax.set_xlabel(PRES_AXIS_LABEL[presentation],
                              fontsize=FONT_FOREST_XLABEL)
            if ci == 0 and show_row_ylabel:
                # Short label (no units) — full predictor description with
                # units lives in the row-spanning title above each row.
                ax.set_ylabel(_pred_label,
                              fontsize=FONT_FOREST_ROW_YLABEL, labelpad=14)
            # Bigger x-tick labels (OR values like 0.7/0.8/0.9/1.0/1.1)
            # — visible from the back of the room.
            ax.tick_params(axis="x", labelsize=FONT_FOREST_XTICK)

    # Y-tick labels: matplotlib y=0 → bottom (Pooled). With Y_STEP
    # condensation the tick positions are 0, Y_STEP, 2*Y_STEP, ...
    # (not consecutive integers); compute them from site_y/pooled_y so
    # the labels line up with the actual rendered dots.
    yticklabels = ["Pooled"] + [site_label(s) for s in reversed(sites)]
    ytick_positions = [pooled_y] + [site_y[s] for s in reversed(sites)]
    if show_yticklabels:
        axes[0, 0].set_yticks(ytick_positions)
        axes[0, 0].set_yticklabels(yticklabels, fontsize=FONT_FOREST_YTICK)
    else:
        # Strip every y-axis tick + label so the slide-copy figure has
        # no leftover y-axis text. Dots stay at their data positions.
        for ax in axes.flat:
            ax.set_yticks([])

    # Force x-tick labels (OR values) to render on every panel. `sharex`
    # hides them on upper rows by default; this override gives readers a
    # tick reference inside each panel without scanning down to the
    # bottom row.
    for ax in axes.flat:
        ax.tick_params(axis="x", labelbottom=True)

    if show_legend:
        # Legend: sites + Pooled marker + spec marker style.
        site_handles = [
            plt.Line2D([0], [0], marker="o", linestyle="",
                       markerfacecolor=SITE_PALETTE[i % len(SITE_PALETTE)],
                       markeredgecolor=SITE_PALETTE[i % len(SITE_PALETTE)],
                       markersize=8, label=site_label(s))
            for i, s in enumerate(sites)
        ]
        pooled_handle = plt.Line2D(
            [0], [0], marker="D", linestyle="",
            markerfacecolor="black", markeredgecolor="black",
            markersize=9, label="Pooled (DL random-effects)",
        )
        spec_handles = []
        for spec_key, spec_label_, marker_kw in specs_active:
            fillstyle = marker_kw.get("fillstyle", "full")
            mfc = "0.4" if fillstyle == "full" else "white"
            spec_handles.append(
                plt.Line2D([0], [0], marker=marker_kw.get("marker", "o"),
                           linestyle="", markerfacecolor=mfc,
                           markeredgecolor="0.4", markersize=8, markeredgewidth=1.2,
                           label=spec_label_)
            )
        # Legend sits above the column titles. The 1.04 bbox lifts it clear
        # of the per-axis `set_title(... pad=10)` so the site swatches and
        # the outcome labels no longer share vertical space.
        fig.legend(
            handles=site_handles + [pooled_handle] + spec_handles,
            loc="upper center", bbox_to_anchor=(0.5, 1.04),
            ncol=len(site_handles) + 1 + len(spec_handles),
            frameon=False, fontsize=FONT_FOREST_LEGEND,
        )

    # Two-tier salient headline. The previous `units_line` (the
    # "OR per +10 mcg/kg/min · +25 mcg/hr · +1 mg/hr" italic string) is
    # now redundant with the per-row predictor titles below, so we drop
    # it here.
    if show_headline:
        n_studies_max = pres_pool["n_studies"].max() if not pres_pool.empty else 0
        n_studies = int(n_studies_max) if pd.notna(n_studies_max) else 0
        spec_list_str = ", ".join(k for k, *_ in specs_active)
        add_salient_headline(
            fig,
            title="Effect of night-vs-day dose-rate difference on next-day liberation",
            subtitle=(
                f"outcomes={{SBT delivered (multiday), Successful extub}} · "
                f"specs={{{spec_list_str}}} · "
                f"presentation={presentation} · k={n_studies} sites"
            ),
            y_title=1.115,
        )

    # Reserve more headroom (top=0.93) when the salient headline is
    # rendered; otherwise let the figure use more of its canvas since
    # the row title alone needs only a thin top strip.
    top_reserve = 0.93 if show_headline else 0.88
    fig.tight_layout(rect=(0, 0, 1, top_reserve))
    # Extra inter-row gap so each panel's bottom x-tick labels (rendered
    # on every panel via `tick_params(labelbottom=True)`) don't collide
    # with the next row's predictor title.
    fig.subplots_adjust(hspace=0.55)

    # Per-row predictor titles — centered across the 2 columns above
    # each row. Row 0 needs extra clearance for the column-title strip
    # ("SBT delivered (multiday)" / "Successful extubation"); other
    # rows have no per-axis titles so the row title hugs the axes top.
    # When `row_title_as_fig_title=True` (split-by-drug presentation
    # figures), the row title is the figure's headline and gets the
    # larger FONT_FOREST_FIG_TITLE.
    title_fontsize = (
        FONT_FOREST_FIG_TITLE if row_title_as_fig_title
        else FONT_FOREST_ROWTITLE
    )
    for i, (pred_key, _label) in enumerate(predictors_active):
        txt = _ROW_TITLE_BY_PREDICTOR.get(pred_key, pred_key)
        y_top = axes[i, 0].get_position().y1
        offset = 0.045 if i == 0 else 0.018
        fig.text(0.5, y_top + offset, txt,
                 ha="center", va="bottom",
                 fontsize=title_fontsize, fontweight="bold",
                 color="#1f1f1f")

    # AUDIT badge for the per-percentile sibling (per-unit is primary).
    if presentation == "p10_p90":
        add_audit_badge(fig, ha="left")

    return fig


def _render_stacked(
    per_site_df: pd.DataFrame,
    pooled_df: pd.DataFrame,
    outcome: str,
    model_type: str,
) -> plt.Figure:
    """3-drug stacked forest plot — super simple slide variant.

    Single outcome, 3 drug panels stacked vertically with NO inter-panel
    space. X-axis ticks only on the bottom panel. No figure/row titles,
    no y-axis ticks or labels, no legend. Thicker OR=1 reference line
    and larger markers than the standard variant for conference-hall
    readability. Tuning lives in the `LINE_STACKED_*` and `FONT_STACKED_*`
    constants near the top of this file.
    """
    cols = PRESENTATIONS["per_unit"]
    sites = sorted(per_site_df["site"].unique().tolist())
    n_sites = len(sites)
    pres_pool = pooled_df[pooled_df["presentation"] == "per_unit"]
    xlim = (0.7, 1.1)  # fixed presentation window (matches `_render`)

    fig, axes = plt.subplots(
        len(PREDICTORS), 1,
        figsize=FOREST_STACKED_FIGSIZE,
        sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.0},  # panels directly connected
    )
    axes = np.atleast_1d(axes)

    # Only the adjusted spec — single hollow circle per site, no jitter
    # needed since there's only one marker per site.
    specs_active = [
        (k, lbl, mk) for (k, lbl, mk) in SPECS if k == "daydose_physio"
    ]

    pooled_y = 0
    site_y = {s: (n_sites - i) * Y_STEP for i, s in enumerate(sites)}

    for ri, (pred_key, _pred_label) in enumerate(PREDICTORS):
        ax = axes[ri]
        # Custom thick reference line at OR=1 — `add_or_reference_line`
        # from `_forest_helpers` draws a thinner default, so we draw our
        # own via axvline with `LINE_STACKED_REFLINE`.
        ax.axvline(
            1.0, color="0.4", linestyle="--",
            linewidth=LINE_STACKED_REFLINE, alpha=0.85, zorder=1,
        )

        # Per-site dots (single spec, no jitter).
        for si, s in enumerate(sites):
            color = SITE_PALETTE[si % len(SITE_PALETTE)]
            for spec_key, _spec_label, marker_kw in specs_active:
                cell = per_site_df[
                    (per_site_df["site"] == s)
                    & (per_site_df["spec"] == spec_key)
                    & (per_site_df["predictor"] == pred_key)
                    & (per_site_df["outcome"] == outcome)
                    & (per_site_df["model_type"] == model_type)
                ]
                if cell.empty:
                    continue
                r = cell.iloc[0]
                _or = r[cols["or"]]
                _lo = r[cols["or_lo"]]
                _hi = r[cols["or_hi"]]
                if not (np.isfinite(_or) and np.isfinite(_lo) and np.isfinite(_hi)):
                    continue
                fillstyle = marker_kw.get("fillstyle", "full")
                mfc = color if fillstyle == "full" else "white"
                ax.errorbar(
                    _or, site_y[s],
                    xerr=[[_or - _lo], [_hi - _or]],
                    fmt=marker_kw.get("marker", "o"),
                    color=color, ecolor=color,
                    markerfacecolor=mfc, markeredgecolor=color,
                    markersize=LINE_STACKED_SITE_MARKER,
                    markeredgewidth=LINE_STACKED_SITE_MEW,
                    capsize=LINE_STACKED_SITE_CAPSIZE,
                    elinewidth=LINE_STACKED_SITE_ELW,
                )

        # Pooled diamond at y=0 (bottom of each panel).
        for spec_key, _spec_label, marker_kw in specs_active:
            pooled_row = pres_pool[
                (pres_pool["outcome"] == outcome)
                & (pres_pool["model_type"] == model_type)
                & (pres_pool["spec"] == spec_key)
                & (pres_pool["predictor"] == pred_key)
            ]
            if pooled_row.empty:
                continue
            pr = pooled_row.iloc[0]
            p_or = pr["pooled_or"]
            p_lo = pr["pooled_or_lo"]
            p_hi = pr["pooled_or_hi"]
            if not (np.isfinite(p_or) and np.isfinite(p_lo) and np.isfinite(p_hi)):
                continue
            fillstyle = marker_kw.get("fillstyle", "full")
            mfc = "black" if fillstyle == "full" else "white"
            ax.errorbar(
                p_or, pooled_y,
                xerr=[[p_or - p_lo], [p_hi - p_or]],
                fmt="D", color="black", ecolor="black",
                markerfacecolor=mfc, markeredgecolor="black",
                markersize=LINE_STACKED_POOL_MARKER,
                markeredgewidth=LINE_STACKED_POOL_MEW,
                capsize=LINE_STACKED_POOL_CAPSIZE,
                elinewidth=LINE_STACKED_POOL_ELW,
            )

        ax.set_ylim(-0.6 * Y_STEP, n_sites * Y_STEP + 0.4 * Y_STEP)
        apply_or_xaxis(ax, xlim)
        # Dense OR ticks at every 0.1 (matches `_render`).
        dense_majors = [
            round(v, 2) for v in np.arange(0.5, 2.0 + 0.0001, 0.1)
            if xlim[0] <= v <= xlim[1]
        ]
        if dense_majors:
            ax.xaxis.set_major_locator(FixedLocator(dense_majors))
            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda v, _pos: f"{v:g}")
            )

        # Strip y-axis ticks entirely.
        ax.set_yticks([])

        # X-tick visibility: only the bottom panel shows tick marks +
        # labels. Upper panels suppress BOTH so they don't intrude into
        # the next panel's plot area (hspace=0 → adjacent panels share
        # an edge).
        if ri < len(PREDICTORS) - 1:
            ax.tick_params(
                axis="x", which="both",
                bottom=False, labelbottom=False,
            )
        else:
            ax.tick_params(axis="x", labelsize=FONT_STACKED_XTICK)
            ax.set_xlabel(
                PRES_AXIS_LABEL["per_unit"],
                fontsize=FONT_STACKED_XLABEL,
            )

    fig.tight_layout()
    # Re-enforce hspace=0 after tight_layout (which would otherwise
    # reintroduce a small inter-axes gap based on label sizes).
    fig.subplots_adjust(hspace=0)
    return fig


def main() -> None:
    df_all = stack_per_site()
    if df_all.empty:
        return

    df_fig = _filter(df_all)
    if df_fig.empty:
        return
    have_specs = set(df_fig["spec"].unique().tolist())
    missing = [s for s, *_ in SPECS if s not in have_specs]
    if missing:
        logger.info(
            f"  WARN: spec(s) {missing} absent from models_coeffs.csv. "
            "Re-run 08_models.py per site to refresh."
        )

    # Compute the cross-site DL pool from per-site coefficients (uses
    # POOL_OUTCOMES / POOL_SPECS / POOL_PREDICTORS module-globals from
    # meta_analysis_cross_site so the pooled rows include all manuscript
    # outcomes; we just look up the ones this figure needs).
    pooled = build_pooled_table(stack_per_site(row_type="exposure"))

    if not presentation_only_mode():
        save_agg_csv(
            df_fig[["site", "outcome", "model_type", "spec", "predictor",
                    "or_per_unit", "or_per_unit_lo", "or_per_unit_hi",
                    "or_p10_p90", "or_p10_p90_lo", "or_p10_p90_hi"]],
            "forest_night_day_cross_site",
            category="models",
        )

        # Two PNGs per figure family — primary (per_unit) + audit (p10_p90).
        # Both keep the full 2-spec rendering with legend and y-row labels
        # (the analyst/reviewer view).
        for presentation, suffix in [("per_unit", ""), ("p10_p90", "_audit")]:
            fig = _render(df_fig, pooled, presentation)
            save_agg_fig(fig, f"forest_night_day_cross_site{suffix}", category="models")
            plt.close(fig)

    # Presentation/slide variant — split into 3 separate single-drug
    # figures for easy copy-paste into slide decks. Each figure has:
    #   - No figure-level title or subtitle (the row title becomes the
    #     figure title)
    #   - No y-axis tick labels (slides can supply a site legend)
    #   - No legend strip
    #   - Only daydose_physio spec (no filled-circle linear variant)
    # Output filenames carry the short drug key so the 3 PNGs sort
    # alphabetically next to each other in the output folder.
    _DRUG_SHORT_BY_PREDICTOR = {
        "prop_dif_mcg_kg_min": "prop",
        "fenteq_dif_mcg_hr":   "fenteq",
        "midazeq_dif_mg_hr":   "midazeq",
    }
    for pred_key, _label in PREDICTORS:
        fig_pres = _render(
            df_fig, pooled, "per_unit",
            specs_filter=["daydose_physio"],
            predictors_filter=[pred_key],
            show_legend=False,
            show_row_ylabel=False,
            show_yticklabels=False,
            show_headline=False,
            row_title_as_fig_title=True,
        )
        drug_short = _DRUG_SHORT_BY_PREDICTOR.get(pred_key, pred_key)
        save_agg_fig(
            fig_pres,
            f"forest_night_day_{drug_short}_cross_site",
            category="models",
        )
        plt.close(fig_pres)

    # Super-simple 3-drug stacked variant — one per outcome. 3 panels
    # stacked vertically with no inter-panel gap, x-ticks only on the
    # bottom panel, no titles or y-labels. Slide-ready as-is.
    for outcome_key, outcome_mt, _label in OUTCOMES:
        fig_stack = _render_stacked(
            df_fig, pooled,
            outcome=outcome_key,
            model_type=outcome_mt,
        )
        outcome_short = "sbt" if "sbt" in outcome_key else "extub"
        save_agg_fig(
            fig_stack,
            f"forest_night_day_stack_{outcome_short}_cross_site",
            category="models",
        )
        plt.close(fig_stack)


if __name__ == "__main__":
    main()
