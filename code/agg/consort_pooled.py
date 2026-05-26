"""Pooled CONSORT across all (non-excluded) sites.

Reads each site's `<SHARE_ROOT>/<site>/models/consort_inclusion.json`
(emitted by `code/01_cohort.py`) and produces a single pooled flowchart:
one row per cohort-definition step with the TOTAL `n_remaining` and
`n_excluded` summed across sites. Per-site breakdowns are intentionally
dropped — this is the presentation/manuscript-facing CONSORT.

Site selection honors `EXCLUDE_SITES` (see `_shared._excluded_sites`),
so a single env var (`EXCLUDE_SITES=ohsu`) removes OHSU from the pool
without code edits.

Output (when `AGG_OUT_SUBDIR=final`):
    output_to_agg/final/consort_pooled.json   — structured payload
    output_to_agg/final/consort_pooled.md     — human-readable rendering

Usage:
    EXCLUDE_SITES=ohsu AGG_OUT_SUBDIR=final \
        uv run python code/agg/consort_pooled.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from clifpy.utils.logging_config import get_logger
logger = get_logger("epi_sedation.agg.consort_pooled")

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from _shared import (  # noqa: E402
    AGG_ROOT,
    SHARE_ROOT,
    ensure_agg_dirs,
    list_sites,
    _output_subdir_override,
)


def _load_site_consort(site: str) -> list[dict]:
    """Return the steps array from <SHARE_ROOT>/<site>/models/consort_inclusion.json."""
    path = SHARE_ROOT / site / "models" / "consort_inclusion.json"
    with open(path) as f:
        payload = json.load(f)
    return payload["steps"]


def _pool_steps(per_site_steps: dict[str, list[dict]]) -> list[dict]:
    """Pool per-site step lists by step number.

    Asserts every site has the same step sequence (same step numbers and
    descriptions in the same order). Sums `n_remaining` directly across
    sites; computes pooled `n_excluded` as `prev_remaining - cur_remaining`
    rather than summing per-site `n_excluded` values, because some sites'
    per-step JSON reports n_excluded against the original cohort (not the
    residual after earlier steps). Specifically the NMB step (step 8)
    double-counts hospitalizations that were already dropped for weight-
    jump in step 7. Using delta-of-remaining guarantees the pooled CONSORT
    is internally consistent: cumulative subtractions match direct sums.

    When per-site `n_excluded` disagrees with the delta, both numbers go
    into the pooled row as `n_excluded` (delta) and `n_excluded_reported`
    (raw sum) so the discrepancy is visible without a separate audit pass.
    """
    sites = sorted(per_site_steps)
    # Validate step alignment using the first site as the reference.
    ref = per_site_steps[sites[0]]
    ref_keys = [(s["step"], s["description"]) for s in ref]
    for site in sites[1:]:
        got_keys = [(s["step"], s["description"]) for s in per_site_steps[site]]
        if got_keys != ref_keys:
            raise RuntimeError(
                f"CONSORT step mismatch between {sites[0]!r} and {site!r}: "
                f"\n  {sites[0]}: {ref_keys}\n  {site}: {got_keys}"
            )

    pooled: list[dict] = []
    prev_pooled_remaining: int | None = None
    for idx, ref_step in enumerate(ref):
        step_num = ref_step["step"]
        pooled_remaining = sum(
            int(per_site_steps[site][idx]["n_remaining"]) for site in sites
        )

        row: dict = {
            "step": step_num,
            "description": ref_step["description"],
            "n_remaining": pooled_remaining,
        }
        if "n_excluded" in ref_step:
            # Delta-of-remaining is the unambiguous "dropped at this step"
            # count; matches the cohort actually retained downstream.
            delta = (prev_pooled_remaining or 0) - pooled_remaining
            reported_sum = sum(
                int(per_site_steps[site][idx].get("n_excluded", 0))
                for site in sites
            )
            row["n_excluded"] = delta
            row["exclusion_reason"] = ref_step["exclusion_reason"]
            if reported_sum != delta:
                # Surface the divergence in the JSON for auditability — not an
                # error since this is a known reporting quirk at the NMB step.
                row["n_excluded_reported_sum"] = reported_sum
                logger.info(
                    f"step {step_num}: per-site n_excluded sum={reported_sum} "
                    f"differs from delta_remaining={delta} (using delta)"
                )
        pooled.append(row)
        prev_pooled_remaining = pooled_remaining

    return pooled


def _render_markdown(pooled: list[dict], sites: list[str]) -> str:
    """Render the pooled steps as a markdown table."""
    lines = [
        "# Pooled CONSORT — sedation epidemiology cohort",
        "",
        f"Sites pooled (n={len(sites)}): {', '.join(sorted(sites))}",
        "",
        "| Step | Description | n remaining | n excluded | Exclusion reason |",
        "|---:|---|---:|---:|---|",
    ]
    for row in pooled:
        n_rem = f"{row['n_remaining']:,}"
        n_exc = f"{row['n_excluded']:,}" if "n_excluded" in row else "—"
        reason = row.get("exclusion_reason", "—")
        lines.append(
            f"| {row['step']} | {row['description']} | {n_rem} | {n_exc} | {reason} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    sites = list_sites()
    if not sites:
        logger.error("No sites discovered under SHARE_ROOT. Nothing to pool.")
        return
    logger.info(f"Pooling CONSORT across {len(sites)} sites: {sites}")

    per_site_steps = {s: _load_site_consort(s) for s in sites}
    pooled = _pool_steps(per_site_steps)

    ensure_agg_dirs()
    override = _output_subdir_override()
    out_dir = AGG_ROOT / override if override else AGG_ROOT / "descriptive"
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "sites_pooled": sorted(sites),
        "n_sites": len(sites),
        "steps": pooled,
    }
    json_path = out_dir / "consort_pooled.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    logger.info(f"Saved {json_path}")

    md_path = out_dir / "consort_pooled.md"
    md_path.write_text(_render_markdown(pooled, sites))
    logger.info(f"Saved {md_path}")

    logger.info(
        f"Starting pooled cohort: {pooled[0]['n_remaining']:,}; "
        f"final pooled cohort: {pooled[-1]['n_remaining']:,}"
    )


if __name__ == "__main__":
    main()
