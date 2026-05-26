"""Internal-only key linking each real site to its anonymized label and color.

When `ANONYMIZE_SITES=1` is set, every cross-site figure renders sites as
"MIMIC-IV" / "Site A" / "Site B" / … with no per-site name displayed. This
script materializes the decoder table so the analyst can map a color or
label back to the underlying institution during internal review.

NOT for distribution: contains real site identities. Keep alongside the
anonymized figures only on local/Box storage.

Output (when `AGG_OUT_SUBDIR=final`):
    output_to_agg/final/site_color_mapping.csv

Columns:
    real_site          — raw directory name (e.g., 'mimic', 'ucmc')
    anonymized_label   — what appears on figures (e.g., 'MIMIC-IV', 'Site D')
    color_hex          — SITE_PALETTE entry assigned to this site

Honors `EXCLUDE_SITES` so OHSU (or any other excluded site) is omitted.

Usage:
    ANONYMIZE_SITES=1 EXCLUDE_SITES=ohsu AGG_OUT_SUBDIR=final \
        uv run python code/agg/site_color_mapping.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from clifpy.utils.logging_config import get_logger
logger = get_logger("epi_sedation.agg.site_color_mapping")

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from _shared import (  # noqa: E402
    list_sites,
    save_agg_csv,
    site_color,
    site_label,
)


def main() -> None:
    sites = list_sites()
    if not sites:
        logger.error("No sites discovered. Nothing to map.")
        return

    rows = [
        {
            "real_site": s,
            "anonymized_label": site_label(s),
            "color_hex": site_color(s),
        }
        for s in sites
    ]
    df = pd.DataFrame(rows)
    # category=descriptive is a no-op when AGG_OUT_SUBDIR is set, which is the
    # normal invocation path; otherwise lands under output_to_agg/descriptive/.
    save_agg_csv(df, "site_color_mapping", category="descriptive")
    logger.info(f"Mapping for {len(rows)} sites:\n{df.to_string(index=False)}")


if __name__ == "__main__":
    main()
