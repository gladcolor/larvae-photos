"""Audited corrections for mistyped Epicollect5 habitat IDs.

INTERNAL USE ONLY. All rights reserved. Reuse of any kind is not permitted; see
NOTICE.md in this repository.

Epicollect5 does not validate the habitat ID field, so a typo made in the field
reaches every downstream join unchanged. It then fails far from its cause: the
site loses its imagery-detected label on the published page, the reconciliation
assertions in ``daily_update_workflow.ipynb`` fail, and the analysis notebook
raises on an N ID that has no manual image label.

This module is the single source of truth for those corrections. The contact
sheet, the reconciliation notebook and the analysis notebook all import it, so a
correction is written once and cannot drift between them.

Adding an entry
---------------
Only add an ID you have confirmed against the manual image-label layer. The
reconciliation error message names the nearest manual polygon and its distance:
a typo shows a 0 m match to a polygon that already exists, while a genuinely new
site shows hundreds of metres and belongs in the manual layer instead, not here.
Record that evidence in the comment beside the entry.

The correction is applied after ID normalisation (trim, upper-case, ``885.0`` ->
``885``), so keys must already be in that normalised form.
"""
from __future__ import annotations

SITE_ID_CORRECTIONS: dict[str, str] = {
    # Typed with an extra trailing zero on 2026-09-02. The record's coordinate
    # falls inside manual polygon N336 (0 m) and matches the separate N336 survey
    # exactly, same construction pit, same zero larval count, ten minutes apart.
    # Unlike that record it carries all 18 site photos, so correcting the ID keeps
    # the photographs rather than discarding them.
    "N3360": "N336",
}


def apply_site_id_correction(normalized_id: str) -> str:
    """Return the audited ID for ``normalized_id``, or the ID itself if none applies."""
    return SITE_ID_CORRECTIONS.get(normalized_id, normalized_id)
