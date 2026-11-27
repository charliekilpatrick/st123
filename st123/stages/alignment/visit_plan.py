"""
Visit / box planning helpers shared by align and mosaic.

Unifies align's hub L3 box identity with mosaic stamp boxes so final L3
products land under the same ``reference/group_*/ref_*`` directory mosaic
would use (improving MOSAIC skip hits).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def resolve_align_box_id(
    reduction_dir: str | Path,
    group_id: int | str,
    *,
    science_table=None,
    nmax: int = 150,
    existing_box: str | None = None,
    default_box_id: int | str = 0,
) -> int | str:
    """
    Choose the mosaic stamp box id for an align hub L3.

    Preference order:
    1. *existing_box* (CLI ``--existing-box``) when it parses to this group
    2. An already-populated ``reference/group_<G>/ref_*`` directory
    3. Mosaic ``plan_mosaic_boxes`` for *science_table* when available
    4. *default_box_id* (usually ``0``)
    """
    root = Path(reduction_dir).expanduser().resolve()
    gid = str(group_id)

    if existing_box:
        parsed = _parse_existing_box(existing_box, expected_group=gid)
        if parsed is not None:
            return parsed

    ref_root = root / 'reference' / f'group_{gid}'
    if ref_root.is_dir():
        # Prefer ref_0 when present; else the lowest numeric ref_*.
        candidates: list[tuple[int, str]] = []
        for child in sorted(ref_root.iterdir()):
            if not child.is_dir():
                continue
            name = child.name
            if not name.startswith('ref_'):
                continue
            # Skip align scratch leftovers.
            if name.startswith('ref__'):
                continue
            suffix = name[4:]
            try:
                candidates.append((int(suffix), suffix))
            except ValueError:
                candidates.append((10_000, suffix))
        if candidates:
            candidates.sort()
            box = candidates[0][1]
            logger.info(
                'Align box plan: reusing existing stamp group_%s/ref_%s',
                gid,
                box,
            )
            return int(box) if str(box).isdigit() else box

    if science_table is not None:
        try:
            from st123.stages.mosaic.mosaic import plan_mosaic_boxes

            plan = plan_mosaic_boxes(
                root,
                list(science_table['image'])
                if hasattr(science_table, 'colnames') and 'image' in science_table.colnames
                else list(science_table),
                nmax=int(nmax),
                verbose=False,
            )
            boxes = getattr(plan, 'boxes', None) or []
            for box in boxes:
                if str(getattr(box, 'group_id', gid)) != gid:
                    continue
                bid = getattr(box, 'box_id', default_box_id)
                logger.info(
                    'Align box plan: mosaic plan -> group_%s/ref_%s',
                    gid,
                    bid,
                )
                return bid
        except Exception as exc:
            logger.debug('plan_mosaic_boxes unavailable for align box: %s', exc)

    return default_box_id


def _parse_existing_box(
    existing_box: str,
    *,
    expected_group: str | None = None,
) -> int | str | None:
    """Extract ``ref_<id>`` from an ``--existing-box`` string."""
    text = str(existing_box).strip().rstrip('/')
    parts = Path(text).parts
    group_token = None
    ref_token = None
    for part in parts:
        low = part.lower()
        if low.startswith('group_'):
            group_token = part.split('_', 1)[-1]
        if low.startswith('ref_'):
            ref_token = part.split('_', 1)[-1]
    if ref_token is None:
        return None
    if expected_group is not None and group_token is not None:
        if str(group_token) != str(expected_group):
            return None
    return int(ref_token) if str(ref_token).isdigit() else ref_token


def group_reference_catalog_path(
    reduction_dir: str | Path,
    group_id: int | str,
) -> Path:
    """Canonical cumulative hub catalog path (no visit scratch dirs)."""
    root = Path(reduction_dir).expanduser().resolve()
    dest = root / 'catalogs' / f'group_{group_id}_reference_catalog.txt'
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def align_scratch_dir(
    reduction_dir: str | Path,
    group_id: int | str,
    box_id: int | str,
) -> Path:
    """
    Short-lived align scratch under the final box (cleaned after L3).

    Visit-mode no longer writes ``align/group_*/visit_*`` trees; relative JHAT
    products live in ``jhat/`` and final L3 under ``reference/``.
    """
    from st123.stages.mosaic.l3_final import reference_box_dir

    box = reference_box_dir(reduction_dir, group_id, box_id)
    scratch = box / '_align_scratch'
    scratch.mkdir(parents=True, exist_ok=True)
    return scratch
