"""
Alignment utility helpers: visit/box planning, catalogs, Gaia cache, viz.

::

    from st123.stages.alignment.utils import resolve_align_box_id
"""

from __future__ import annotations

from st123.stages.alignment.visit_plan import (
    align_scratch_dir,
    group_reference_catalog_path,
    resolve_align_box_id,
)

__all__ = [
    'align_scratch_dir',
    'group_reference_catalog_path',
    'resolve_align_box_id',
]
