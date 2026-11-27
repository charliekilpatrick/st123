"""Tests for align box planning and HST/MIRI graph sync."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.io import fits

from st123.stages.alignment.graph_sync import (
    sync_hst_alignment_graph,
    sync_reference_alignment_graph,
)
from st123.stages.alignment.visit_plan import (
    group_reference_catalog_path,
    resolve_align_box_id,
)


def _touch_fits(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU(np.zeros((4, 4), dtype=np.float32))
    hdu.header['CRVAL1'] = 1.0
    hdu.header['CRVAL2'] = 2.0
    hdu.writeto(path, overwrite=True)


def test_resolve_align_box_id_reuses_existing_stamp(tmp_path: Path) -> None:
    red = tmp_path / 'reduction'
    box = red / 'reference' / 'group_0' / 'ref_1'
    box.mkdir(parents=True)
    assert resolve_align_box_id(red, 0) == 1


def test_resolve_align_box_id_existing_box_flag(tmp_path: Path) -> None:
    red = tmp_path / 'reduction'
    red.mkdir()
    assert (
        resolve_align_box_id(
            red, 0, existing_box='reference/group_0/ref_3', default_box_id=0
        )
        == 3
    )


def test_group_reference_catalog_path(tmp_path: Path) -> None:
    p = group_reference_catalog_path(tmp_path, 2)
    assert p.name == 'group_2_reference_catalog.txt'
    assert p.parent.name == 'catalogs'


def test_sync_hst_alignment_graph(tmp_path: Path) -> None:
    red = tmp_path / 'reduction'
    jhat = red / 'jhat_hst'
    jhat.mkdir(parents=True)
    a = jhat / 'ieec01_jhat.fits'
    b = jhat / 'ieec02_jhat.fits'
    _touch_fits(a)
    _touch_fits(b)
    g = sync_hst_alignment_graph(red, jhat_paths=[a, b])
    assert len([n for n in g.nodes.values() if n.kind == 'l2']) == 2
    assert (red / 'alignment_graph.json').is_file()


def test_sync_hst_alignment_graph_idempotent_with_abs_ref(tmp_path: Path) -> None:
    """Re-sync must upsert the L3->Gaia edge, not warn/fail on re-runs."""
    red = tmp_path / 'reduction'
    jhat = red / 'jhat_hst'
    ref = red / 'reference' / 'group_0' / 'ref_0'
    jhat.mkdir(parents=True)
    ref.mkdir(parents=True)
    a = jhat / 'ieec01_jhat.fits'
    abs_ref = ref / 'coadd_0_0_acs_f814w_drc.fits'
    _touch_fits(a)
    _touch_fits(abs_ref)
    g1 = sync_hst_alignment_graph(red, jhat_paths=[a], abs_ref=abs_ref)
    g2 = sync_hst_alignment_graph(red, jhat_paths=[a], abs_ref=abs_ref)
    abs_edges = [
        e for e in g2.edges.values() if e.edge_id.startswith('abs:l3:') and e.target == 'gaia'
    ]
    assert len(abs_edges) == 1
    assert len(g2.edges) >= len(g1.edges)


def test_sync_reference_alignment_graph(tmp_path: Path) -> None:
    red = tmp_path / 'reduction'
    jhat = red / 'jhat'
    ref = red / 'reference' / 'group_0' / 'ref_0'
    jhat.mkdir(parents=True)
    ref.mkdir(parents=True)
    jhat_p = jhat / 'jw_miri_jhat.fits'
    coadd = ref / 'coadd_0_0_nircam_f200w_i2d.fits'
    _touch_fits(jhat_p)
    _touch_fits(coadd)
    row = SimpleNamespace(
        jhat_path=str(jhat_p),
        aligned_to=str(coadd),
        dispersion_mas=12.0,
        align_mode='REFERENCE',
        status='SUCCESS',
        filter='F770W',
    )
    g = sync_reference_alignment_graph(red, rows=[row])
    assert any(e.method == 'jhat_ref' for e in g.edges.values())
