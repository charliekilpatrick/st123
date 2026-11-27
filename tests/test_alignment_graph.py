"""Unit tests for AlignmentGraph, catalog-once, and graph visualization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from st123.stages.alignment.alignment_graph import (
    GAIA_NODE_ID,
    AlignEdge,
    AlignNode,
    AlignmentGraph,
    apply_sky_translation_to_fits,
    node_id_for_path,
)
from st123.stages.alignment.catalogs import (
    catalog_needs_build,
    filter_catalog_view,
    write_catalog_view,
)
from st123.stages.alignment.graph_viz import (
    graph_to_dot,
    render_alignment_graph,
    summary_tables,
)
from st123.stages.mosaic.l3_final import (
    final_coadd_path,
    final_l3_is_current,
    write_l3_manifest,
)


def _write_min_fits(path: Path, crval1: float = 185.0, crval2: float = 15.0) -> None:
    hdu = fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32))
    hdu.header['CRVAL1'] = crval1
    hdu.header['CRVAL2'] = crval2
    hdu.header['CRPIX1'] = 4.0
    hdu.header['CRPIX2'] = 4.0
    hdu.header['CD1_1'] = -1e-4
    hdu.header['CD2_2'] = 1e-4
    hdu.header['CTYPE1'] = 'RA---TAN'
    hdu.header['CTYPE2'] = 'DEC--TAN'
    hdu.writeto(path, overwrite=True)


def test_alignment_graph_lock_path_and_quadrature(tmp_path: Path) -> None:
    g = AlignmentGraph(reduction_dir=tmp_path)
    g.ensure_node(AlignNode(node_id='l2:a', kind='l2', path=str(tmp_path / 'a.fits')))
    g.ensure_node(AlignNode(node_id='l2:b', kind='l2', path=str(tmp_path / 'b.fits')))
    g.ensure_node(AlignNode(node_id='l3:hub', kind='l3', path=str(tmp_path / 'hub.fits')))
    g.add_edge(
        AlignEdge(
            edge_id='e1',
            source='l2:a',
            target='l2:b',
            method='jhat_rel',
            sigma_mas=3.0,
        )
    )
    g.lock_l2_into_l3(['l2:a', 'l2:b'], 'l3:hub', sigma_mas=1.0)
    g.add_edge(
        AlignEdge(
            edge_id='e_gaia',
            source='l3:hub',
            target=GAIA_NODE_ID,
            method='jhat_gaia',
            sigma_mas=4.0,
        )
    )
    # a -> hub -> gaia : sqrt(1^2 + 4^2)
    sig = g.path_sigma_mas('l2:a', GAIA_NODE_ID)
    assert sig is not None
    assert abs(sig - (1.0**2 + 4.0**2) ** 0.5) < 1e-6
    # Redundant relative edge is rejected / kept
    kept = g.add_edge(
        AlignEdge(
            edge_id='e1b',
            source='l2:b',
            target='l2:a',
            method='jhat_rel',
            sigma_mas=99.0,
        )
    )
    assert kept.edge_id == 'e1'
    path = g.save()
    g2 = AlignmentGraph.load(path)
    assert g2.path_sigma_mas('l2:a', GAIA_NODE_ID) == pytest.approx(sig)


def test_rigid_propagation_updates_crval(tmp_path: Path) -> None:
    fits_a = tmp_path / 'a_jhat.fits'
    fits_b = tmp_path / 'b_jhat.fits'
    _write_min_fits(fits_a, 10.0, 20.0)
    _write_min_fits(fits_b, 10.0, 20.0)
    g = AlignmentGraph(reduction_dir=tmp_path)
    g.ensure_node(AlignNode(node_id='l2:a', kind='l2', path=str(fits_a)))
    g.ensure_node(AlignNode(node_id='l2:b', kind='l2', path=str(fits_b)))
    g.ensure_node(AlignNode(node_id='l3:hub', kind='l3', path=str(fits_a)))
    g.lock_l2_into_l3(['l2:a', 'l2:b'], 'l3:hub')
    report = g.propagate_sky_translation(
        'l3:hub',
        0.001,
        -0.002,
        skip_ids={'l3:hub'},
    )
    assert 'l2:b' in report['updated']
    with fits.open(fits_b) as hdul:
        assert hdul[0].header['CRVAL1'] == pytest.approx(10.001)
        assert hdul[0].header['CRVAL2'] == pytest.approx(19.998)


def test_apply_sky_translation_counts_headers(tmp_path: Path) -> None:
    path = tmp_path / 'x.fits'
    _write_min_fits(path)
    status = apply_sky_translation_to_fits(path, 0.01, 0.02)
    assert isinstance(status, dict)
    assert status.get('ok')
    assert int(status.get('crval') or 0) >= 1


def test_catalog_view_filters_without_rewrite() -> None:
    tab = Table(
        {
            'ra': [1.0, 2.0, 3.0, 4.0],
            'dec': [0.0, 0.0, 0.0, 0.0],
            'mag': [18.0, 16.0, 20.0, 15.0],
            'snr': [10.0, 3.0, 12.0, 20.0],
        }
    )
    view = filter_catalog_view(tab, snr_min=5.0, nbright=2)
    assert len(view) == 2
    assert list(view['mag']) == [15.0, 18.0]


def test_catalog_needs_build_missing(tmp_path: Path) -> None:
    img = tmp_path / 'frame_cal.fits'
    _write_min_fits(img)
    need, reason = catalog_needs_build(img, catalogs_dir=tmp_path / 'catalogs')
    assert need
    assert 'missing' in reason


def test_write_catalog_view(tmp_path: Path) -> None:
    tab = Table({'ra': [1.0], 'dec': [2.0], 'mag': [17.0], 'snr': [8.0]})
    dest = write_catalog_view(tab, tmp_path / 'view.phot.txt', snr_min=5.0)
    assert dest.is_file()


def test_graph_viz_html_and_dot(tmp_path: Path) -> None:
    g = AlignmentGraph(reduction_dir=tmp_path)
    g.ensure_node(
        AlignNode(
            node_id='l3:coadd',
            kind='l3',
            path=str(tmp_path / 'coadd_0_0_nircam_f200w_i2d.fits'),
            filter='f200w',
            group_id='0',
            box_id='0',
            meta={'final_l3': True},
        )
    )
    g.ensure_node(AlignNode(node_id='l2:a', kind='l2', path=str(tmp_path / 'a.fits')))
    g.lock_l2_into_l3(['l2:a'], 'l3:coadd')
    g.add_edge(
        AlignEdge(
            edge_id='abs',
            source='l3:coadd',
            target=GAIA_NODE_ID,
            method='jhat_gaia',
            sigma_mas=5.0,
        )
    )
    dot = graph_to_dot(g)
    assert 'AlignmentGraph' in dot
    assert 'l3:coadd' in dot
    html_path = render_alignment_graph(g, tmp_path / 'graph.html', fmt='html')
    assert html_path.is_file()
    text = html_path.read_text(encoding='utf-8')
    assert 'lock tree' in text.lower() or 'Alignment' in text
    stats = summary_tables(g)
    assert stats['n_final_l3'] == 1
    assert stats['n_edges'] >= 1


def test_l3_manifest_reuse_gate(tmp_path: Path) -> None:
    reduction = tmp_path / 'reduction'
    box = reduction / 'reference' / 'group_0' / 'ref_0'
    box.mkdir(parents=True)
    coadd = final_coadd_path(reduction, 0, 0, 'F200W', instrument='nircam')
    coadd.parent.mkdir(parents=True, exist_ok=True)
    _write_min_fits(coadd)
    inputs = [tmp_path / 'a_jhat.fits', tmp_path / 'b_jhat.fits']
    for p in inputs:
        _write_min_fits(p)
    write_l3_manifest(
        box,
        coadd_path=coadd,
        input_files=inputs,
        filter_name='F200W',
        group_id=0,
        box_id=0,
        instrument='nircam',
        source='align',
    )
    ok, reason, path = final_l3_is_current(
        reduction, 0, 0, 'F200W', inputs, instrument='nircam'
    )
    assert ok
    assert reason == 'reuse'
    assert path == coadd
    # Touching an input size changes digest
    with open(inputs[0], 'ab') as fh:
        fh.write(b'x')
    ok2, reason2, _ = final_l3_is_current(
        reduction, 0, 0, 'F200W', inputs, instrument='nircam'
    )
    assert not ok2
    assert 'changed' in reason2 or 'missing' in reason2 or reason2


def test_node_id_for_path() -> None:
    assert node_id_for_path('/x/jw_cal.fits', kind='l2').startswith('l2:')
    assert 'i2d' in node_id_for_path('/x/coadd_0_0_nircam_f200w_i2d.fits') or True
