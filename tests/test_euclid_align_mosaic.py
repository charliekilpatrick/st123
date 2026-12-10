"""Unit tests for the thin Euclid align / mosaic library modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from st123.stages.alignment.alignment_graph import AlignmentGraph
from st123.stages.alignment.euclid_align import (
    build_stamp_wcs,
    dq_bad_mask,
    euclid_filter_for_file,
    ext_overlaps_stamp,
    list_sci_extensions,
    parse_sky_coord,
    run_euclid_alignment,
)
from st123.stages.alignment.graph_sync import sync_euclid_alignment_graph
from st123.stages.mosaic.euclid_coadd import run_euclid_mosaic

RA, DEC = 359.4575, -32.591111


def _write_mef(path, *, filt='Y', inst='NISP', crval=(RA, DEC)):
    prim = fits.PrimaryHDU()
    prim.header['TELESCOP'] = 'Euclid'
    prim.header['INSTRUME'] = inst
    prim.header['FILTER'] = filt
    hdus = [prim]
    n = 40
    for suffix in ('SCI', 'RMS', 'DQ'):
        data = np.ones((n, n), dtype=np.float32)
        if suffix == 'DQ':
            data = np.zeros((n, n), dtype=np.uint32)
            data[0, 0] = 1 << 3
        hdu = fits.ImageHDU(data=data, name=f'DET11.{suffix}')
        h = hdu.header
        h['CTYPE1'], h['CTYPE2'] = 'RA---TAN', 'DEC--TAN'
        h['CRVAL1'], h['CRVAL2'] = crval
        h['CRPIX1'] = h['CRPIX2'] = n / 2.0
        h['CDELT1'], h['CDELT2'] = -0.3 / 3600.0, 0.3 / 3600.0
        if suffix == 'DQ':
            h['MSK_FLAG_COSMIC'] = 3
            h['MSK_FLAG_HOT'] = 5
        hdus.append(hdu)
    fits.HDUList(hdus).writeto(path, overwrite=True)


def test_parse_sky_coord_degrees_and_sexagesimal():
    assert parse_sky_coord('10.5', '-3.25') == (10.5, -3.25)
    ra, dec = parse_sky_coord('00:42:00', '+41:00:00')
    assert abs(ra - 10.5) < 1e-6 and abs(dec - 41.0) < 1e-6


def test_stamp_wcs_native_scales():
    vis = build_stamp_wcs(RA, DEC, stamp_arcmin=12, pixel_scale_arcsec=0.101)
    nisp = build_stamp_wcs(RA, DEC, stamp_arcmin=12, pixel_scale_arcsec=0.30)
    assert vis.pixel_shape == (7129, 7129)
    assert nisp.pixel_shape == (2400, 2400)


def test_filter_and_extension_helpers(tmp_path):
    p = tmp_path / 'EUC_NIR_W-CAL-IMAGE_J-1-0_x.fits'
    _write_mef(p, filt='J')
    assert euclid_filter_for_file(p) == 'NIR_J'
    v = tmp_path / 'EUC_VIS_SWL-DET-1.fits'
    _write_mef(v, filt='VIS', inst='VIS')
    assert euclid_filter_for_file(v) == 'VIS'
    with fits.open(p) as hdul:
        assert list_sci_extensions(hdul) == [1]
        stamp = build_stamp_wcs(RA, DEC, stamp_arcmin=12, pixel_scale_arcsec=0.3)
        assert ext_overlaps_stamp(hdul[1].header, stamp) is not None
        mask = dq_bad_mask(hdul, ['DET11.DQ'], (40, 40))
        assert mask is not None and bool(mask[0, 0]) and int(mask.sum()) == 1


def test_sync_euclid_graph_hard_and_soft_edges(tmp_path):
    a = tmp_path / 'a.fits'
    b = tmp_path / 'b.fits'
    _write_mef(a)
    _write_mef(b)
    stats = {
        str(a): {'ok': True, 'sigma_mas': 40.0, 'n_match': 12, 'filter': 'NIR_Y'},
        str(b): {'ok': False, 'reason': 'coarse_matches=0', 'filter': 'NIR_Y'},
    }
    sync_euclid_alignment_graph(tmp_path, jhat_paths=[a, b], stats=stats)
    graph = AlignmentGraph.load_or_create(tmp_path)
    edges = {e.source: e for e in graph.edges.values()}
    assert edges['l2:a'].method == 'euclid_gaia' and edges['l2:a'].locked
    assert edges['l2:b'].method == 'euclid_gaia' and not edges['l2:b'].locked


def test_run_alignment_and_mosaic_dry_run(tmp_path):
    raw = tmp_path / 'reduction' / 'raw_euclid'
    raw.mkdir(parents=True)
    _write_mef(raw / 'EUC_NIR_W-CAL-IMAGE_Y-1-0_x.fits')
    assert run_euclid_alignment(tmp_path, ra=RA, dec=DEC, dry_run=True) == 0
    assert not (tmp_path / 'reduction' / 'jhat_euclid').exists()
    assert run_euclid_mosaic(tmp_path, ra=RA, dec=DEC, dry_run=True) == 0


def test_chunk_euclid_frames_respects_nmax():
    from st123.stages.mosaic.euclid_coadd import chunk_euclid_frames

    paths = [Path(f'f{i}.fits') for i in range(5)]
    chunks = chunk_euclid_frames(paths, nmax=2)
    assert [len(c) for c in chunks] == [2, 2, 1]
    assert chunk_euclid_frames(paths, nmax=20) == [paths]


def test_run_euclid_mosaic_splits_into_ref_n(tmp_path, monkeypatch):
    from st123.stages.mosaic import euclid_coadd as ec

    jhat = tmp_path / 'reduction' / 'jhat_euclid'
    jhat.mkdir(parents=True)
    frames = []
    for i in range(5):
        p = jhat / f'EUC_VIS_SWL-DET-{i:04d}.fits'
        _write_mef(p, filt='VIS', inst='VIS')
        frames.append(p)

    written: list[tuple[int, list[str]]] = []

    def fake_coadd(filt, paths, stamp, out_path, *, ncores):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fits.PrimaryHDU(np.ones((8, 8), dtype=np.float32)).writeto(
            out_path, overwrite=True
        )
        written.append((int(out_path.parent.name.split('_')[1]), [p.name for p in paths]))
        return {
            'frames': [
                {
                    'path': str(p.resolve()),
                    'name': p.name,
                    'filter': 'vis',
                    'instrument': 'vis',
                    'n_sci_ext': 1,
                }
                for p in paths
            ],
            'n_ext': len(paths),
            'wht': str(out_path.with_name('wht_' + out_path.name)),
        }

    monkeypatch.setattr(ec, '_coadd_filter', fake_coadd)
    monkeypatch.setattr(ec, '_run_euclidprocmosaic', lambda *_a, **_k: None)
    assert (
        run_euclid_mosaic(tmp_path, ra=RA, dec=DEC, nmax=2, ncores=1) == 0
    )
    ref_root = tmp_path / 'reduction' / 'reference' / 'group_0'
    assert sorted(p.name for p in ref_root.iterdir()) == [
        'ref_0',
        'ref_1',
        'ref_2',
    ]
    assert [n for n, _ in written] == [0, 1, 2]
    assert [names for _, names in written] == [
        [frames[0].name, frames[1].name],
        [frames[2].name, frames[3].name],
        [frames[4].name],
    ]
    from st123.stages.mosaic.box_ledger import read_box_ledger

    ledger = read_box_ledger(ref_root / 'ref_0')
    assert ledger is not None
    assert ledger['nmax'] == 2
    assert ledger['n_refs'] == 3
    assert len(ledger['dolphot']['frames']) == 2


def test_run_alignment_no_frames(tmp_path):
    (tmp_path / 'reduction').mkdir()
    assert run_euclid_alignment(tmp_path, ra=RA, dec=DEC) == 1
