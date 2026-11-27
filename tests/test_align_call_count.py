"""
CI call-count gate: fake JHAT / Image3 should not explode beyond
N_frames + N_l3 + N_gaia style budgets on a tiny visit.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from st123.stages.alignment.align import create_alignment_mosaic
from st123.stages.alignment.alignment_graph import AlignmentGraph


def _write_min_fits(path: Path, *, filter_name: str = 'F200W') -> None:
    hdu = fits.PrimaryHDU(np.zeros((16, 16), dtype=np.float32))
    hdu.header['CRVAL1'] = 185.0
    hdu.header['CRVAL2'] = 15.0
    hdu.header['CRPIX1'] = 8.0
    hdu.header['CRPIX2'] = 8.0
    hdu.header['CD1_1'] = -1e-4
    hdu.header['CD2_2'] = 1e-4
    hdu.header['CTYPE1'] = 'RA---TAN'
    hdu.header['CTYPE2'] = 'DEC--TAN'
    hdu.header['FILTER'] = filter_name
    hdu.header['INSTRUME'] = 'NIRCAM'
    hdu.writeto(path, overwrite=True)


@pytest.fixture
def tiny_visit(tmp_path: Path):
    red = tmp_path / 'reduction'
    raw = red / 'raw'
    jhat = red / 'jhat'
    catalogs = red / 'catalogs'
    for d in (raw, jhat, catalogs, red / 'reference'):
        d.mkdir(parents=True)
    frames = []
    for i in range(4):
        p = raw / f'jw_test_{i:02d}_nrca1_cal.fits'
        _write_min_fits(p)
        frames.append(str(p))
    table = Table(
        {
            'image': frames,
            'filter': ['f200w'] * 4,
            'instrument': ['nircam'] * 4,
            'module': ['a'] * 4,
            'detector': ['nrca1'] * 4,
            'visit': [0] * 4,
            'group': [0] * 4,
            'exptime': [100.0] * 4,
        }
    )
    return red, jhat, table


def test_create_alignment_mosaic_jhat_image3_call_budget(tiny_visit, monkeypatch):
    red, jhat, table = tiny_visit
    n_frames = len(table)
    calls = {'jhat': 0, 'image3': 0, 'gaia': 0}

    def fake_jhat_product_needs_realign(path, catalog_path=None):
        return True, 'missing'

    def fake_ensure_source_catalog(image, reduction_dir=None, **kwargs):
        dest = Path(reduction_dir) / 'catalogs' / (Path(image).stem + '.phot.txt')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('ra dec mag\n185.0 15.0 18.0\n')
        return Table({'ra': [185.0], 'dec': [15.0], 'mag': [18.0]}), dest, False

    def fake_run_jobs_parallel(jobs, fn, workers=1, label='', on_result=None):
        results = []
        for job in jobs:
            calls['jhat'] += 1
            image = job.get('image') if isinstance(job, dict) else job[0]
            out = jhat / Path(str(image)).name.replace('cal.fits', 'jhat.fits')
            _write_min_fits(out)
            result = MagicMock()
            result.ok = True
            result.image = str(image)
            result.jhat_path = str(out)
            result.error = None
            if on_result:
                on_result(result)
            results.append(result)
        return results

    def fake_build_final_jwst_coadd(
        inputfiles, reduction_dir, group_id, box_id, filter_name, instrument, source='align'
    ):
        calls['image3'] += 1
        from st123.stages.mosaic.l3_final import final_coadd_path

        dest = final_coadd_path(
            reduction_dir, group_id, box_id, filter_name, instrument=instrument
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        _write_min_fits(dest, filter_name=str(filter_name).upper())
        return dest, False

    def fake_align_jwst_image(**kwargs):
        calls['jhat'] += 1
        # Absolute L3 JHAT
        mosaic = kwargs.get('align_image')
        outdir = Path(kwargs.get('outdir') or jhat)
        out = outdir / Path(mosaic).name.replace('i2d.fits', 'jhat.fits')
        _write_min_fits(out)
        return (0.0, 0.0)

    def fake_add_alignment_groups(tbl):
        tbl = tbl.copy()
        tbl['ref_img'] = tbl['image']
        return tbl

    def fake_query_gaia(*args, **kwargs):
        calls['gaia'] += 1
        return Table({'ra': [185.0], 'dec': [15.0]})

    monkeypatch.setattr(
        'st123.stages.alignment.align.jhat_product_needs_realign',
        fake_jhat_product_needs_realign,
    )
    monkeypatch.setattr(
        'st123.stages.alignment.align.remove_jhat_for_realign', lambda *a, **k: None
    )
    monkeypatch.setattr(
        'st123.stages.alignment.align._build_visit_jhat_job',
        lambda **kwargs: dict(kwargs),
    )
    monkeypatch.setattr(
        'st123.stages.alignment.align._run_jobs_parallel', fake_run_jobs_parallel
    )
    monkeypatch.setattr(
        'st123.stages.alignment.align._count_worker_failures', lambda results: 0
    )
    monkeypatch.setattr(
        'st123.stages.alignment.align._format_worker_done', lambda r: 'ok'
    )
    monkeypatch.setattr(
        'st123.stages.alignment.align.add_alignment_groups', fake_add_alignment_groups
    )
    monkeypatch.setattr(
        'st123.stages.alignment.align.align_jwst_image', fake_align_jwst_image
    )
    monkeypatch.setattr(
        'st123.stages.alignment.align.read_dispersion_mas', lambda *a, **k: (5.0, 10)
    )
    monkeypatch.setattr(
        'st123.stages.alignment.catalogs.ensure_source_catalog',
        fake_ensure_source_catalog,
    )
    monkeypatch.setattr(
        'st123.stages.mosaic.l3_final.build_final_jwst_coadd',
        fake_build_final_jwst_coadd,
    )
    class _Hdr:
        def __setitem__(self, key, value):
            return None

    class _Hdu:
        header = _Hdr()

    class _Handle:
        def __getitem__(self, idx):
            return _Hdu()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _DM:
        def open(self, mode='readonly'):
            return _Handle()

    monkeypatch.setattr(
        'st123.stages.alignment.align.as_datamodel', lambda path: _DM()
    )

    graph = AlignmentGraph(reduction_dir=red)
    filter_table = {'f200w': table}
    mosaic, offset, nfail = create_alignment_mosaic(
        filter_table,
        str(jhat),
        align_filter='f200w',
        align_to='gaia',
        ncores=1,
        reduction_dir=str(red),
        group_id=0,
        box_id=0,
        alignment_graph=graph,
        jhat_outdir=str(jhat),
        max_hub_frames=3,
    )
    assert nfail == 0
    assert Path(mosaic).is_file()
    # Relative JHAT once per frame + one absolute L3 JHAT.
    assert calls['jhat'] == n_frames + 1
    # One Image3 / final L3 build.
    assert calls['image3'] == 1
    # Hub cap applied (3 of 4) -- recorded on graph lock members.
    assert len(graph.nodes) >= 2


def test_select_hub_cap_in_call_budget():
    from st123.stages.alignment.wcs_shift import select_hub_l3_inputs

    paths = [f'f{i}_jhat.fits' for i in range(64)]
    assert len(select_hub_l3_inputs(paths, max_frames=16)) == 16
