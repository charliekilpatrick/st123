"""Unified HST/JWST frame_qa schema, header stamps, and gate thresholds."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from astropy.io import fits

from st123.stages.alignment.frame_qa import (
    FRAME_ABS_TOL_ARCSEC,
    FRAME_CATASTROPHIC_TOL_ARCSEC,
    FRAME_INTERNAL_TOL_ARCSEC,
    FRAME_L3_NO_MATCH_MAX,
    FRAME_L3_SOFT_TOL_ARCSEC,
    FRAME_MIN_MATCH_HEALTHY,
    FRAME_SPARSE_TOL_ARCSEC,
    _safe_int_calibrator,
    abs_ok,
    build_frame_qa,
    coherent_tol_arcsec,
    filter_catastrophic_jhat_frames,
    frame_qa_is_catastrophic,
    internal_ok,
    isolated_unmatched_coadds,
    is_catastrophic_alignment,
    median_healthy_n_calibrators,
    read_frame_qa,
    stamp_quality_headers,
    trusted_abs_residual_arcsec,
    warn_if_frame_qa_soft,
    write_alignment_summary_table,
    write_frame_qa,
)
from st123.stages.alignment.hst_jhat import (
    HST_INTERNAL_ALIGN_MAX_ARCSEC,
    HST_L3_ALIGN_MAX_ARCSEC,
    find_hst_abs_ref_image,
    stamp_hst_jhat_quality,
)


def test_shared_tolerances_match_jwst_class():
    assert FRAME_ABS_TOL_ARCSEC == pytest.approx(0.05)
    assert FRAME_INTERNAL_TOL_ARCSEC == pytest.approx(0.05)
    assert FRAME_SPARSE_TOL_ARCSEC == pytest.approx(0.08)
    assert HST_INTERNAL_ALIGN_MAX_ARCSEC == FRAME_INTERNAL_TOL_ARCSEC
    assert HST_L3_ALIGN_MAX_ARCSEC == FRAME_ABS_TOL_ARCSEC


def test_coherent_tol_healthy_vs_sparse():
    assert coherent_tol_arcsec(FRAME_MIN_MATCH_HEALTHY) == FRAME_INTERNAL_TOL_ARCSEC
    assert coherent_tol_arcsec(FRAME_MIN_MATCH_HEALTHY - 1) == FRAME_SPARSE_TOL_ARCSEC
    assert abs_ok(0.040, n_calibrators=20)
    assert not abs_ok(0.070, n_calibrators=20)
    assert abs_ok(0.070, n_calibrators=5)  # sparse soft gate
    assert not abs_ok(0.090, n_calibrators=5)
    assert internal_ok(0.040, n_match=20)
    assert not internal_ok(0.070, n_match=20)


def test_safe_int_calibrator_rejects_na_strings():
    """Issue #16: failed rows used n_calibrators='NA' and crashed finalize."""
    assert _safe_int_calibrator(None) is None
    assert _safe_int_calibrator('NA') is None
    assert _safe_int_calibrator('na') is None
    assert _safe_int_calibrator('') is None
    assert _safe_int_calibrator(12) == 12
    assert _safe_int_calibrator('18') == 18
    report = build_frame_qa(
        mission='hst',
        residual_mas=40.0,
        n_calibrators='NA',
        frames=[
            {
                'path': 'fail_jhat.fits',
                'status': 'failed',
                'n_calibrators': 'NA',
                'dispersion_mas': 'NA',
            },
            {
                'path': 'ok_jhat.fits',
                'status': 'ok',
                'n_calibrators': 20,
                'dispersion_mas': 40.0,
            },
        ],
    )
    assert report['abs']['n_calibrators'] is None or isinstance(
        report['abs']['n_calibrators'], int
    )
    assert 'ok' in report


def test_frame_qa_schema_roundtrip(tmp_path: Path):
    report = build_frame_qa(
        mission='hst',
        hub_id='coadd_wfc3_f814w_drc.fits',
        align_mode='JHAT',
        abs_ref='/tmp/hub.fits',
        residual_mas=40.0,
        n_calibrators=18,
        abs_method='catalog_residual',
        max_delta_mas=35.0,
        frames=[{'path': 'a_jhat.fits', 'status': 'ok'}],
    )
    assert report['mission'] == 'hst'
    assert report['abs']['residual_mas'] == pytest.approx(40.0)
    assert report['abs']['ok'] is True
    assert report['internal']['ok'] is True
    assert report['ok'] is True
    path = write_frame_qa(tmp_path, report)
    assert path.name == 'frame_qa.json'
    loaded = read_frame_qa(tmp_path)
    assert loaded is not None
    assert loaded['abs']['n_calibrators'] == 18
    assert loaded['tol']['abs_arcsec'] == FRAME_ABS_TOL_ARCSEC


def test_frame_qa_soft_fail_at_70_mas():
    report = build_frame_qa(
        mission='jwst',
        residual_mas=70.0,
        n_calibrators=20,
        max_delta_mas=40.0,
    )
    assert report['abs']['ok'] is False
    assert report['ok'] is False
    assert report['catastrophic']['ok'] is True
    assert report['mosaic_ok'] is False
    assert frame_qa_is_catastrophic(report) is False
    assert warn_if_frame_qa_soft(report) is False


def test_frame_qa_catastrophic_at_250_mas():
    report = build_frame_qa(
        mission='hst',
        residual_mas=316.0,
        n_calibrators=16,
        max_delta_mas=40.0,
        frames=[
            {'path': 'j9np06y0q_jhat.fits', 'n_calibrators': 16, 'dispersion_mas': 316.0},
            {'path': 'jey342bkq_jhat.fits', 'n_calibrators': 470, 'dispersion_mas': 12.0},
        ],
    )
    assert FRAME_CATASTROPHIC_TOL_ARCSEC == pytest.approx(0.5)
    assert is_catastrophic_alignment(0.316, 16, peer_n_calibrators=470)
    assert not is_catastrophic_alignment(0.316, 200, peer_n_calibrators=470)
    assert not is_catastrophic_alignment(0.040, 20, peer_n_calibrators=470)
    assert not is_catastrophic_alignment(0.070, 20, peer_n_calibrators=470)
    assert report['catastrophic']['ok'] is False
    assert report['mosaic_ok'] is False
    assert frame_qa_is_catastrophic(report) is True
    assert warn_if_frame_qa_soft(report) is False


def test_trusted_abs_residual_is_catalog_only():
    """Morphology fields must not override catalog dispersion (rule 9)."""
    t = trusted_abs_residual_arcsec(
        {
            'dispersion_mas': 316.5,
            'n_calibrators': 14,
            'image_peak_arcsec': 0.081,
            'image_residual_arcsec': 0.0,
            'image_xcorr': {'n_inner': 5000},
        }
    )
    assert t['method'] == 'catalog_residual'
    assert t['residual_arcsec'] == pytest.approx(0.3165)
    assert not abs_ok(0.3165, method='catalog_residual')


def test_frame_qa_crowded_catalog_not_catastrophic_when_healthy():
    """~316 mas phot NN with healthy n_cal is soft, not a reject."""
    report = build_frame_qa(
        mission='hst',
        residual_mas=316.5,
        n_calibrators=200,
        abs_method='catalog_residual',
        max_delta_mas=2.8,
        frames=[
            {
                'path': 'j9np06y0q_jhat.fits',
                'n_calibrators': 200,
                'dispersion_mas': 316.5,
            },
            {
                'path': 'jey342bkq_jhat.fits',
                'n_calibrators': 380,
                'dispersion_mas': 25.0,
            },
        ],
    )
    assert report['abs']['method'] == 'catalog_residual'
    assert report['abs']['residual_mas'] == pytest.approx(316.5)
    assert report['abs']['ok'] is False
    assert report['catastrophic']['ok'] is True
    assert report['mosaic_ok'] is False  # abs soft-fail, but not catastrophic
    assert frame_qa_is_catastrophic(report) is False


def test_peer_sparse_false_lock_is_catastrophic():
    # Residual below hard gate but n_cal is a tiny fraction of healthy peers.
    assert is_catastrophic_alignment(0.090, 16, peer_n_calibrators=470)
    assert not is_catastrophic_alignment(0.054, 16, peer_n_calibrators=470)
    # Gaia 2dhist with healthy peak count is a hard veto.
    assert is_catastrophic_alignment(
        0.040,
        400,
        gaia_residual_arcsec=2.48,
        n_gaia=80,
        gaia_method='gaia_2dhist',
    )
    # Crowded gaia_match NN is ignored even with large n.
    assert not is_catastrophic_alignment(
        0.040,
        400,
        gaia_residual_arcsec=2.48,
        n_gaia=80,
        gaia_method='gaia_match',
    )
    assert not is_catastrophic_alignment(
        0.040, 400, gaia_residual_arcsec=2.48, n_gaia=3
    )


def test_unanchored_l3_filters_flags_zero_detectable():
    from st123.stages.alignment.hst_reference import (
        Level3GaiaScore,
        unanchored_l3_filters,
    )

    scores = [
        Level3GaiaScore(Path('a'), 31, 30, 26, 'acs', 'f555w'),
        Level3GaiaScore(Path('b'), 30, 30, 0, 'acs', 'f606w'),
        Level3GaiaScore(Path('c'), 31, 29, 26, 'acs', 'f814w'),
    ]
    assert unanchored_l3_filters(scores) == {'f606w'}


def test_frame_exptime_skips_excessive_downtime(tmp_path: Path):
    from st123.stages.alignment.hst_jhat import _frame_exptime

    dead = tmp_path / 'xxq_jhat.fits'
    live = tmp_path / 'xyq_jhat.fits'
    hdu = fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32))
    hdu.header['EXPTIME'] = 0.0
    hdu.header['EXPFLAG'] = 'EXCESSIVE DOWNTIME'
    hdu.header['EXPSTART'] = 53952.0
    hdu.header['EXPEND'] = 53952.01
    hdu.writeto(dead)
    hdu2 = fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32))
    hdu2.header['EXPTIME'] = 746.0
    hdu2.header['EXPFLAG'] = 'NORMAL'
    hdu2.writeto(live)
    assert _frame_exptime(dead) == 0.0
    assert _frame_exptime(live) == pytest.approx(746.0)


def test_isolated_unmatched_coadds_drops_bad_filter():
    report = {
        'ok': False,
        'pairs': [
            {
                'a': 'coadd_0_0_acs_f606w_drc.fits',
                'b': 'coadd_0_0_acs_f814w_drc.fits',
                'ok': False,
                'n_match': 0,
            },
            {
                'a': 'coadd_0_0_acs_f606w_drc.fits',
                'b': 'coadd_0_0_wfc3_f555w_drc.fits',
                'ok': False,
                'n_match': 1,
            },
            {
                'a': 'coadd_0_0_acs_f814w_drc.fits',
                'b': 'coadd_0_0_wfc3_f555w_drc.fits',
                'ok': True,
                'n_match': 80,
            },
        ],
    }
    isolated = isolated_unmatched_coadds(report)
    assert isolated == ['coadd_0_0_acs_f606w_drc.fits']
    two = {
        'pairs': [
            {
                'a': 'coadd_f606w.fits',
                'b': 'coadd_f814w.fits',
                'ok': False,
                'n_match': 0,
            }
        ]
    }
    assert isolated_unmatched_coadds(two, abs_ref_name='coadd_f814w.fits') == [
        'coadd_f606w.fits'
    ]
    assert FRAME_L3_NO_MATCH_MAX == 1


def test_isolated_unmatched_keeps_uv_image_lock():
    """WFC3 F300X vs F475X n_match=1 galaxy peak at 0\" is aligned, not failed."""
    report = {
        'ok': True,
        'pairs': [
            {
                'a': 'coadd_1_0_wfc3_f300x_drc.fits',
                'b': 'coadd_1_0_wfc3_f475x_drc.fits',
                'ok': True,
                'abs_arcsec': 0.0,
                'n_match': 1,
                'method': 'smooth_peak',
            }
        ],
    }
    assert isolated_unmatched_coadds(report) == []


def test_isolated_unmatched_keeps_sparse_ok_optical_pairs():
    """sn2021abkm F555W / sn2017bzb F450W: ok with 8-11 stars must not isolate."""
    abkm = {
        'pairs': [
            {
                'a': 'coadd_0_0_wfc3_f275w_drc.fits',
                'b': 'coadd_0_0_acs_f814w_drc.fits',
                'ok': True,
                'abs_arcsec': 0.01,
                'n_match': 24,
                'method': '2dhist',
            },
            {
                'a': 'coadd_0_0_wfc3_f275w_drc.fits',
                'b': 'coadd_0_0_acs_f555w_drc.fits',
                'ok': True,
                'abs_arcsec': 0.28,
                'n_match': 9,
                'method': 'sky_match',
            },
            {
                'a': 'coadd_0_0_acs_f814w_drc.fits',
                'b': 'coadd_0_0_acs_f555w_drc.fits',
                'ok': True,
                'abs_arcsec': 0.17,
                'n_match': 9,
                'method': 'sky_match',
            },
        ]
    }
    assert isolated_unmatched_coadds(abkm) == []
    bzb = {
        'pairs': [
            {
                'a': 'coadd_0_0_wfpc2_f814w_drz.fits',
                'b': 'coadd_0_0_wfpc2_f450w_drz.fits',
                'ok': True,
                'abs_arcsec': 0.097,
                'n_match': 11,
                'method': 'dao',
            },
            {
                'a': 'coadd_0_0_wfpc2_f814w_drz.fits',
                'b': 'coadd_0_0_wfpc2_f606w_drz.fits',
                'ok': True,
                'abs_arcsec': 0.018,
                'n_match': 99,
                'method': '2dhist',
            },
            {
                'a': 'coadd_0_0_wfpc2_f450w_drz.fits',
                'b': 'coadd_0_0_wfpc2_f606w_drz.fits',
                'ok': True,
                'abs_arcsec': 0.053,
                'n_match': 8,
                'method': 'sky_match',
            },
        ]
    }
    assert isolated_unmatched_coadds(bzb) == []


def test_isolated_unmatched_keeps_soft_dao_and_image_offset():
    """sn2020zbv: soft dao n=3-5 and 47\" peak are not catastrophic sidelines."""
    report = {
        'pairs': [
            {
                'a': 'coadd_0_0_acs_f814w_drc.fits',
                'b': 'coadd_0_0_acs_f555w_drc.fits',
                'ok': True,
                'abs_arcsec': 0.48,
                'n_match': 82,
                'method': '2dhist',
            },
            {
                'a': 'coadd_0_0_acs_f814w_drc.fits',
                'b': 'coadd_0_0_wfc3_f814w_drc.fits',
                'ok': False,
                'abs_arcsec': 0.0,
                'n_match': 3,
                'method': 'dao',
            },
            {
                'a': 'coadd_0_0_acs_f814w_drc.fits',
                'b': 'coadd_0_0_wfc3_f160w_drz.fits',
                'ok': False,
                'abs_arcsec': 47.14,
                'n_match': 1,
                'method': 'smooth_peak',
                'reason': 'image_offset',
            },
            {
                'a': 'coadd_0_0_acs_f814w_drc.fits',
                'b': 'coadd_0_0_wfc3_f110w_drz.fits',
                'ok': False,
                'abs_arcsec': 0.0,
                'n_match': 0,
                'method': 'dao',
                'reason': 'no_common_sources',
            },
        ]
    }
    isolated = isolated_unmatched_coadds(report)
    assert 'coadd_0_0_acs_f555w_drc.fits' not in isolated
    assert 'coadd_0_0_wfc3_f814w_drc.fits' not in isolated
    assert 'coadd_0_0_wfc3_f160w_drz.fits' not in isolated
    assert isolated == ['coadd_0_0_wfc3_f110w_drz.fits']


def test_filter_catastrophic_jhat_frames(tmp_path: Path):
    good = tmp_path / 'good_jhat.fits'
    bad = tmp_path / 'bad_jhat.fits'
    fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32)).writeto(good)
    fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32)).writeto(bad)
    with fits.open(good, mode='update') as hdul:
        hdul[0].header['JWDISPD'] = 0.012
        hdul[0].header['JWNCAL'] = 460
        hdul.flush()
    with fits.open(bad, mode='update') as hdul:
        hdul[0].header['JWDISPD'] = 0.316
        hdul[0].header['JWNCAL'] = 16
        hdul.flush()
    kept, dropped = filter_catastrophic_jhat_frames([good, bad])
    assert kept == [good.resolve()]
    assert len(dropped) == 1
    assert dropped[0][0] == bad.resolve()
    assert median_healthy_n_calibrators([16, 460, 470]) == 460


def test_catastrophic_tol_and_keep_override(tmp_path: Path):
    bad = tmp_path / 'marginal_jhat.fits'
    fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32)).writeto(bad)
    with fits.open(bad, mode='update') as hdul:
        hdul[0].header['JWDISPD'] = 0.250
        hdul[0].header['JWNCAL'] = 20
        hdul.flush()
    kept, dropped = filter_catastrophic_jhat_frames([bad], tol_arcsec=0.300)
    assert kept == [bad.resolve()]
    assert dropped == []
    kept2, dropped2 = filter_catastrophic_jhat_frames(
        [bad], keep_catastrophic=True
    )
    assert kept2 == [bad.resolve()]
    assert dropped2 == []
    assert is_catastrophic_alignment(0.250, 20, tol_arcsec=0.200)
    assert not is_catastrophic_alignment(0.250, 20, tol_arcsec=0.300)


def test_drop_catastrophic_rescues_least_bad(tmp_path: Path):
    from st123.stages.mosaic.hst_drizzle import _drop_catastrophic_jhat_frames

    a = tmp_path / 'a_jhat.fits'
    b = tmp_path / 'b_jhat.fits'
    fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32)).writeto(a)
    fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32)).writeto(b)
    # Explicit ST123CAT reject with residual under the keep-cap -> rescue.
    with fits.open(a, mode='update') as hdul:
        hdul[0].header['JWDISPD'] = 0.280
        hdul[0].header['JWNCAL'] = 18
        hdul[0].header['ST123CAT'] = True
        hdul.flush()
    with fits.open(b, mode='update') as hdul:
        hdul[0].header['JWDISPD'] = 0.320
        hdul[0].header['JWNCAL'] = 18
        hdul[0].header['ST123CAT'] = True
        hdul.flush()
    kept, rejected = _drop_catastrophic_jhat_frames(
        [a, b], context='unit-test'
    )
    assert len(kept) == 2  # n_frames <= 3 keeps all under keep-cap
    assert any(r.get('catastrophic_kept') for r in rejected)
    # Above the keep cap: no rescue.
    c = tmp_path / 'c_jhat.fits'
    fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32)).writeto(c)
    with fits.open(c, mode='update') as hdul:
        hdul[0].header['JWDISPD'] = 0.900
        hdul[0].header['JWNCAL'] = 18
        hdul[0].header['ST123CAT'] = True
        hdul.flush()
    kept2, rejected2 = _drop_catastrophic_jhat_frames([c], context='unit-test')
    assert kept2 == []
    assert rejected2 and rejected2[0].get('status') == 'failed'


def test_filter_keeps_st123cat_false_despite_crowded_phot(tmp_path: Path):
    """Galaxy-knot phot residual can be >200 mas after a verified image lock."""
    recovered = tmp_path / 'j9np06xyq_jhat.fits'
    fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32)).writeto(recovered)
    with fits.open(recovered, mode='update') as hdul:
        hdul[0].header['JWDISPD'] = 0.315
        hdul[0].header['JWNCAL'] = 24
        hdul[0].header['ST123CAT'] = False
        hdul.flush()
    kept, dropped = filter_catastrophic_jhat_frames([recovered])
    assert kept == [recovered.resolve()]
    assert dropped == []


def test_filter_keeps_crowded_catalog_under_hard_gate(tmp_path: Path):
    """Catalog RMS 350 mas with healthy n_cal is under the 500 mas gate."""
    path = tmp_path / 'u29r5201t_jhat.fits'
    fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32)).writeto(path)
    with fits.open(path, mode='update') as hdul:
        hdul[0].header['JWDISPD'] = 0.350
        hdul[0].header['JWNCAL'] = 25
        hdul.flush()
    kept, dropped = filter_catastrophic_jhat_frames([path])
    assert kept == [path.resolve()]
    assert dropped == []


def test_filter_drops_explicit_st123cat(tmp_path: Path):
    recovered = tmp_path / 'j9np06y0q_jhat.fits'
    fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32)).writeto(recovered)
    with fits.open(recovered, mode='update') as hdul:
        hdul[0].header['JWDISPD'] = 0.316
        hdul[0].header['JWNCAL'] = 200
        hdul[0].header['ST123CAT'] = True
        hdul.flush()
    kept, dropped = filter_catastrophic_jhat_frames([recovered])
    assert kept == []
    assert [p for p, _ in dropped] == [recovered.resolve()]


def test_world_to_pixel_quiet_returns_nan_not_warnings():
    import warnings

    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    from st123.stages.alignment.hst_jhat import world_to_pixel_quiet

    h = fits.Header()
    h['CTYPE1'] = 'RA---TAN'
    h['CTYPE2'] = 'DEC--TAN'
    h['CRPIX1'] = 50.0
    h['CRPIX2'] = 50.0
    h['CRVAL1'] = 150.0
    h['CRVAL2'] = 2.0
    h['CD1_1'] = -1.0e-4
    h['CD1_2'] = 0.0
    h['CD2_1'] = 0.0
    h['CD2_2'] = 1.0e-4
    w = WCS(h)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        x, y = world_to_pixel_quiet(
            w,
            np.array([150.0, 999.0]),
            np.array([2.0, 2.0]),
        )
    assert np.isfinite(x[0]) and np.isfinite(y[0])
    assert not np.isfinite(x[1])
    assert not any('all_world2pix' in str(w.message) for w in caught)


def test_stamp_quality_headers(tmp_path: Path):
    path = tmp_path / 'demo_jhat.fits'
    fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32)).writeto(path)
    stamp_quality_headers(
        path,
        align_mode='JHAT',
        original_ref='/hub.fits',
        aligned_to='/hub.fits',
        abs_mean_arcsec=0.041,
        abs_median_arcsec=0.038,
        abs_std_arcsec=0.012,
        n_calibrators=22,
        internal_max_arcsec=0.033,
        catalog_basename='hub.phot.txt',
        image_peak_arcsec=0.081,
    )
    with fits.open(path) as hdul:
        hdr = hdul[0].header
        assert hdr['ALGNMODE'] == 'JHAT'
        assert hdr['ALGNREF'] == '/hub.fits'
        assert hdr['JWDISPM'] == pytest.approx(0.041)
        assert hdr['JWDISPD'] == pytest.approx(0.038)
        assert hdr['JWDISPS'] == pytest.approx(0.012)
        assert hdr['JWNCAL'] == 22
        assert hdr['ST123INT'] == pytest.approx(0.033)
        assert 'JWCAT' in hdr
        assert hdr['ST123PK'] == pytest.approx(0.081)


def test_write_alignment_summary_table(tmp_path: Path):
    out = write_alignment_summary_table(
        [
            {
                'path': 'a_jhat.fits',
                'filter': 'f814w',
                'status': 'ok',
                'n_calibrators': 20,
                'dispersion_mas': 41.2,
                'internal_max_delta_mas': 30.0,
                'align_mode': 'JHAT',
                'algnref': 'hub.fits',
                'aligned_to': 'hub.fits',
            }
        ],
        tmp_path / 'alignment_summary.txt',
    )
    text = out.read_text()
    assert 'dispersion_mas' in text
    assert '41.200' in text
    assert 'internal_max_delta_mas' in text


def _tiny_jhat(path: Path) -> Path:
    hdu = fits.PrimaryHDU(np.zeros((16, 16), dtype=np.float32))
    hdu.header['INSTRUME'] = 'WFC3'
    hdu.header['FILTER'] = 'F814W'
    hdu.writeto(path)
    return path


def test_stamp_hst_jhat_quality_writes_headers(tmp_path: Path):
    jhat = _tiny_jhat(tmp_path / 'iey902_jhat.fits')
    refcat = tmp_path / 'hub.phot.txt'
    refcat.write_text('ra dec mag\n150.0 2.0 18.0\n')
    residual = {
        'ok': True,
        'n_match': 25,
        'residual_arcsec': 0.042,
        'residual_mean_arcsec': 0.045,
        'residual_std_arcsec': 0.010,
        'abs_arcsec': 0.042,
    }
    with patch(
        'st123.stages.alignment.hst_jhat.measure_hst_narrowband_residual_vs_refcat',
        return_value=residual,
    ):
        report = stamp_hst_jhat_quality(
            jhat,
            refcat=refcat,
            abs_ref='/tmp/hub.fits',
            align_mode='JHAT',
            internal_max_arcsec=0.031,
        )
    assert report['dispersion_mas'] == pytest.approx(42.0)
    assert report['n_calibrators'] == 25
    assert report['ok'] is True
    with fits.open(jhat) as hdul:
        assert hdul[0].header['JWDISPM'] == pytest.approx(0.045)
        assert hdul[0].header['JWNCAL'] == 25
        assert hdul[0].header['ST123INT'] == pytest.approx(0.031)
        assert hdul[0].header['ALGNMODE'] == 'JHAT'


def test_find_hst_abs_ref_prefers_quality_stamped_f814(tmp_path: Path):
    jhat = tmp_path / 'jhat_hst'
    jhat.mkdir()
    ref = tmp_path / 'reference' / 'group_0' / 'ref_sn'
    ref.mkdir(parents=True)
    wfpc2 = ref / 'coadd_0_0_wfpc2_f814w_drz.fits'
    f814 = ref / 'coadd_0_0_wfc3_f814w_drc.fits'
    for p, size in ((wfpc2, 700_000), (f814, 650_000)):
        p.write_bytes(b'\0' * size)
    # Stamp the WFC3 hub with healthy JWDISPM / JWNCAL.
    fits.PrimaryHDU(np.zeros((4, 4), dtype=np.float32)).writeto(f814, overwrite=True)
    with fits.open(f814, mode='update') as hdul:
        hdul[0].header['JWDISPM'] = 0.03
        hdul[0].header['JWNCAL'] = 40
        # Keep file large enough for find_hst_abs_ref_image size gate.
        hdul[0].data = np.zeros((400, 400), dtype=np.float32)
        hdul.flush()
    # Enlarge WFPC2 stub past size gate without quality stamp.
    wfpc2.write_bytes(b'\0' * 700_000)

    chosen = find_hst_abs_ref_image(jhat)
    assert chosen is not None
    assert 'wfc3' in chosen.name.lower()
    assert 'f814' in chosen.name.lower()


def test_finalize_writes_frame_qa(tmp_path: Path):
    from st123.stages.alignment.hst_jhat import finalize_hst_jhat_dir_quality

    jhat_dir = tmp_path / 'jhat_hst'
    jhat_dir.mkdir()
    a = _tiny_jhat(jhat_dir / 'aaa_jhat.fits')
    b = _tiny_jhat(jhat_dir / 'bbb_jhat.fits')
    refcat = jhat_dir / 'hub.phot.txt'
    refcat.write_text('ra dec mag\n150.0 2.0 18.0\n')
    results = [
        {'path': str(a), 'status': 'ok', 'outpath': str(a), 'align_mode': 'JHAT'},
        {'path': str(b), 'status': 'ok', 'outpath': str(b), 'align_mode': 'JHAT'},
    ]
    residual = {
        'ok': True,
        'n_match': 20,
        'residual_arcsec': 0.04,
        'residual_mean_arcsec': 0.041,
        'residual_std_arcsec': 0.01,
        'abs_arcsec': 0.04,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
    }
    with (
        patch(
            'st123.stages.alignment.hst_jhat.validate_hst_group_internal_alignment',
            return_value={'ok': True, 'max_abs_arcsec': 0.03},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_narrowband_residual_vs_refcat',
            return_value=residual,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.polish_hst_jhat_abs_residual',
            return_value={'applied': False, 'ok': True},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_vs_gaia',
            return_value={'ok': False},
        ),
        patch('st123.stages.alignment.hst_jhat.find_hst_l3_refcat', return_value=refcat),
        patch('st123.stages.alignment.hst_jhat.find_hst_abs_ref_image', return_value=None),
        patch('st123.utils.helpers.get_filter', return_value='F814W'),
        patch('st123.utils.helpers.get_instrument', return_value='wfc3_uvis'),
    ):
        qa = finalize_hst_jhat_dir_quality(jhat_dir, results)

    assert (jhat_dir / 'frame_qa.json').is_file()
    assert (jhat_dir / 'alignment_summary.txt').is_file()
    payload = json.loads((jhat_dir / 'frame_qa.json').read_text())
    assert payload['mission'] == 'hst'
    assert payload['internal']['max_delta_mas'] == pytest.approx(30.0)
    assert payload['abs']['residual_mas'] == pytest.approx(40.0)
    assert qa['ok'] is True
    assert qa['mosaic_ok'] is True


def test_finalize_rejects_catastrophic_jhat(tmp_path: Path):
    from st123.stages.alignment.hst_jhat import finalize_hst_jhat_dir_quality

    jhat_dir = tmp_path / 'jhat_hst'
    jhat_dir.mkdir()
    bad = _tiny_jhat(jhat_dir / 'j9np06y0q_jhat.fits')
    good = _tiny_jhat(jhat_dir / 'jey342bkq_jhat.fits')
    refcat = jhat_dir / 'hub.phot.txt'
    refcat.write_text('ra dec mag\n150.0 2.0 18.0\n')
    results = [
        {'path': str(bad), 'status': 'ok', 'outpath': str(bad), 'align_mode': 'JHAT'},
        {'path': str(good), 'status': 'ok', 'outpath': str(good), 'align_mode': 'JHAT'},
    ]

    def _residual(jhat, *args, **kwargs):
        name = Path(jhat).name
        if 'j9np06' in name:
            return {
                'ok': True,
                'n_match': 16,
                'residual_arcsec': 0.316,
                'residual_mean_arcsec': 0.316,
                'residual_std_arcsec': 0.05,
                'abs_arcsec': 0.316,
                'dra_deg': 0.0,
                'ddec_deg': 0.0,
            }
        return {
            'ok': True,
            'n_match': 460,
            'residual_arcsec': 0.012,
            'residual_mean_arcsec': 0.012,
            'residual_std_arcsec': 0.004,
            'abs_arcsec': 0.012,
            'dra_deg': 0.0,
            'ddec_deg': 0.0,
        }

    with (
        patch(
            'st123.stages.alignment.hst_jhat.validate_hst_group_internal_alignment',
            return_value={'ok': True, 'max_abs_arcsec': 0.03},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_narrowband_residual_vs_refcat',
            side_effect=_residual,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.polish_hst_jhat_abs_residual',
            return_value={'applied': False, 'ok': True},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_vs_gaia',
            return_value={'ok': False},
        ),
        patch('st123.stages.alignment.hst_jhat.find_hst_l3_refcat', return_value=refcat),
        patch('st123.stages.alignment.hst_jhat.find_hst_abs_ref_image', return_value=None),
        patch(
            'st123.utils.helpers.get_filter',
            side_effect=lambda p: 'F606W' if 'j9np06' in Path(p).name else 'F555W',
        ),
        patch('st123.utils.helpers.get_instrument', return_value='acs'),
    ):
        qa = finalize_hst_jhat_dir_quality(jhat_dir, results)

    by_path = {Path(r['outpath']).name: r for r in results}
    assert by_path['j9np06y0q_jhat.fits']['status'] == 'failed'
    assert 'catastrophic' in str(by_path['j9np06y0q_jhat.fits']['error'])
    assert by_path['jey342bkq_jhat.fits']['status'] == 'ok'
    assert qa['catastrophic']['ok'] is False
    with fits.open(bad) as hdul:
        assert hdul[0].header['ST123CAT'] is True


def test_histogram_sky_offset_finds_outer_peak():
    from st123.stages.alignment.hst_jhat import histogram_sky_offset

    rng = np.random.default_rng(0)
    n_true = 80
    dra = np.concatenate(
        [np.full(n_true, 2.48) + rng.normal(0, 0.04, n_true), rng.normal(0, 1.5, 40)]
    )
    ddec = np.concatenate(
        [np.full(n_true, -1.40) + rng.normal(0, 0.04, n_true), rng.normal(0, 1.5, 40)]
    )
    st = histogram_sky_offset(
        dra, ddec, max_offset_arcsec=15.0, bin_arcsec=0.1, min_peak=8
    )
    assert st['ok'] is True
    assert st['abs_arcsec'] == pytest.approx(2.85, abs=0.3)
    assert st['peak_count'] >= 20
    assert st['peak_mode'] == 'outer'


def test_sky_offset_all_pairs_recovers_shift_nn_misses():
    """Chance close Gaia neighbours must not hide a coherent 2.5" peak."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    from st123.stages.alignment.hst_jhat import (
        _sky_offset_pairs_arcsec,
        histogram_sky_offset,
    )

    rng = np.random.default_rng(4)
    n = 80
    ra0 = 15.0
    dec0 = 2.0
    dra_true_as = 2.48
    ddec_true_as = -1.40
    ra_img = ra0 + rng.normal(0.0, 8.0 / 3600.0, n)
    dec_img = dec0 + rng.normal(0.0, 8.0 / 3600.0, n)
    cosdec = float(np.cos(np.radians(dec0)))
    ra_true = ra_img - (dra_true_as / 3600.0) / cosdec
    dec_true = dec_img - ddec_true_as / 3600.0
    # Random 0.4\" decoys so NN snaps inward instead of to the true match.
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    ra_decoy = ra_img - (0.40 * np.sin(phi) / 3600.0) / cosdec
    dec_decoy = dec_img - (0.40 * np.cos(phi) / 3600.0)
    c_img = SkyCoord(ra_img * u.deg, dec_img * u.deg)
    c_ref = SkyCoord(
        np.concatenate([ra_true, ra_decoy]) * u.deg,
        np.concatenate([dec_true, dec_decoy]) * u.deg,
    )
    dra_nn, ddec_nn, _ = _sky_offset_pairs_arcsec(
        c_img, c_ref, 15.0, all_pairs=False
    )
    nn = histogram_sky_offset(
        dra_nn, ddec_nn, max_offset_arcsec=15.0, bin_arcsec=0.1, min_peak=8
    )
    dra_all, ddec_all, _ = _sky_offset_pairs_arcsec(
        c_img, c_ref, 15.0, all_pairs=True
    )
    allp = histogram_sky_offset(
        dra_all, ddec_all, max_offset_arcsec=15.0, bin_arcsec=0.1, min_peak=8
    )
    assert allp['ok'] is True
    assert allp['abs_arcsec'] == pytest.approx(2.85, abs=0.3)
    assert allp['peak_mode'] == 'outer'
    assert allp['n_sources'] >= 20
    assert allp['dispersion_arcsec'] < 0.15
    # NN snaps to the 0.4" decoys and never forms the 2.5" peak.
    assert (not nn['ok']) or nn['abs_arcsec'] < 1.0


def test_select_2dhist_keeps_a_tight_solution():
    """A tight peak inside the first radius is not replaced by a wider window."""
    from st123.stages.alignment.hst_jhat import select_2dhist_offset

    rng = np.random.default_rng(1)
    n_true = 40
    dra = np.concatenate(
        [
            np.full(n_true, 1.20) + rng.normal(0, 0.02, n_true),
            rng.uniform(-25, 25, 80),
        ]
    )
    ddec = np.concatenate(
        [
            np.full(n_true, -0.40) + rng.normal(0, 0.02, n_true),
            rng.uniform(-25, 25, 80),
        ]
    )
    idx = np.concatenate([np.arange(n_true), np.arange(80) + 1000])
    st = select_2dhist_offset(
        dra, ddec, start_arcsec=5.0, source_index=idx, min_peak=4
    )
    assert st['ok'] is True
    assert st['abs_arcsec'] == pytest.approx(1.26, abs=0.2)
    assert st['search_radius_arcsec'] == pytest.approx(5.0)
    assert st['n_sources'] >= 30
    assert st['dispersion_arcsec'] < 0.1


def test_select_2dhist_expands_until_the_clump_is_inside():
    """A 7" clump is invisible at 5" and is kept once the radius reaches it."""
    from st123.stages.alignment.hst_jhat import select_2dhist_offset

    rng = np.random.default_rng(2)
    n_true = 30
    dra = np.concatenate(
        [
            np.full(4, 0.80) + rng.normal(0, 0.02, 4),
            np.full(n_true, 6.90) + rng.normal(0, 0.03, n_true),
        ]
    )
    ddec = np.concatenate(
        [
            np.full(4, 0.20) + rng.normal(0, 0.02, 4),
            np.full(n_true, 0.40) + rng.normal(0, 0.03, n_true),
        ]
    )
    idx = np.arange(dra.size)
    st = select_2dhist_offset(
        dra, ddec, start_arcsec=5.0, source_index=idx, min_peak=4
    )
    assert st['ok'] is True
    assert st['abs_arcsec'] == pytest.approx(6.91, abs=0.25)
    assert st['search_radius_arcsec'] >= 10.0
    assert st['n_sources'] >= 20
    assert st['dispersion_arcsec'] < 0.12


def test_fft_xcorr_recovers_pixel_shift():
    from st123.stages.alignment.hst_jhat import _fft_xcorr_shift_pixels

    yy, xx = np.mgrid[0:64, 0:64]
    ref = np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (2 * 4.0**2))
    img = np.exp(-((xx - 28.0) ** 2 + (yy - 35.0) ** 2) / (2 * 4.0**2))
    dy, dx, peak = _fft_xcorr_shift_pixels(ref, img)
    assert peak > 0
    assert dy == -3
    assert dx == 4


def test_quality_is_catastrophic_honors_gaia_2dhist():
    from st123.stages.alignment.hst_jhat import _quality_is_catastrophic

    q = {
        'dispersion_mas': 40.0,
        'n_calibrators': 400,
        'gaia_residual_arcsec': 2.48,
        'n_gaia': 80,
        'gaia_method': 'gaia_2dhist',
        'catastrophic': True,
    }
    assert _quality_is_catastrophic(q, peer_n_calibrators=400)
    q['catastrophic'] = False
    q['abs_method'] = 'visit_sibling'
    assert not _quality_is_catastrophic(q, peer_n_calibrators=400)
    del q['catastrophic']
    del q['abs_method']
    assert _quality_is_catastrophic(q, peer_n_calibrators=400)
    q['gaia_residual_arcsec'] = 0.03
    assert not _quality_is_catastrophic(q, peer_n_calibrators=400)


def test_quality_is_catastrophic_ignores_gaia_match_and_morphology():
    """Crowded gaia_match / galaxy-peak must not drive reject (rule 9)."""
    from st123.stages.alignment.hst_jhat import _quality_is_catastrophic

    q = {
        'dispersion_mas': 316.5,
        'n_calibrators': 200,
        'gaia_residual_arcsec': 8.32,
        'n_gaia': 200,
        'gaia_method': 'gaia_match',
        'image_peak_arcsec': 0.182,
        'image_residual_arcsec': 0.158,
    }
    assert not _quality_is_catastrophic(q, peer_n_calibrators=400)


def test_quality_is_catastrophic_morphology_does_not_clear_flag():
    """Explicit catastrophic stays set; morphology cannot soft-clear (rule 9)."""
    from st123.stages.alignment.hst_jhat import _quality_is_catastrophic

    q = {
        'dispersion_mas': 332.5,
        'n_calibrators': 50,
        'gaia_residual_arcsec': 0.93,
        'n_gaia': 386,
        'gaia_method': 'gaia_match',
        'image_peak_arcsec': 34.1,
        'image_residual_arcsec': 0.050,
        'image_xcorr': {'abs_arcsec': 0.050, 'n_inner': 12000},
        'catastrophic': True,
    }
    assert _quality_is_catastrophic(q, peer_n_calibrators=400)


def test_recover_catastrophic_hst_jhat_applies_gaia_shift(tmp_path: Path):
    from st123.stages.alignment.hst_jhat import recover_catastrophic_hst_jhat

    jhat = _tiny_jhat(tmp_path / 'j9np06xyq_jhat.fits')
    with fits.open(jhat, mode='update') as hdul:
        hdul[0].header['EXPTIME'] = 746.0
        hdul.flush()
    gaia = {
        'ok': True,
        'method': 'gaia_2dhist',
        'abs_arcsec': 2.48,
        'dra_arcsec': 2.04,
        'ddec_arcsec': -1.40,
        'dra_deg': 2.04 / 3600.0,
        'ddec_deg': -1.40 / 3600.0,
        'n_match': 122,
        'peak_count': 80,
        'peak_mode': 'outer',
    }
    with (
        patch(
            'st123.stages.alignment.hst_jhat._frame_exptime', return_value=746.0
        ),
        patch(
            'st123.stages.alignment.hst_jhat.restore_pipeline_relative_wcs_with_common_shift',
            return_value=[{'applied': True}],
        ) as restore,
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_2dhist',
            return_value={'ok': False},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_vs_gaia',
            return_value=gaia,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.refine_hst_narrowband_to_refcat',
            return_value={'ok': True},
        ),
    ):
        report = recover_catastrophic_hst_jhat(
            [jhat], abs_ref=tmp_path / 'missing.fits', refcat=None
        )
    assert report['applied'] is True
    assert report['ok'] is True
    assert report['method'] == 'gaia_2dhist'
    assert report['abs_arcsec'] == pytest.approx(2.48)
    assert restore.call_count == 2
    apply_shift = restore.call_args_list[1]
    assert apply_shift.kwargs['dra_deg'] == pytest.approx(-gaia['dra_deg'])
    assert apply_shift.kwargs['ddec_deg'] == pytest.approx(-gaia['ddec_deg'])


def test_recover_catastrophic_rejects_smooth_without_xcorr(tmp_path: Path):
    """Hub-peak leftover=0 is not enough; full-frame xcorr must agree."""
    from st123.stages.alignment.hst_jhat import recover_catastrophic_hst_jhat

    jhat = _tiny_jhat(tmp_path / 'u3iu0701t_jhat.fits')
    hub = _tiny_jhat(tmp_path / 'coadd_acs_f555w_jhat.fits')
    with fits.open(jhat, mode='update') as hdul:
        hdul[0].header['EXPTIME'] = 1000.0
        hdul.flush()
    gaia_pipe = {
        'ok': True,
        'method': 'gaia_match',
        'abs_arcsec': 5.266,
        'dra_arcsec': 5.0,
        'ddec_arcsec': 1.0,
        'dra_deg': 5.0 / 3600.0,
        'ddec_deg': 1.0 / 3600.0,
        'n_match': 80,
        'peak_count': 80,
    }
    gaia_good = {
        'ok': True,
        'method': 'gaia_2dhist',
        'abs_arcsec': 5.266,
        'dra_arcsec': 5.0,
        'ddec_arcsec': 1.0,
        'dra_deg': 5.0 / 3600.0,
        'ddec_deg': 1.0 / 3600.0,
        'n_match': 80,
        'peak_count': 80,
        'peak_mode': 'outer',
    }
    fake_peak = {'ra': 150.0, 'dec': -10.0, 'sci_ext': 1}
    fake_hub_peaks = [
        {'ra': 150.012, 'dec': -9.988, 'sci_ext': 1},  # ~45" away
    ]
    smooth_cand = {
        'ok': True,
        'method': 'smooth_peak',
        'abs_arcsec': 45.922,
        'dra_arcsec': -16.987,
        'ddec_arcsec': -42.664,
        'dra_deg': -16.987 / 3600.0,
        'ddec_deg': -42.664 / 3600.0,
        'sci_ext': 1,
    }
    gaia_calls = {'n': 0}

    def _gaia(*_a, **_k):
        gaia_calls['n'] += 1
        # First call: pipeline residual; later: post-shift / fallback.
        if gaia_calls['n'] == 1:
            return dict(gaia_pipe)
        return dict(gaia_good)

    with (
        patch(
            'st123.stages.alignment.hst_jhat._frame_exptime', return_value=1000.0
        ),
        patch(
            'st123.stages.alignment.hst_jhat.restore_pipeline_relative_wcs_with_common_shift',
            return_value=[{'applied': True}],
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_image_xcorr',
            return_value={
                'ok': True,
                'abs_arcsec': 34.0,
                'dra_arcsec': 34.0,
                'ddec_arcsec': 0.0,
                'dra_deg': 34.0 / 3600.0,
                'ddec_deg': 0.0,
                'n_inner': 500,
                'candidates': [],
            },
        ),
        patch(
            'st123.stages.alignment.hst_jhat._smoothed_sci_peak_sky',
            return_value=fake_peak,
        ),
        patch(
            'st123.stages.alignment.hst_jhat._smoothed_sci_peaks_sky',
            return_value=fake_hub_peaks,
        ),
        patch(
            'st123.stages.alignment.hst_jhat._sky_offset_between_peaks',
            side_effect=[
                dict(smooth_cand),  # cand measure
                {  # leftover vs chosen peak -- tautological 0
                    'ok': True,
                    'abs_arcsec': 0.0,
                    'dra_arcsec': 0.0,
                    'ddec_arcsec': 0.0,
                    'dra_deg': 0.0,
                    'ddec_deg': 0.0,
                },
            ],
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_vs_gaia',
            side_effect=_gaia,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_2dhist',
            return_value={'ok': False},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.refine_hst_narrowband_to_refcat',
            return_value={'ok': True},
        ),
        patch(
            'st123.utils.helpers.get_filter',
            return_value='F606W',
        ),
    ):
        report = recover_catastrophic_hst_jhat(
            [jhat], abs_ref=hub, refcat=None
        )
    # Must not accept the 46" smooth_peak; fall through to Gaia.
    assert report.get('method') != 'smooth_peak'
    assert report['applied'] is True
    assert report['method'] in ('gaia_2dhist', 'gaia_match')
    assert report['abs_arcsec'] == pytest.approx(5.266)


def test_recover_catastrophic_skips_smooth_for_narrowband(tmp_path: Path):
    from st123.stages.alignment.hst_jhat import recover_catastrophic_hst_jhat

    jhat = _tiny_jhat(tmp_path / 'u3iu0701t_jhat.fits')
    hub = _tiny_jhat(tmp_path / 'hub_jhat.fits')
    with fits.open(jhat, mode='update') as hdul:
        hdul[0].header['EXPTIME'] = 1000.0
        hdul.flush()
    gaia = {
        'ok': True,
        'method': 'gaia_2dhist',
        'abs_arcsec': 1.5,
        'dra_arcsec': 1.5,
        'ddec_arcsec': 0.0,
        'dra_deg': 1.5 / 3600.0,
        'ddec_deg': 0.0,
        'n_match': 40,
        'peak_count': 40,
        'peak_mode': 'outer',
    }
    with (
        patch(
            'st123.stages.alignment.hst_jhat._frame_exptime', return_value=1000.0
        ),
        patch(
            'st123.stages.alignment.hst_jhat.restore_pipeline_relative_wcs_with_common_shift',
            return_value=[{'applied': True}],
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_image_xcorr',
            return_value={'ok': False, 'candidates': []},
        ),
        patch(
            'st123.stages.alignment.hst_jhat._smoothed_sci_peak_sky',
        ) as peak_fn,
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_vs_gaia',
            return_value=gaia,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_2dhist',
            return_value={'ok': False},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.refine_hst_narrowband_to_refcat',
            return_value={'ok': True},
        ),
        patch('st123.utils.helpers.get_filter', return_value='F658N'),
    ):
        report = recover_catastrophic_hst_jhat(
            [jhat], abs_ref=hub, refcat=None
        )
    assert peak_fn.call_count == 0
    assert report['method'] in ('gaia_2dhist', 'gaia_match')
    assert report['applied'] is True


def _gaia_shift(abs_as: float, method: str = 'gaia_2dhist') -> dict:
    return {
        'ok': True,
        'method': method,
        'abs_arcsec': abs_as,
        'dra_arcsec': abs_as,
        'ddec_arcsec': 0.0,
        'dra_deg': abs_as / 3600.0,
        'ddec_deg': 0.0,
        'n_match': 40,
        'peak_count': 40,
        'peak_mode': 'outer',
    }


def _xcorr_cand(abs_as: float, *, n_inner: int = 4000, sci_ext: int = 2) -> dict:
    return {
        'ok': True,
        'method': 'image_xcorr',
        'abs_arcsec': abs_as,
        'dra_arcsec': -abs_as,
        'ddec_arcsec': 0.0,
        'dra_deg': -abs_as / 3600.0,
        'ddec_deg': 0.0,
        'n_inner': n_inner,
        'peak_count': n_inner,
        'corr': float(n_inner),
        'sci_ext': sci_ext,
        'dx': -1000,
        'dy': 0,
    }


def test_xcorr_chip_residual_uses_the_worst_chip():
    """The smallest chip shift is not confirmation.

    The 48 arcsec peak on one WFPC2 chip left the other chips tens of
    arcsec off.
    """
    from st123.stages.alignment.hst_jhat import _xcorr_chip_residual

    leftover, n_inner = _xcorr_chip_residual({
        'ok': True,
        'abs_arcsec': 0.0,
        'n_inner': 4000,
        'candidates': [
            {'ok': True, 'abs_arcsec': 0.05, 'n_inner': 4000},
            {'ok': True, 'abs_arcsec': 46.8, 'n_inner': 4000},
        ],
    })
    assert leftover == pytest.approx(46.8)
    assert n_inner == 4000


def test_recover_rejects_one_chip_sidelobe_for_common_shift(tmp_path: Path):
    """A 48\" one-chip peak is not applied when another chip still wants ~40\"."""
    from st123.stages.alignment.hst_jhat import recover_catastrophic_hst_jhat

    jhat = _tiny_jhat(tmp_path / 'u6eai103m_jhat.fits')
    hub = _tiny_jhat(tmp_path / 'coadd_wfpc2_f814w_drz.fits')
    calls = {'xc': 0, 'gaia': 0}

    def _xc(*_a, **_k):
        calls['xc'] += 1
        if calls['xc'] == 1:
            big = _xcorr_cand(48.0, sci_ext=2)
            small = _xcorr_cand(2.0, sci_ext=3)
            return {'ok': True, 'candidates': [big, small], **small}
        if calls['xc'] == 2:
            return {
                'ok': True,
                'abs_arcsec': 0.1,
                'n_inner': 4000,
                'candidates': [
                    {'ok': True, 'abs_arcsec': 0.1, 'n_inner': 4000},
                    {'ok': True, 'abs_arcsec': 40.0, 'n_inner': 4000},
                ],
            }
        return {
            'ok': True,
            'abs_arcsec': 0.2,
            'n_inner': 4000,
            'candidates': [
                {'ok': True, 'abs_arcsec': 0.2, 'n_inner': 4000},
                {'ok': True, 'abs_arcsec': 0.3, 'n_inner': 4000},
            ],
        }

    def _gaia(*_a, **_k):
        calls['gaia'] += 1
        if calls['gaia'] == 1:
            return _gaia_shift(2.0)
        return _gaia_shift(0.3)

    with (
        patch(
            'st123.stages.alignment.hst_jhat._frame_exptime', return_value=160.0
        ),
        patch(
            'st123.stages.alignment.hst_jhat.restore_pipeline_relative_wcs_with_common_shift',
            return_value=[{'applied': True}],
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_image_xcorr',
            side_effect=_xc,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_vs_gaia',
            side_effect=_gaia,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_2dhist',
            return_value={'ok': False},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.refine_hst_narrowband_to_refcat',
            return_value={'ok': True},
        ),
        patch('st123.utils.helpers.get_filter', return_value='F606W'),
    ):
        report = recover_catastrophic_hst_jhat(
            [jhat], abs_ref=hub, refcat=None
        )
    assert report['applied'] is True
    assert report['method'] == 'image_xcorr'
    assert report['abs_arcsec'] == pytest.approx(2.0)


def test_recover_rejects_48_arcsec_without_gaia_or_sibling(tmp_path: Path):
    """NN Gaia at 0.95\" plus a healthy ~2\" sibling must not keep a 48\" xcorr."""
    from st123.stages.alignment.hst_jhat import recover_catastrophic_hst_jhat

    jhat = _tiny_jhat(tmp_path / 'u6eai103m_jhat.fits')
    sibling = _tiny_jhat(tmp_path / 'u6eai105m_jhat.fits')
    hub = _tiny_jhat(tmp_path / 'coadd_wfpc2_f814w_drz.fits')
    for path, root in ((jhat, 'u6eai103m'), (sibling, 'u6eai105m')):
        with fits.open(path, mode='update') as hdul:
            hdul[0].header['ROOTNAME'] = root
            hdul.flush()
    calls = {'xc': 0, 'gaia': 0}
    cand = _xcorr_cand(48.0)

    def _xc(*_a, **_k):
        calls['xc'] += 1
        if calls['xc'] == 1:
            return {'ok': True, 'candidates': [dict(cand)], **cand}
        return {
            'ok': True,
            'abs_arcsec': 0.0,
            'n_inner': 5000,
            'candidates': [{'ok': True, 'abs_arcsec': 0.0, 'n_inner': 5000}],
        }

    def _gaia(*_a, **_k):
        calls['gaia'] += 1
        if calls['gaia'] == 1:
            return _gaia_shift(2.0)
        if calls['gaia'] < 4:
            return _gaia_shift(0.95, method='gaia_match')
        return _gaia_shift(1.9)

    with (
        patch(
            'st123.stages.alignment.hst_jhat._frame_exptime', return_value=160.0
        ),
        patch(
            'st123.stages.alignment.hst_jhat.restore_pipeline_relative_wcs_with_common_shift',
            return_value=[{'applied': True}],
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_image_xcorr',
            side_effect=_xc,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_vs_gaia',
            side_effect=_gaia,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_2dhist',
            return_value={'ok': False},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.refine_hst_narrowband_to_refcat',
            return_value={'ok': True},
        ),
        patch(
            'st123.stages.alignment.hst_jhat._raw_sibling_for_jhat',
            return_value=sibling,
        ),
        patch(
            'st123.stages.alignment.hst_jhat._jhat_minus_raw_sky_shift',
            return_value=(2.0 / 3600.0, 0.0),
        ),
        patch('st123.utils.helpers.get_filter', return_value='F606W'),
    ):
        report = recover_catastrophic_hst_jhat(
            [jhat], abs_ref=hub, refcat=None, healthy=[sibling]
        )
    assert report['method'] != 'image_xcorr'
    assert report['applied'] is True
    assert report['abs_arcsec'] == pytest.approx(1.9)


def test_large_xcorr_kept_when_chips_and_gaia_agree(tmp_path: Path):
    """A real tens-of-arcsec translation still applies when every check agrees."""
    from st123.stages.alignment.hst_jhat import recover_catastrophic_hst_jhat

    jhat = _tiny_jhat(tmp_path / 'u3iu0701t_jhat.fits')
    hub = _tiny_jhat(tmp_path / 'coadd_acs_f814w_drc.fits')
    calls = {'xc': 0, 'gaia': 0}
    cand = _xcorr_cand(25.0, sci_ext=1)

    def _xc(*_a, **_k):
        calls['xc'] += 1
        if calls['xc'] == 1:
            return {'ok': True, 'candidates': [dict(cand)], **cand}
        return {
            'ok': True,
            'abs_arcsec': 0.2,
            'n_inner': 8000,
            'candidates': [
                {'ok': True, 'abs_arcsec': 0.2, 'n_inner': 8000},
                {'ok': True, 'abs_arcsec': 0.3, 'n_inner': 8000},
            ],
        }

    def _gaia(*_a, **_k):
        calls['gaia'] += 1
        if calls['gaia'] == 1:
            return _gaia_shift(25.0)
        return _gaia_shift(0.4)

    with (
        patch(
            'st123.stages.alignment.hst_jhat._frame_exptime', return_value=500.0
        ),
        patch(
            'st123.stages.alignment.hst_jhat.restore_pipeline_relative_wcs_with_common_shift',
            return_value=[{'applied': True}],
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_image_xcorr',
            side_effect=_xc,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_vs_gaia',
            side_effect=_gaia,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_2dhist',
            return_value={'ok': False},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.refine_hst_narrowband_to_refcat',
            return_value={'ok': True},
        ),
        patch('st123.utils.helpers.get_filter', return_value='F606W'),
    ):
        report = recover_catastrophic_hst_jhat(
            [jhat], abs_ref=hub, refcat=None
        )
    assert report['applied'] is True
    assert report['method'] == 'image_xcorr'
    assert report['abs_arcsec'] == pytest.approx(25.0)


def test_frames_off_visit_sibling_flags_47_arcsec_split(tmp_path: Path):
    from st123.stages.alignment.hst_jhat import frames_off_visit_sibling

    bad = _tiny_jhat(tmp_path / 'u6eai103m_jhat.fits')
    good = _tiny_jhat(tmp_path / 'u6eai105m_jhat.fits')
    for path, root in ((bad, 'u6eai103m'), (good, 'u6eai105m')):
        with fits.open(path, mode='update') as hdul:
            hdul[0].header['ROOTNAME'] = root
            hdul.flush()
    shifts = {
        bad.name: (46.8 / 3600.0, 0.0),
        good.name: (2.0 / 3600.0, 0.0),
    }

    def _raw(path):
        return Path(path)

    def _shift(jhat_path, _raw_path):
        return shifts[Path(jhat_path).name]

    results = [
        {'status': 'ok', 'outpath': str(bad), 'align_mode': 'VISIT_ABS'},
        {'status': 'ok', 'outpath': str(good), 'align_mode': 'JHAT'},
    ]
    with (
        patch(
            'st123.stages.alignment.hst_jhat._raw_sibling_for_jhat',
            side_effect=_raw,
        ),
        patch(
            'st123.stages.alignment.hst_jhat._jhat_minus_raw_sky_shift',
            side_effect=_shift,
        ),
        patch(
            'st123.stages.alignment.hst_jhat._jhat_is_uv_sparse',
            return_value=False,
        ),
    ):
        outliers, donors = frames_off_visit_sibling(results)
    assert [p.name for p in outliers] == ['u6eai103m_jhat.fits']
    assert [p.name for p in donors] == ['u6eai105m_jhat.fits']


def test_finalize_recovers_catastrophic_before_reject(tmp_path: Path):
    from st123.stages.alignment.hst_jhat import finalize_hst_jhat_dir_quality

    jhat_dir = tmp_path / 'jhat_hst'
    jhat_dir.mkdir()
    bad = _tiny_jhat(jhat_dir / 'j9np06y0q_jhat.fits')
    good = _tiny_jhat(jhat_dir / 'jey342bkq_jhat.fits')
    refcat = jhat_dir / 'hub.phot.txt'
    refcat.write_text('ra dec mag\n150.0 2.0 18.0\n')
    results = [
        {'path': str(bad), 'status': 'ok', 'outpath': str(bad), 'align_mode': 'JHAT'},
        {'path': str(good), 'status': 'ok', 'outpath': str(good), 'align_mode': 'JHAT'},
    ]
    calls = {'n': 0}

    def _residual(jhat, *args, **kwargs):
        calls['n'] += 1
        name = Path(jhat).name
        # After recovery restamp, F606W is healthy.
        recovered = calls['n'] > 2
        if 'j9np06' in name and not recovered:
            return {
                'ok': True,
                'n_match': 16,
                'residual_arcsec': 0.316,
                'residual_mean_arcsec': 0.316,
                'residual_std_arcsec': 0.05,
                'abs_arcsec': 0.316,
                'dra_deg': 0.0,
                'ddec_deg': 0.0,
            }
        n_cal = 16 if 'j9np06' in name else 460
        res = 0.020 if 'j9np06' in name else 0.012
        return {
            'ok': True,
            'n_match': n_cal,
            'residual_arcsec': res,
            'residual_mean_arcsec': res,
            'residual_std_arcsec': 0.004,
            'abs_arcsec': res,
            'dra_deg': 0.0,
            'ddec_deg': 0.0,
        }

    with (
        patch(
            'st123.stages.alignment.hst_jhat.validate_hst_group_internal_alignment',
            return_value={'ok': True, 'max_abs_arcsec': 0.03},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_narrowband_residual_vs_refcat',
            side_effect=_residual,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.polish_hst_jhat_abs_residual',
            return_value={'applied': False, 'ok': True},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_vs_gaia',
            return_value={'ok': False},
        ),
        patch(
            'st123.stages.alignment.hst_jhat.recover_catastrophic_hst_jhat',
            return_value={
                'ok': True,
                'applied': True,
                'method': 'gaia_2dhist',
                'abs_arcsec': 2.48,
            },
        ),
        patch('st123.stages.alignment.hst_jhat.find_hst_l3_refcat', return_value=refcat),
        patch('st123.stages.alignment.hst_jhat.find_hst_abs_ref_image', return_value=None),
        patch(
            'st123.utils.helpers.get_filter',
            side_effect=lambda p: 'F606W' if 'j9np06' in Path(p).name else 'F555W',
        ),
        patch('st123.utils.helpers.get_instrument', return_value='acs'),
    ):
        qa = finalize_hst_jhat_dir_quality(jhat_dir, results)

    by_path = {Path(r['outpath']).name: r for r in results}
    assert by_path['j9np06y0q_jhat.fits']['status'] == 'ok'
    assert by_path['j9np06y0q_jhat.fits']['recover']['applied'] is True
    assert by_path['jey342bkq_jhat.fits']['status'] == 'ok'
    assert qa['mosaic_ok'] is True


def test_polish_reverts_when_residual_worsens(tmp_path: Path):
    from st123.stages.alignment.hst_jhat import polish_hst_jhat_abs_residual

    jhat = _tiny_jhat(tmp_path / 'y0q_jhat.fits')
    with fits.open(jhat, mode='update') as hdul:
        hdul[0].header['CRVAL1'] = 10.0
        hdul[0].header['CRVAL2'] = 20.0
        hdul.flush()
    refcat = tmp_path / 'hub.phot.txt'
    refcat.write_text('ra dec mag\n10.0 20.0 18.0\n')
    calls = {'n': 0}

    def _measure(*args, **kwargs):
        calls['n'] += 1
        if calls['n'] == 1:
            return {
                'ok': True,
                'n_match': 16,
                'abs_arcsec': 0.055,
                'residual_arcsec': 0.055,
                'dra_deg': 0.0001,
                'ddec_deg': 0.0001,
            }
        return {
            'ok': True,
            'n_match': 16,
            'abs_arcsec': 0.316,
            'residual_arcsec': 0.316,
            'dra_deg': 0.0,
            'ddec_deg': 0.0,
        }

    with (
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_narrowband_residual_vs_refcat',
            side_effect=_measure,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.apply_sky_translation_to_sci',
            return_value=1,
        ) as apply_shift,
    ):
        report = polish_hst_jhat_abs_residual(jhat, refcat, min_matches=12)

    assert report['applied'] is False
    assert report['reverted'] is True
    assert apply_shift.call_count == 2
    d_apply = apply_shift.call_args_list[0].args[1:3]
    d_revert = apply_shift.call_args_list[1].args[1:3]
    assert d_revert == (-d_apply[0], -d_apply[1])


def test_l3_qa_fails_zero_match_pair(tmp_path: Path):
    from st123.stages.alignment.hst_jhat import validate_hst_coadds_alignment

    a = tmp_path / 'coadd_f606w.fits'
    b = tmp_path / 'coadd_f814w.fits'
    a.write_bytes(b'')
    b.write_bytes(b'')
    miss = {
        'ok': False,
        'n_match': 0,
        'abs_arcsec': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'method': 'none',
    }
    with (
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_2dhist',
            return_value=miss,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_smooth_peak',
            return_value=miss,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_multi_peak',
            return_value=miss,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_image_xcorr',
            return_value=miss,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_frame_relative_offset_pixel',
            return_value=miss,
        ),
        patch(
            'st123.stages.alignment.hst_jhat._measure_offset_one_sci',
            return_value=miss,
        ),
    ):
        report = validate_hst_coadds_alignment([a, b])
    assert report['ok'] is False
    assert report['failed_pairs']
    assert report['failed_pairs'][0]['reason'] == 'no_common_sources'
    assert report['failed_pairs'][0]['n_match'] == 0


def test_l3_qa_soft_keeps_uv_optical_without_catalog(tmp_path: Path):
    """UV/optical with no catalog stars soft-keeps (align owns UV_GAIA)."""
    from st123.stages.alignment.hst_jhat import validate_hst_coadds_alignment

    a = tmp_path / 'coadd_0_0_acs_f814w_drc.fits'
    b = tmp_path / 'coadd_0_0_wfc3_f275w_drc.fits'
    a.write_bytes(b'')
    b.write_bytes(b'')
    miss = {
        'ok': False,
        'n_match': 0,
        'abs_arcsec': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'method': 'none',
    }
    with (
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_2dhist',
            return_value=miss,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_frame_relative_offset_pixel',
            return_value=miss,
        ),
        patch(
            'st123.stages.alignment.hst_jhat._measure_offset_one_sci',
            return_value=miss,
        ),
    ):
        report = validate_hst_coadds_alignment([a, b])
    assert report['ok'] is True
    assert report['failed_pairs'][0]['soft'] is True
    assert report['failed_pairs'][0]['reason'] == 'uv_sparse'


def test_l3_qa_soft_keeps_uv_large_catalog_residual(tmp_path: Path):
    """UV/optical catalog residual above optical tol is soft, not a hard fail."""
    from st123.stages.alignment.hst_jhat import validate_hst_coadds_alignment

    a = tmp_path / 'coadd_0_0_acs_f814w_drc.fits'
    b = tmp_path / 'coadd_0_0_wfc3_f275w_drc.fits'
    a.write_bytes(b'')
    b.write_bytes(b'')
    cat = {
        'ok': True,
        'n_match': 5,
        'peak_count': 5,
        'abs_arcsec': 0.20,
        'dra_arcsec': -0.18,
        'ddec_arcsec': -0.08,
        'method': '2dhist',
    }
    with patch(
        'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_2dhist',
        return_value=cat,
    ):
        report = validate_hst_coadds_alignment([a, b])
    assert report['ok'] is True
    assert report['failed_pairs'][0]['soft'] is True
    assert report['failed_pairs'][0]['reason'] == 'uv_sparse'


def test_visit_sibling_salvage_recovers_catastrophic(tmp_path: Path):
    from st123.stages.alignment.hst_jhat import (
        recover_catastrophic_hst_via_visit_siblings,
    )

    raw_dir = tmp_path / 'raw'
    jhat_dir = tmp_path / 'jhat'
    raw_dir.mkdir()
    jhat_dir.mkdir()
    # Same visit key (u3iu07*) for WFPC2 catastrophic + healthy peer.
    bad_raw = raw_dir / 'u3iu0702t_c0m.fits'
    good_raw = raw_dir / 'u3iu0701t_c0m.fits'
    for p in (bad_raw, good_raw):
        fits.PrimaryHDU(header=fits.Header({'EXPTIME': 500.0})).writeto(p)
    bad = jhat_dir / 'u3iu0702t_jhat.fits'
    good = jhat_dir / 'u3iu0701t_jhat.fits'
    fits.PrimaryHDU(header=fits.Header({'EXPTIME': 500.0})).writeto(bad)
    fits.PrimaryHDU(header=fits.Header({'EXPTIME': 600.0})).writeto(good)

    with (
        patch(
            'st123.stages.alignment.hst_jhat._raw_sibling_for_jhat',
            side_effect=lambda p: (
                bad_raw if '0702' in Path(p).name else good_raw
            ),
        ),
        patch(
            'st123.stages.alignment.hst_jhat._jhat_minus_raw_sky_shift',
            return_value=(0.01 / 3600.0, 0.0),
        ),
        patch(
            'st123.stages.alignment.hst_jhat.write_hst_jhat_from_raw',
            return_value=bad,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.restore_pipeline_relative_wcs_with_common_shift',
            return_value=[{'applied': True}],
        ) as restore,
        patch(
            'st123.stages.alignment.hst_jhat.write_hst_narrowband_provenance',
        ),
        patch(
            'st123.stages.alignment.hst_jhat.stamp_quality_headers',
        ),
        patch(
            'st123.stages.alignment.hst_jhat._frame_exptime',
            side_effect=lambda p: 600.0 if '0701' in Path(p).name else 500.0,
        ),
    ):
        report = recover_catastrophic_hst_via_visit_siblings([bad], [good])

    assert report['ok'] is True
    assert report['n_recovered'] == 1
    assert restore.called
    assert Path(report['recovered'][0]['donor']).name == 'u3iu0701t_jhat.fits'


def test_visit_sibling_salvage_falls_back_to_same_instrument(tmp_path: Path):
    """sn1999br-style: all frames in a visit are catastrophic; use peer visit."""
    from st123.stages.alignment.hst_jhat import (
        recover_catastrophic_hst_via_visit_siblings,
    )

    raw_dir = tmp_path / 'raw'
    jhat_dir = tmp_path / 'jhat'
    raw_dir.mkdir()
    jhat_dir.mkdir()
    bad_raw = raw_dir / 'u6ea8601m_c0m.fits'
    good_raw = raw_dir / 'u29r2n01t_c0m.fits'
    for p in (bad_raw, good_raw):
        fits.PrimaryHDU(
            header=fits.Header({'EXPTIME': 500.0, 'INSTRUME': 'WFPC2'})
        ).writeto(p)
    bad = jhat_dir / 'u6ea8601m_jhat.fits'
    good = jhat_dir / 'u29r2n01t_jhat.fits'
    fits.PrimaryHDU(
        header=fits.Header({'EXPTIME': 500.0, 'INSTRUME': 'WFPC2'})
    ).writeto(bad)
    fits.PrimaryHDU(
        header=fits.Header({'EXPTIME': 600.0, 'INSTRUME': 'WFPC2'})
    ).writeto(good)

    with (
        patch(
            'st123.stages.alignment.hst_jhat._raw_sibling_for_jhat',
            side_effect=lambda p: (
                bad_raw if 'u6ea' in Path(p).name else good_raw
            ),
        ),
        patch(
            'st123.stages.alignment.hst_jhat._jhat_minus_raw_sky_shift',
            return_value=(0.01 / 3600.0, 0.0),
        ),
        patch(
            'st123.stages.alignment.hst_jhat.write_hst_jhat_from_raw',
            return_value=bad,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.restore_pipeline_relative_wcs_with_common_shift',
            return_value=[{'applied': True}],
        ),
        patch('st123.stages.alignment.hst_jhat.write_hst_narrowband_provenance'),
        patch('st123.stages.alignment.hst_jhat.stamp_quality_headers'),
        patch(
            'st123.stages.alignment.hst_jhat._frame_exptime',
            side_effect=lambda p: 600.0 if 'u29r' in Path(p).name else 500.0,
        ),
        patch(
            'st123.stages.alignment.hst_jhat._hst_instrument_key',
            return_value='wfpc2',
        ),
    ):
        report = recover_catastrophic_hst_via_visit_siblings([bad], [good])

    assert report['ok'] is True
    assert report['n_recovered'] == 1
    assert report['recovered'][0]['donor_kind'] == 'same_instrument'
    assert Path(report['recovered'][0]['donor']).name == 'u29r2n01t_jhat.fits'


def test_polish_catastrophic_hst_via_abs_xcorr(tmp_path: Path):
    from st123.stages.alignment.hst_jhat import polish_catastrophic_hst_via_abs_xcorr

    frame = tmp_path / 'u6ea8601m_jhat.fits'
    hub = tmp_path / 'coadd_acs_f555w_jhat.fits'
    fits.PrimaryHDU().writeto(frame)
    fits.PrimaryHDU().writeto(hub)

    pre = {
        'ok': True,
        'abs_arcsec': 0.55,
        'dra_deg': 0.55 / 3600.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.55,
        'ddec_arcsec': 0.0,
        'n_inner': 50000,
        'sci_ext': 1,
    }
    post = {
        'ok': True,
        'abs_arcsec': 0.05,
        'n_inner': 50000,
        'sci_ext': 1,
    }
    calls = {'n': 0}

    def _xc(*args, **kwargs):
        calls['n'] += 1
        return pre if calls['n'] == 1 else post

    class _FakeHdul:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with (
        patch(
            'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_image_xcorr',
            side_effect=_xc,
        ),
        patch(
            'st123.stages.alignment.hst_jhat.as_datamodel',
        ) as dm,
        patch(
            'st123.stages.alignment.hst_jhat.apply_sky_translation_to_sci',
        ) as apply_shift,
        patch('st123.stages.alignment.hst_jhat.stamp_quality_headers'),
    ):
        dm.return_value.open.return_value = _FakeHdul()
        report = polish_catastrophic_hst_via_abs_xcorr([frame], abs_ref=hub)

    assert report['ok'] is True
    assert report['n_recovered'] == 1
    assert report['recovered'][0]['applied'] is True
    assert apply_shift.called


def _peak_stamp(path: Path, x: int, y: int, *, nx: int = 320, ny: int = 320) -> Path:
    """North-up stamp with a Gaussian blob at pixel (x, y)."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    sci = np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / (4.0 ** 2)).astype(
        np.float32
    )
    hdr = fits.Header(
        {
            'CRVAL1': 15.0,
            'CRVAL2': -7.5,
            'CRPIX1': nx / 2.0 + 0.5,
            'CRPIX2': ny / 2.0 + 0.5,
            'CD1_1': -0.1 / 3600.0,
            'CD1_2': 0.0,
            'CD2_1': 0.0,
            'CD2_2': 0.1 / 3600.0,
            'CTYPE1': 'RA---TAN',
            'CTYPE2': 'DEC--TAN',
            'CUNIT1': 'deg',
            'CUNIT2': 'deg',
        }
    )
    fits.HDUList(
        [fits.PrimaryHDU(), fits.ImageHDU(sci, header=hdr, name='SCI')]
    ).writeto(path)
    return path


def test_smooth_peak_offset_west_north(tmp_path: Path):
    """Shared-stamp galaxy peak recovers 12\" west / 4\" north (F606W class)."""
    from st123.stages.alignment.hst_jhat import measure_hst_sky_offset_smooth_peak

    ref = _peak_stamp(tmp_path / 'f555w.fits', 80, 80)
    # +x is west (CD1_1 < 0); +y is north. 0.1\"/pix.
    img = _peak_stamp(tmp_path / 'f606w.fits', 80 + 120, 80 + 40)
    st = measure_hst_sky_offset_smooth_peak(img, ref, max_offset_arcsec=90.0)
    assert st['ok'] is True
    assert st['dra_arcsec'] == pytest.approx(-12.0, abs=0.3)
    assert st['ddec_arcsec'] == pytest.approx(4.0, abs=0.3)
    assert st['abs_arcsec'] == pytest.approx(12.649, abs=0.4)


def _two_star_stamp(
    path: Path,
    stars: list[tuple[int, int]],
    *,
    nx: int = 400,
    ny: int = 400,
    amps: list[float] | None = None,
) -> Path:
    """North-up stamp with multiple Gaussian stars (sn2021dbg-class)."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    sci = np.zeros((ny, nx), dtype=np.float32)
    if amps is None:
        amps = [1.0] * len(stars)
    for (x, y), amp in zip(stars, amps):
        sci += amp * np.exp(
            -0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / (3.0 ** 2)
        ).astype(np.float32)
    hdr = fits.Header(
        {
            'CRVAL1': 15.0,
            'CRVAL2': -7.5,
            'CRPIX1': nx / 2.0 + 0.5,
            'CRPIX2': ny / 2.0 + 0.5,
            'CD1_1': -0.1 / 3600.0,
            'CD1_2': 0.0,
            'CD2_1': 0.0,
            'CD2_2': 0.1 / 3600.0,
            'CTYPE1': 'RA---TAN',
            'CTYPE2': 'DEC--TAN',
        }
    )
    fits.HDUList(
        [fits.PrimaryHDU(), fits.ImageHDU(sci, header=hdr, name='SCI')]
    ).writeto(path)
    return path


def test_multi_peak_recovers_false_single_star_lock(tmp_path: Path):
    """
    sn2021dbg-class: F814W SW lands on F555W NE; single peak is 0\" but the
    true NE/SW pair shares an ~8\" translation recovered by multi-peak.
    """
    from st123.stages.alignment.hst_jhat import (
        measure_hst_sky_offset_multi_peak,
        measure_hst_sky_offset_smooth_peak,
    )

    # F555: NE at (180,180), SW at (300,150). Keep clear of edge_pix=40.
    f555 = _two_star_stamp(
        tmp_path / 'f555w.fits', [(180, 180), (300, 150)], amps=[1.0, 0.7]
    )
    # True translation T=(-120,+30) pix puts F814 SW on F555 NE (false lock)
    # while NE/SW both vote for the same outer offset.
    f814 = _two_star_stamp(
        tmp_path / 'f814w.fits', [(60, 210), (180, 180)], amps=[0.7, 1.0]
    )
    peak = measure_hst_sky_offset_smooth_peak(
        f814, f555, max_offset_arcsec=90.0, smooth_pix=5.0
    )
    assert peak['ok'] is True
    assert float(peak['abs_arcsec']) < 0.5
    multi = measure_hst_sky_offset_multi_peak(
        f814,
        f555,
        max_offset_arcsec=90.0,
        smooth_pix=5.0,
        excl_radius=40,
    )
    assert multi['ok'] is True
    # img-ref = F814 - F555 = (-120,+30) pix. CD1_1<0 so +x is west:
    # dx=-120 is east (+12\"), dy=+30 is north (+3\").
    assert multi['dra_arcsec'] == pytest.approx(12.0, abs=0.8)
    assert multi['ddec_arcsec'] == pytest.approx(3.0, abs=0.8)
    assert multi['abs_arcsec'] == pytest.approx(12.369, abs=1.0)


def test_l3_qa_fails_optical_catalog_offset(tmp_path: Path):
    """Optical/optical catalog residual above tol hard-fails L3 QA."""
    from st123.stages.alignment.hst_jhat import validate_hst_coadds_alignment

    a = tmp_path / 'coadd_0_0_acs_f555w_drc.fits'
    b = tmp_path / 'coadd_0_0_acs_f814w_drc.fits'
    a.write_bytes(b'')
    b.write_bytes(b'')
    cat_bad = {
        'ok': True,
        'method': '2dhist',
        'n_match': 40,
        'peak_count': 40,
        'abs_arcsec': 0.32,
        'dra_arcsec': -0.24,
        'ddec_arcsec': -0.21,
    }
    with patch(
        'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_2dhist',
        return_value=cat_bad,
    ):
        report = validate_hst_coadds_alignment([a, b])
    assert report['ok'] is False
    assert report['failed_pairs'][0]['abs_arcsec'] == pytest.approx(0.32)
    assert report['method_policy'] == 'catalog_only'


def test_l3_qa_accepts_optical_catalog_lock(tmp_path: Path):
    """Optical/optical catalog residual within tol passes."""
    from st123.stages.alignment.hst_jhat import validate_hst_coadds_alignment

    a = tmp_path / 'coadd_0_0_acs_f555w_drc.fits'
    b = tmp_path / 'coadd_0_0_acs_f814w_drc.fits'
    a.write_bytes(b'')
    b.write_bytes(b'')
    cat_ok = {
        'ok': True,
        'method': '2dhist',
        'n_match': 20,
        'abs_arcsec': 0.02,
        'dra_arcsec': 0.01,
        'ddec_arcsec': 0.01,
    }
    with patch(
        'st123.stages.alignment.hst_jhat.measure_hst_sky_offset_2dhist',
        return_value=cat_ok,
    ):
        report = validate_hst_coadds_alignment([a, b])
    assert report['ok'] is True
    assert report['failed_pairs'] == []
    assert report['method_policy'] == 'catalog_only'
