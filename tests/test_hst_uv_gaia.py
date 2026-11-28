"""Tests for sparse UV HST Gaia path (skip optical L3 JHAT / morphology)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from st123.stages.alignment import hst_jhat as hj


def _wcs_header(*, crval=(150.0, 2.0), cdelt=0.05 / 3600.0) -> fits.Header:
    w = WCS(naxis=2)
    w.wcs.crpix = [16.0, 16.0]
    w.wcs.crval = list(crval)
    w.wcs.cdelt = [-cdelt, cdelt]
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    return w.to_header()


def _write_frame(
    path: Path,
    *,
    instrument: str,
    filter_name: str,
    crval=(150.0, 2.0),
    shape=(32, 32),
    rootname: str | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = instrument
    primary.header['TELESCOP'] = 'HST'
    if instrument.upper() == 'ACS':
        primary.header['FILTER1'] = 'CLEAR1L'
        primary.header['FILTER2'] = filter_name.upper()
    else:
        primary.header['FILTER'] = filter_name.upper()
    if rootname:
        primary.header['ROOTNAME'] = rootname
    data = np.zeros(shape, dtype=np.float32)
    data[10, 10] = 1000.0
    data[12, 14] = 900.0
    data[18, 20] = 800.0
    sci = fits.ImageHDU(data, header=_wcs_header(crval=crval), name='SCI')
    fits.HDUList([primary, sci]).writeto(path, overwrite=True)
    return path


def test_is_hst_uv_sparse_filter():
    assert hj.is_hst_uv_sparse_filter('F275W')
    assert hj.is_hst_uv_sparse_filter('f336w')
    assert hj.is_hst_uv_sparse_filter('F225W')
    assert not hj.is_hst_uv_sparse_filter('F555W')
    assert not hj.is_hst_uv_sparse_filter('F814W')
    assert not hj.is_hst_uv_sparse_filter('F606W')
    # Wide WFPC2 optical. A UV_GAIA path here doubled sn2017bzb F450W.
    assert not hj.is_hst_uv_sparse_filter('F450W')
    assert not hj.is_hst_uv_sparse_filter('F439W')
    assert not hj.is_hst_uv_sparse_filter('')
    assert not hj.is_hst_uv_sparse_filter(None)
    # F275W is wide UV -- not narrowband, but is UV-sparse.
    assert not hj.is_hst_narrowband_filter('F275W')
    assert hj.is_hst_uv_sparse_filter('F275W')


def test_align_hst_uv_to_gaia_stamps_provenance(tmp_path: Path):
    raw = _write_frame(
        tmp_path / 'raw' / 'if0g42a1q_flt.fits',
        instrument='WFC3',
        filter_name='F275W',
        rootname='if0g42a1q',
    )
    out = tmp_path / 'jhat'

    def _fake_gaia_simple(image, output, **kwargs):
        import shutil

        src = Path(image)
        dst = Path(output)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        with fits.open(dst, mode='update') as hdul:
            hdul[0].header['GAIASIMP'] = True
            hdul.flush()
        return {
            'path': str(dst),
            'dx_total': 0.4,
            'dy_total': -0.2,
            'n_match': 3,
            'n_coarse': 4,
            'n_gaia': 12,
        }

    with patch(
        'st123.stages.alignment.gaia_simple.align_image_to_gaia_simple',
        side_effect=_fake_gaia_simple,
    ):
        result = hj.align_hst_uv_to_gaia(raw, out)

    assert result['ok']
    assert result['align_mode'] == 'UV_GAIA'
    assert result['n_match'] == 3
    jhat = Path(result['outpath'])
    assert jhat.name == 'if0g42a1q_jhat.fits'
    with fits.open(jhat) as hdul:
        assert hdul[0].header['ALGNMODE'] == 'UV_GAIA'
        assert hdul[0].header['ST123UVG'] is True
        assert int(hdul[0].header['ST123UGN']) == 3


def test_align_hst_uv_to_gaia_pipeline_fallback(tmp_path: Path):
    raw = _write_frame(
        tmp_path / 'raw' / 'if0g42a2q_flt.fits',
        instrument='WFC3',
        filter_name='F275W',
        rootname='if0g42a2q',
    )
    out = tmp_path / 'jhat'
    with patch(
        'st123.stages.alignment.gaia_simple.align_image_to_gaia_simple',
        side_effect=RuntimeError('gaia_simple: no Gaia sources'),
    ):
        result = hj.align_hst_uv_to_gaia(raw, out)
    assert result['ok']
    assert result['align_mode'] == 'PIPELINE'
    assert result.get('pipeline_fallback') is True
    with fits.open(result['outpath']) as hdul:
        assert hdul[0].header['ALGNMODE'] == 'PIPELINE'
        assert hdul[0].header['ST123UVG'] is True


def test_stamp_hst_jhat_quality_skips_galaxy_peak_for_uv(tmp_path: Path):
    jhat = _write_frame(
        tmp_path / 'jhat' / 'if0g42a1q_jhat.fits',
        instrument='WFC3',
        filter_name='F275W',
        rootname='if0g42a1q',
    )
    hub = _write_frame(
        tmp_path / 'jhat' / 'coadd_acs_f555w_jhat.fits',
        instrument='ACS',
        filter_name='F555W',
        rootname='coaddf555',
    )
    with fits.open(jhat, mode='update') as hdul:
        hdul[0].header['ALGNMODE'] = 'UV_GAIA'
        hdul[0].header['ST123UVG'] = True
        hdul[0].header['ST123UGN'] = 3
        hdul.flush()

    peak_calls: list[tuple] = []
    xcorr_calls: list[tuple] = []
    refcat_calls: list[tuple] = []
    gaia_calls: list[tuple] = []

    def _peak(*args, **kwargs):
        peak_calls.append((args, kwargs))
        return {'ok': False}

    def _xcorr(*args, **kwargs):
        xcorr_calls.append((args, kwargs))
        return {'ok': False}

    def _refcat(*args, **kwargs):
        refcat_calls.append((args, kwargs))
        return {'ok': False, 'n_match': 0}

    def _gaia(*args, **kwargs):
        gaia_calls.append((args, kwargs))
        return {'ok': False}

    with (
        patch.object(
            hj, 'measure_hst_narrowband_residual_vs_refcat', side_effect=_refcat
        ),
        patch.object(hj, 'measure_hst_sky_offset_vs_gaia', side_effect=_gaia),
        patch.object(hj, 'measure_hst_sky_offset_smooth_peak', side_effect=_peak),
        patch.object(hj, 'measure_hst_sky_offset_image_xcorr', side_effect=_xcorr),
        patch.object(hj, 'stamp_quality_headers', return_value=None),
    ):
        report = hj.stamp_hst_jhat_quality(
            jhat, abs_ref=hub, align_mode='UV_GAIA'
        )

    assert report.get('uv_sparse') is True
    assert report.get('catastrophic') is False
    assert report.get('ok') is True
    assert report.get('n_gaia') == 3
    assert peak_calls == []
    assert xcorr_calls == []
    assert refcat_calls == []
    assert gaia_calls == []


def test_harmonize_hst_group_wcs_keeps_uv_gaia(tmp_path: Path):
    a = _write_frame(
        tmp_path / 'jhat' / 'if0g42a1q_jhat.fits',
        instrument='WFC3',
        filter_name='F275W',
        rootname='if0g42a1q',
    )
    b = _write_frame(
        tmp_path / 'jhat' / 'if0g42a2q_jhat.fits',
        instrument='WFC3',
        filter_name='F275W',
        rootname='if0g42a2q',
    )
    for p in (a, b):
        with fits.open(p, mode='update') as hdul:
            hdul[0].header['ALGNMODE'] = 'UV_GAIA'
            hdul[0].header['ST123UVG'] = True
            hdul[0].header['EXPTIME'] = 100.0
            hdul.flush()
    with (
        patch.object(
            hj,
            'validate_hst_group_internal_alignment',
            return_value={'ok': True, 'max_abs_arcsec': 0.01},
        ),
        patch.object(hj, 'restore_pipeline_relative_wcs_with_common_shift') as restore,
        patch.object(hj, 'measure_hst_sky_offset_2dhist') as hist,
    ):
        report = hj.harmonize_hst_group_wcs([a, b])
    assert report.get('method') == 'uv_sparse_keep_gaia'
    assert report.get('ok') is True
    restore.assert_not_called()
    hist.assert_not_called()


def test_polish_hst_jhat_abs_residual_skips_uv(tmp_path: Path):
    jhat = _write_frame(
        tmp_path / 'jhat' / 'if0g42a1q_jhat.fits',
        instrument='WFC3',
        filter_name='F275W',
        rootname='if0g42a1q',
    )
    refcat = tmp_path / 'ref.phot.txt'
    refcat.write_text('ra dec mag\n150.0 2.0 18.0\n', encoding='utf-8')
    with patch.object(
        hj, 'measure_hst_narrowband_residual_vs_refcat'
    ) as meas:
        report = hj.polish_hst_jhat_abs_residual(jhat, refcat)
    assert report.get('skipped_uv_sparse') is True
    assert report.get('applied') is False
    meas.assert_not_called()


def test_worker_routes_uv_to_gaia_not_jhat(tmp_path: Path):
    raw = _write_frame(
        tmp_path / 'raw' / 'if0g42a1q_flt.fits',
        instrument='WFC3',
        filter_name='F275W',
        rootname='if0g42a1q',
    )
    out = tmp_path / 'jhat'
    job = {
        'frame': str(raw),
        'outdir': str(out),
        'index': 1,
        'n_frames': 1,
        'ref_desc': 'refcat=optical',
        'use_gaia': False,
        'photfilename': str(tmp_path / 'optical.phot.txt'),
        'verbose': False,
        'jhat_params': {},
    }
    jhat_calls: list = []

    def _uv(raw_path, outdir, **kwargs):
        dest = out / 'if0g42a1q_jhat.fits'
        dest.parent.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copy2(raw_path, dest)
        return {
            'ok': True,
            'outpath': str(dest),
            'align_mode': 'UV_GAIA',
            'n_match': 2,
        }

    def _jhat(*args, **kwargs):
        jhat_calls.append((args, kwargs))
        raise AssertionError('optical JHAT must not run for UV')

    with (
        patch.object(hj, 'align_hst_uv_to_gaia', side_effect=_uv),
        patch.object(hj, 'align_hst_image', side_effect=_jhat),
        patch.object(hj, 'configure_worker_logging', return_value=None),
    ):
        entry = hj._hst_jhat_frame_worker(job)

    assert entry['status'] == 'ok'
    assert entry['align_mode'] == 'UV_GAIA'
    assert jhat_calls == []


def test_refine_hst_uv_gaia_to_abs_l3_applies_common_shift(tmp_path: Path):
    uv = _write_frame(
        tmp_path / 'jhat' / 'iebjcpfvq_jhat.fits',
        instrument='WFC3',
        filter_name='F275W',
        rootname='iebjcpfvq',
    )
    hub = _write_frame(
        tmp_path / 'jhat' / 'coadd_acs_f555w_jhat.fits',
        instrument='ACS',
        filter_name='F555W',
        rootname='coaddf555',
    )
    with fits.open(uv, mode='update') as hdul:
        hdul[0].header['ALGNMODE'] = 'UV_GAIA'
        hdul[0].header['ST123UVG'] = True
        hdul[0].header['EXPTIME'] = 100.0
        hdul.flush()
    with fits.open(hub, mode='update') as hdul:
        hdul[0].header['EXPTIME'] = 500.0
        hdul.flush()

    applied: list[tuple] = []

    def _fake_apply(hdul, dra_deg, ddec_deg, comment=''):
        applied.append((float(dra_deg), float(ddec_deg), comment))

    with (
        patch.object(
            hj,
            'measure_hst_sky_offset_2dhist',
            return_value={
                'ok': True,
                'abs_arcsec': 0.15,
                'dra_arcsec': -0.14,
                'ddec_arcsec': -0.04,
                'dra_deg': -0.14 / 3600.0,
                'ddec_deg': -0.04 / 3600.0,
                'peak_count': 20,
                'n_pairs': 50,
            },
        ),
        patch.object(hj, 'apply_sky_translation_to_sci', side_effect=_fake_apply),
        patch.object(hj, '_frame_exptime', return_value=100.0),
    ):
        report = hj.refine_hst_uv_gaia_to_abs_l3([uv], hub)

    assert report.get('applied') is True
    assert report.get('method') == 'uv_gaia_l3_refine'
    assert abs(report.get('abs_arcsec') - 0.15) < 1e-6
    assert len(applied) == 1
    # Optical-vs-UV measure returns hub-UV; apply that shift to UV.
    assert applied[0][0] == pytest.approx(-0.14 / 3600.0)
    assert applied[0][1] == pytest.approx(-0.04 / 3600.0)
    with fits.open(uv) as hdul:
        assert hdul[0].header.get('ST123UVR') is True


def test_refine_hst_uv_gaia_to_abs_l3_skips_large_offset(tmp_path: Path):
    uv = _write_frame(
        tmp_path / 'jhat' / 'iebjcpfvq_jhat.fits',
        instrument='WFC3',
        filter_name='F275W',
        rootname='iebjcpfvq',
    )
    hub = _write_frame(
        tmp_path / 'jhat' / 'coadd_acs_f555w_jhat.fits',
        instrument='ACS',
        filter_name='F555W',
        rootname='coaddf555',
    )
    with fits.open(uv, mode='update') as hdul:
        hdul[0].header['ALGNMODE'] = 'UV_GAIA'
        hdul[0].header['ST123UVG'] = True
        hdul[0].header['EXPTIME'] = 100.0
        hdul.flush()
    with (
        patch.object(
            hj,
            'measure_hst_sky_offset_2dhist',
            return_value={
                'ok': True,
                'abs_arcsec': 2.0,
                'dra_arcsec': -2.0,
                'ddec_arcsec': 0.0,
                'dra_deg': -2.0 / 3600.0,
                'ddec_deg': 0.0,
                'peak_count': 20,
            },
        ),
        patch.object(hj, 'apply_sky_translation_to_sci') as apply,
        patch.object(hj, '_frame_exptime', return_value=100.0),
    ):
        report = hj.refine_hst_uv_gaia_to_abs_l3([uv], hub)
    assert report.get('applied') is False
    assert report.get('skipped_large') is True
    apply.assert_not_called()


def test_visit_cross_filter_skips_image_lock_morphology(tmp_path: Path):
    uv = _write_frame(
        tmp_path / 'jhat' / 'if0g42a1q_jhat.fits',
        instrument='WFC3',
        filter_name='F275W',
        rootname='if0g42a1q',
    )
    opt = _write_frame(
        tmp_path / 'jhat' / 'jey383ddq_jhat.fits',
        instrument='ACS',
        filter_name='F555W',
        rootname='jey383ddq',
    )
    with (
        patch.object(
            hj, 'measure_hst_sky_offset_2dhist', return_value={'ok': False}
        ),
        patch.object(
            hj,
            'measure_hst_frame_relative_offset_pixel',
            return_value={'ok': False},
        ),
        patch.object(hj, 'measure_hst_sky_offset_image_xcorr') as xc,
        patch.object(hj, 'measure_hst_sky_offset_smooth_peak') as pk,
    ):
        off = hj._visit_cross_filter_relative_offset(uv, opt, max_offset_arcsec=30.0)
    assert off.get('ok') is False
    assert off.get('error') == 'relative_match_failed'
    xc.assert_not_called()
    pk.assert_not_called()


def test_optical_overlap_retie_chains_and_skips_low_overlap(tmp_path: Path):
    """F606W bridges a low direct-overlap F450W onto the F814W anchor.

    A 1.9% pair (group 1 ACS vs WFC3) is not tied. Positions update when
    the shift is applied so the chain measures the corrected bridge.
    """
    anchor = tmp_path / 'anchor_f814w.fits'
    f606 = tmp_path / 'f606w.fits'
    f450 = tmp_path / 'f450w.fits'
    low = tmp_path / 'low_overlap.fits'
    for path in (anchor, f606, f450, low):
        path.write_bytes(b'')
    pairs = {
        frozenset((anchor.name, f606.name)): 0.70,
        frozenset((anchor.name, f450.name)): 0.02,
        frozenset((f606.name, f450.name)): 0.12,
        frozenset((anchor.name, low.name)): 0.019,
    }

    def overlap(path_a, path_b):
        key = frozenset((Path(path_a).name, Path(path_b).name))
        return pairs.get(key, 0.0)

    pos = {
        anchor.name: (0.0, 0.0),
        f606.name: (7.0, 1.0),
        f450.name: (-2.0, 0.5),
        low.name: (5.0, 0.0),
    }

    def measure(img, ref, **kwargs):
        di = pos[Path(img).name]
        dr = pos[Path(ref).name]
        dra = di[0] - dr[0]
        ddec = di[1] - dr[1]
        return {
            'ok': True,
            'peak_count': 80,
            'dra_arcsec': dra,
            'ddec_arcsec': ddec,
            'dra_deg': dra / 3600.0,
            'ddec_deg': ddec / 3600.0,
            'abs_arcsec': (dra * dra + ddec * ddec) ** 0.5,
        }

    def apply(path, dra_deg, ddec_deg):
        name = Path(path).name
        ra, dec = pos[name]
        pos[name] = (ra + dra_deg * 3600.0, dec + ddec_deg * 3600.0)

    expt = {
        anchor.name: 300.0,
        f606.name: 80.0,
        f450.name: 230.0,
        low.name: 900.0,
    }
    with (
        patch.object(hj, '_optical_filter_name', lambda path: 'F814W'),
        patch.object(hj, '_frame_exptime', lambda path: expt[Path(path).name]),
    ):
        report = hj.retie_overlapping_optical_frames(
            [anchor, f606, f450, low],
            overlap_fn=overlap,
            measure_fn=measure,
            apply_fn=apply,
        )
    assert pos[f606.name] == pytest.approx((0.0, 0.0))
    assert pos[f450.name] == pytest.approx((0.0, 0.0))
    assert pos[low.name] == pytest.approx((5.0, 0.0))
    assert pos[anchor.name] == pytest.approx((0.0, 0.0))
    shifted = {Path(row['path']).name for row in report['shifted']}
    assert shifted == {f606.name, f450.name}


def test_optical_retie_anchors_on_frame_that_matches_uv(tmp_path: Path):
    """Do not walk a UV-tied optical frame onto a longer bad JHAT solution."""
    uv = _write_frame(
        tmp_path / 'ifpv05r5q_jhat.fits',
        instrument='WFC3',
        filter_name='F275W',
        rootname='ifpv05r5q',
    )
    good = _write_frame(
        tmp_path / 'ifpv05r7q_jhat.fits',
        instrument='WFC3',
        filter_name='F438W',
        rootname='ifpv05r7q',
    )
    bad = _write_frame(
        tmp_path / 'ifpv05r4q_jhat.fits',
        instrument='WFC3',
        filter_name='F438W',
        rootname='ifpv05r4q',
    )
    for path, exp in ((uv, 750.0), (good, 100.0), (bad, 300.0)):
        with fits.open(path, mode='update') as hdul:
            hdul[0].header['EXPTIME'] = exp
            hdul[0].header['EXPFLAG'] = 'NORMAL'
            hdul.flush()
    pos = {
        uv.name: (0.0, 0.0),
        good.name: (0.02, 0.0),
        bad.name: (1.80, 0.0),
    }

    def measure(img, ref, **kwargs):
        di = pos[Path(img).name]
        dr = pos[Path(ref).name]
        dra = di[0] - dr[0]
        ddec = di[1] - dr[1]
        return {
            'ok': True,
            'peak_count': 40,
            'dra_arcsec': dra,
            'ddec_arcsec': ddec,
            'dra_deg': dra / 3600.0,
            'ddec_deg': ddec / 3600.0,
            'abs_arcsec': (dra * dra + ddec * ddec) ** 0.5,
        }

    def apply(path, dra_deg, ddec_deg):
        name = Path(path).name
        ra, dec = pos[name]
        pos[name] = (ra + dra_deg * 3600.0, dec + ddec_deg * 3600.0)

    report = hj.retie_overlapping_optical_frames(
        [uv, good, bad],
        overlap_fn=lambda a, b: 0.95,
        measure_fn=measure,
        apply_fn=apply,
    )
    assert Path(report['locked'][0]).name == good.name
    assert pos[good.name] == pytest.approx((0.02, 0.0))
    assert pos[bad.name] == pytest.approx((0.02, 0.0))
    assert {Path(row['path']).name for row in report['shifted']} == {bad.name}
