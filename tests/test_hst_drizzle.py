"""Unit tests for HST AstroDrizzle grouping and mosaic/dolphot CLI flags."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from st123.stages.mosaic.hst_drizzle import (
    _assert_drizzle_product_nonempty,
    _default_final_scale,
    _finalize_drizzle_product,
    _header_exptime,
    _repair_zero_exptime,
    astrodrizzle_cr_flags,
    exclude_wfpc2_pc_chip,
    fill_drizzle_uncovered_with_sky,
    group_hst_frames,
    mask_wfc3_ir_bad_pixels,
    mask_wfpc2_overscan,
    maybe_exclude_wfpc2_pc_chip,
    optical_drizzle_bits,
    optical_drizzle_masking_policy,
    wfpc2_pc_chip_metrics,
    wfpc2_pc_is_useful,
)
from st123.scripts import dolphot as dolphot_script
from st123.scripts import mosaic as mosaic_script
from st123.utils import helpers
from st123.datamodels.hst.hst import HSTDataModel
from st123.datamodels.hst.wfc3_ir import WFC3IRDataModel
from st123.datamodels.hst.wfpc2 import WFPC2DataModel


def _write_hst_frame(
    path: Path,
    *,
    instrument: str,
    filt: str | None = None,
    filtnam1: str | None = None,
    filter1: object | None = None,
    photmode: str | None = None,
    aperture: str | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    primary = fits.PrimaryHDU()
    if instrument:
        primary.header['INSTRUME'] = instrument
    if filt:
        primary.header['FILTER'] = filt
    if filtnam1:
        primary.header['FILTNAM1'] = filtnam1
    if filter1 is not None:
        primary.header['FILTER1'] = filter1
    if aperture:
        primary.header['APERTURE'] = aperture
    primary.header['EXPTIME'] = 100.0
    sci = fits.ImageHDU(np.ones((8, 8), dtype=np.float32), name='SCI')
    if photmode:
        sci.header['PHOTMODE'] = photmode
    fits.HDUList([primary, sci]).writeto(path, overwrite=True)
    return path


def test_group_hst_frames_by_instrument_filter(tmp_path: Path):
    wfc3_a = _write_hst_frame(
        tmp_path / 'a_jhat.fits', instrument='WFC3', filt='F336W'
    )
    wfc3_b = _write_hst_frame(
        tmp_path / 'b_jhat.fits', instrument='WFC3', filt='F336W'
    )
    wfc3_c = _write_hst_frame(
        tmp_path / 'c_jhat.fits', instrument='WFC3', filt='F625W'
    )
    wfpc2 = _write_hst_frame(
        tmp_path / 'd_jhat.fits',
        instrument='WFPC2',
        filtnam1='F814W',
        filter1=38,
    )
    groups = group_hst_frames([wfc3_a, wfc3_b, wfc3_c, wfpc2])
    assert set(groups) == {('wfc3', 'f336w'), ('wfc3', 'f625w'), ('wfpc2', 'f814w')}
    assert groups[('wfc3', 'f336w')] == sorted([wfc3_a.resolve(), wfc3_b.resolve()])
    assert groups[('wfpc2', 'f814w')] == [wfpc2.resolve()]


def test_group_hst_frames_photmode_fallback(tmp_path: Path):
    """JHAT products may strip INSTRUME/FILTER; PHOTMODE still encodes both."""
    path = tmp_path / 'stripped_jhat.fits'
    primary = fits.PrimaryHDU()
    primary.header['TELESCOP'] = 'HST'
    primary.header['APERTURE'] = 'UVIS'
    primary.header['EXPTIME'] = 180.0
    sci = fits.ImageHDU(np.ones((8, 8), dtype=np.float32), name='SCI')
    sci.header['PHOTMODE'] = 'WFC3 UVIS1 F336W MJD#60334.1378'
    fits.HDUList([primary, sci]).writeto(path)

    assert helpers.get_instrument(path) == 'wfc3'
    assert helpers.get_filter(path) == 'f336w'
    groups = group_hst_frames([path])
    assert list(groups) == [('wfc3', 'f336w')]


def test_group_hst_frames_skips_static_mask(tmp_path: Path):
    """AstroDrizzle staticMask files are calibration, not science inputs."""
    from st123.datamodels.hst.hst import HSTDataModel

    sci = _write_hst_frame(
        tmp_path / 'u3lx0101r_jhat.fits',
        instrument='WFPC2',
        filtnam1='F336W',
    )
    mask = tmp_path / 'coadd_0_0_wfpc2_800x800_1_staticMask.fits'
    mask.write_bytes(b'not a FITS file')
    assert not HSTDataModel.matches_science_filename(mask)
    assert HSTDataModel.matches_science_filename(sci)
    groups = group_hst_frames([sci, mask])
    assert list(groups) == [('wfpc2', 'f336w')]
    assert groups[('wfpc2', 'f336w')] == [sci.resolve()]


def test_promote_drizzle_products_leaves_static_mask(tmp_path: Path):
    from st123.stages.mosaic.hst_drizzle import _promote_drizzle_products

    scratch = tmp_path / 'scratch'
    dest = tmp_path / 'box'
    scratch.mkdir()
    (scratch / 'coadd_0_0_wfpc2_f336w_drz.fits').write_bytes(b'SCI')
    (scratch / 'coadd_0_0_wfpc2_800x800_1_staticMask.fits').write_bytes(b'MASK')
    (scratch / 'coadd_0_0_wfpc2_f336w_astrodrizzle.log').write_text('log')
    (scratch / 'iep31hj0q_flc.driz_in.fits').write_bytes(b'IN')
    _promote_drizzle_products(scratch, dest)
    assert (dest / 'coadd_0_0_wfpc2_f336w_drz.fits').is_file()
    assert not (dest / 'coadd_0_0_wfpc2_f336w_astrodrizzle.log').exists()
    assert not (dest / 'iep31hj0q_flc.driz_in.fits').exists()
    assert not (dest / 'coadd_0_0_wfpc2_800x800_1_staticMask.fits').exists()
    assert (scratch / 'coadd_0_0_wfpc2_800x800_1_staticMask.fits').is_file()
    assert (scratch / 'coadd_0_0_wfpc2_f336w_astrodrizzle.log').is_file()


def test_get_filter_prefers_filtnam1_over_numeric_filter1(tmp_path: Path):
    path = _write_hst_frame(
        tmp_path / 'wfpc2.fits',
        instrument='WFPC2',
        filtnam1='F450W',
        filter1=38,
    )
    assert helpers.get_filter(path) == 'f450w'


def test_mosaic_parser_accepts_telescope_hst():
    parser = mosaic_script.create_parser()
    args = parser.parse_args(
        ['--telescope', 'hst', '--base-dir', '/data/proj', '--ncores', '4', '-v']
    )
    assert args.telescope == 'hst'
    assert args.base_dir == '/data/proj'
    assert args.ncores == 4


def test_mosaic_parser_telescope_default_none():
    """Omitted --telescope keeps legacy JWST SW mosaic (not NIRCAM+MIRI)."""
    parser = mosaic_script.create_parser()
    args = parser.parse_args(['--base-dir', '/b'])
    assert args.telescope is None


def test_dolphot_prep_parser_accepts_hst_instruments():
    from st123.scripts.utils.options import resolve_photometry_instrument

    parser = dolphot_script.create_parser()
    for inst in ('acs', 'wfc3', 'wfpc2', 'hst'):
        args = parser.parse_args(
            ['--instruments', inst, '--base-dir', '/data/HST/SN', '-v']
        )
        assert args.instruments == [inst]
        assert resolve_photometry_instrument(args.instruments) == inst
        assert args.base_dir == '/data/HST/SN'


def _write_wfpc2_mef(path: Path, *, pc: np.ndarray, wf: float = 10.0) -> tuple[Path, Path]:
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'WFPC2'
    sci_hdus = [primary]
    dq_hdus = [fits.PrimaryHDU()]
    ny, nx = pc.shape
    for det in (1, 2, 3, 4):
        data = pc.astype(np.float32) if det == 1 else np.full((ny, nx), wf, dtype=np.float32)
        sci = fits.ImageHDU(data, name='SCI')
        sci.header['DETECTOR'] = det
        sci_hdus.append(sci)
        dq_hdus.append(
            fits.ImageHDU(np.zeros((ny, nx), dtype=np.int16), name='SCI')
        )
    c0m = path if path.name.endswith('_c0m.fits') else path.with_name(path.name + '_c0m.fits')
    c1m = c0m.with_name(c0m.name.replace('_c0m.fits', '_c1m.fits'))
    fits.HDUList(sci_hdus).writeto(c0m, overwrite=True)
    fits.HDUList(dq_hdus).writeto(c1m, overwrite=True)
    return c0m, c1m


def test_exclude_wfpc2_pc_chip_flags_detector_1(tmp_path: Path):
    pc = np.full((32, 32), 1.0, dtype=np.float32)
    c0m, c1m = _write_wfpc2_mef(tmp_path / 'u_pc', pc=pc)

    summary = exclude_wfpc2_pc_chip(c0m, c1m)
    assert summary['n_pc'] == 1
    with fits.open(c0m) as hdul:
        assert float(np.nanmax(hdul[1].data)) == 0.0
        assert float(np.nanmax(hdul[2].data)) == 10.0
        assert hdul[0].header.get('ST123NPC') is True
    with fits.open(c1m) as hdul:
        assert int(hdul[1].data[0, 0]) & WFPC2DataModel.OVERSCAN_DQ_BIT
        assert int(hdul[2].data[0, 0]) == 0
    assert _default_final_scale('wfpc2') == pytest.approx(0.10)


def test_wfpc2_pc_is_useful_keeps_signal_rejects_noise():
    # High-SNR / bright PC (galaxy-like)
    keep, reason = wfpc2_pc_is_useful({'snr': 12.0, 'bright': 0.05, 'neg': 0.20})
    assert keep and 'high_snr' in reason

    # Clean sparse PC
    keep, reason = wfpc2_pc_is_useful({'snr': 3.5, 'bright': 0.006, 'neg': 0.10})
    assert keep and 'clean_sparse' in reason

    # Strong galaxy PC even with elevated negatives
    keep, reason = wfpc2_pc_is_useful({'snr': 16.0, 'bright': 0.10, 'neg': 0.31})
    assert keep and 'strong_despite_neg' in reason

    # sn2004g F658N-like noise (including marginal snr~5.5 with high neg)
    keep, reason = wfpc2_pc_is_useful({'snr': 2.2, 'bright': 0.004, 'neg': 0.43})
    assert not keep and 'noise_like' in reason

    keep, reason = wfpc2_pc_is_useful({'snr': 5.5, 'bright': 0.012, 'neg': 0.35})
    assert not keep and 'noise_like' in reason


def test_maybe_exclude_wfpc2_pc_selective(tmp_path: Path):
    rng = np.random.default_rng(0)
    # Noise-like PC: mostly background with many negatives, no bright sources.
    noise = rng.normal(0.0, 1.0, size=(64, 64)).astype(np.float32)
    noise[noise > 0] *= 0.3
    c0m_bad, c1m_bad = _write_wfpc2_mef(tmp_path / 'u_bad', pc=noise)
    bad = maybe_exclude_wfpc2_pc_chip(c0m_bad, c1m_bad)
    assert bad['excluded'] is True
    assert bad['kept'] is False
    with fits.open(c0m_bad) as hdul:
        assert hdul[0].header.get('ST123NPC') is True
        assert float(np.nanmax(hdul[1].data)) == 0.0

    # Useful PC: compact bright source on quiet background.
    good_pc = rng.normal(1.0, 0.2, size=(64, 64)).astype(np.float32)
    good_pc[28:36, 28:36] += 50.0
    c0m_good, c1m_good = _write_wfpc2_mef(tmp_path / 'u_good', pc=good_pc)
    good = maybe_exclude_wfpc2_pc_chip(c0m_good, c1m_good)
    assert good['excluded'] is False
    assert good['kept'] is True
    with fits.open(c0m_good) as hdul:
        assert hdul[0].header.get('ST123PCK') is True
        assert float(np.nanmax(hdul[1].data)) > 40.0


@pytest.mark.skipif(
    not Path('/data/ckilpatrick/sn2004g/reduction/raw/u3iu0702t_c0m.fits').is_file(),
    reason='sn2004g F658N raw not available',
)
def test_sn2004g_f658n_pc_rejected_by_gate():
    path = Path('/data/ckilpatrick/sn2004g/reduction/raw/u3iu0702t_c0m.fits')
    metrics = wfpc2_pc_chip_metrics(path)
    assert metrics is not None
    keep, reason = wfpc2_pc_is_useful(metrics)
    assert not keep
    assert 'noise_like' in reason or 'marginal_reject' in reason


@pytest.mark.skipif(
    not Path('/data/ckilpatrick/sn2004g/reduction/raw/u65w9401r_c0m.fits').is_file(),
    reason='sn2004g F814W raw not available',
)
def test_sn2004g_f814w_pc_kept_by_gate():
    path = Path('/data/ckilpatrick/sn2004g/reduction/raw/u65w9401r_c0m.fits')
    metrics = wfpc2_pc_chip_metrics(path)
    assert metrics is not None
    keep, reason = wfpc2_pc_is_useful(metrics)
    assert keep, reason


def test_mask_wfpc2_overscan_flags_edges_and_floor(tmp_path: Path):
    ny = nx = 64
    sci = np.full((ny, nx), 10.0, dtype=np.float32)
    sci[:, :8] = -200.0  # left overscan strip
    sci[30, 30] = -80.0  # interior floor pixel
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'WFPC2'
    c0m = tmp_path / 'u_test_c0m.fits'
    c1m = tmp_path / 'u_test_c1m.fits'
    fits.HDUList(
        [primary, fits.ImageHDU(sci.copy(), name='SCI')]
    ).writeto(c0m)
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(np.zeros((ny, nx), dtype=np.int16), name='SCI'),
        ]
    ).writeto(c1m)

    summary = mask_wfpc2_overscan(
        c0m, c1m, edge=8, left_extra=0, sci_floor=-50.0, bad_grow=0
    )
    assert summary['n_edge'] > 0
    assert summary['n_floor'] > 0

    with fits.open(c0m) as hdul:
        data = hdul['SCI'].data
        assert float(data[30, 30]) == 0.0
        assert float(data[10, 2]) == 0.0
        assert hdul[0].header.get('ST123OVS') is True
    with fits.open(c1m) as hdul:
        dq = hdul[1].data
        assert int(dq[10, 2]) & WFPC2DataModel.OVERSCAN_DQ_BIT
        assert int(dq[30, 30]) & WFPC2DataModel.OVERSCAN_DQ_BIT
        # Interior good pixel stays unflagged.
        assert int(dq[40, 40]) == 0


def test_wfc3_ir_driz_cr_disabled_and_floor_bit_excluded():
    assert WFC3IRDataModel.DRIZ_CR is False
    assert (WFC3IRDataModel.BAD_DQ_BIT & WFC3IRDataModel.DRIZ_BITS) == 0
    ir = astrodrizzle_cr_flags(is_ir=True)
    assert ir['driz_cr'] is False
    assert ir['driz_cr_corr'] is False
    assert 'static' not in ir
    uvis = astrodrizzle_cr_flags(is_ir=False)
    assert uvis['driz_cr'] is True
    assert uvis.get('static') is False
    sparse = astrodrizzle_cr_flags(is_ir=False, driz_cr=False, static=False)
    assert sparse == {'driz_cr': False, 'driz_cr_corr': False, 'static': False}


def test_mask_wfc3_ir_bad_pixels_floor_and_grow(tmp_path: Path):
    ny = nx = 32
    sci = np.full((ny, nx), 10.0, dtype=np.float32)
    sci[15, 15] = -236.0  # native MAST-like spike
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'WFC3'
    primary.header['DETECTOR'] = 'IR'
    primary.header['FILTER'] = 'F160W'
    path = tmp_path / 'iejn62apq_flt.fits'
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci.copy(), name='SCI'),
            fits.ImageHDU(np.ones((ny, nx), dtype=np.float32), name='ERR'),
            fits.ImageHDU(np.zeros((ny, nx), dtype=np.int16), name='DQ'),
        ]
    ).writeto(path)

    summary = mask_wfc3_ir_bad_pixels(
        path, sci_floor=-50.0, bad_grow=1, dq_bit=WFC3IRDataModel.BAD_DQ_BIT
    )
    assert summary['n_floor'] == 1
    assert summary['n_grown'] >= 1

    with fits.open(path) as hdul:
        assert float(hdul['SCI'].data[15, 15]) == 0.0
        assert int(hdul['DQ'].data[15, 15]) & WFC3IRDataModel.BAD_DQ_BIT
        # Grown neighbor also flagged / zeroed.
        assert int(hdul['DQ'].data[15, 16]) & WFC3IRDataModel.BAD_DQ_BIT
        assert float(hdul['SCI'].data[20, 20]) == 10.0
        assert int(hdul['DQ'].data[20, 20]) == 0


def test_mask_wfpc2_overscan_left_extra_and_grow(tmp_path: Path):
    ny = nx = 64
    sci = np.full((ny, nx), 10.0, dtype=np.float32)
    sci[:, :12] = -100.0
    c0m = tmp_path / 'u_left_c0m.fits'
    c1m = tmp_path / 'u_left_c1m.fits'
    fits.HDUList(
        [fits.PrimaryHDU(), fits.ImageHDU(sci.copy(), name='SCI')]
    ).writeto(c0m)
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(np.zeros((ny, nx), dtype=np.int16), name='SCI'),
        ]
    ).writeto(c1m)

    summary = mask_wfpc2_overscan(
        c0m,
        c1m,
        edge=4,
        left_extra=8,
        sci_floor=-50.0,
        bad_grow=2,
        bad_col_frac=0.5,
    )
    assert summary['n_edge'] > 0
    assert summary['n_cols'] > 0
    with fits.open(c1m) as hdul:
        dq = hdul[1].data
        # Left-extra region flagged.
        assert int(dq[32, 10]) & WFPC2DataModel.OVERSCAN_DQ_BIT
        # Grow reaches a few pixels past the left strip.
        assert int(dq[32, 13]) & WFPC2DataModel.OVERSCAN_DQ_BIT
        assert int(dq[32, 40]) == 0


def test_mask_wfpc2_high_variance_edge_columns(tmp_path: Path):
    """Noisy outer columns beyond the uniform edge are flagged via noise cut."""
    ny = nx = 128
    rng = np.random.default_rng(1)
    sci = rng.normal(10.0, 0.5, size=(ny, nx)).astype(np.float32)
    # High-noise sector just outside an 8-px uniform edge (cols 10-18).
    # Add a bright "star" column deeper in so raw scatter alone would false-flag.
    sci[:, 10:18] = rng.normal(10.0, 20.0, size=(ny, 8)).astype(np.float32)
    sci[40:48, 50] = 500.0
    c0m = tmp_path / 'u_var_c0m.fits'
    c1m = tmp_path / 'u_var_c1m.fits'
    fits.HDUList(
        [fits.PrimaryHDU(), fits.ImageHDU(sci.copy(), name='SCI')]
    ).writeto(c0m)
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(np.zeros((ny, nx), dtype=np.int16), name='SCI'),
        ]
    ).writeto(c1m)

    summary = mask_wfpc2_overscan(
        c0m,
        c1m,
        edge=8,
        left_extra=0,
        sci_floor=-50.0,
        bad_grow=0,
        bad_col_frac=0.99,
        var_edge=24,
        var_sigma=4.0,
    )
    assert summary['n_var_cols'] > 0
    with fits.open(c1m) as hdul:
        dq = hdul[1].data
        assert int(dq[64, 12]) & WFPC2DataModel.OVERSCAN_DQ_BIT
        # Deep interior (incl. bright column) stays clean - scene != noise.
        assert int(dq[64, 64]) == 0
        assert int(dq[44, 50]) == 0


def test_finalize_drizzle_product_removes_drw(tmp_path: Path):
    stem = tmp_path / 'coadd_wfpc2_f450w'
    drw = tmp_path / 'coadd_wfpc2_f450w_drw.fits'
    drz = tmp_path / 'coadd_wfpc2_f450w_drz.fits'
    # Minimal AstroDrizzle-like MEF so sky-fill + CompImageHDU compression run.
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'WFPC2'
    sci = np.ones((8, 8), dtype=np.float32)
    wht = np.ones((8, 8), dtype=np.float32)
    ctx = np.ones((8, 8), dtype=np.int32)
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
        ]
    ).writeto(drw)
    out = _finalize_drizzle_product(drw, drz, output_stem=stem)
    assert out == drz.resolve()
    assert drz.is_file()
    assert not drw.exists()
    with fits.open(drz) as hdul:
        assert hdul[0].header.get('ST123CMP') is True
        assert any(isinstance(h, fits.CompImageHDU) for h in hdul)



def test_fill_compressed_l3_stays_compressed_without_giant_plain_mef(tmp_path: Path):
    """Re-fill must not decompress CompImageHDU to a multi-GB plain MEF on disk."""
    path = tmp_path / 'coadd_0_0_wfc3_f300x_drc.fits'
    ny, nx = 128, 256
    sky = -4.12e-4
    sci = np.full((ny, nx), sky, dtype=np.float32)
    wht = np.zeros((ny, nx), dtype=np.float32)
    ctx = np.zeros((ny, nx), dtype=np.int32)
    sci[40:90, 80:180] = 1.0
    wht[40:90, 80:180] = 200.0
    ctx[40:90, 80:180] = 1
    # Non-zero pedestal on uncovered (legacy band mode).
    HSTDataModel.write_l3_fits(
        path,
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.ImageHDU(sci, name='SCI'),
                fits.ImageHDU(wht, name='WHT'),
                fits.ImageHDU(ctx, name='CTX'),
            ]
        ),
        overwrite=True,
    )
    before = path.stat().st_size
    assert before < 2_000_000
    with fits.open(path) as hdul:
        assert isinstance(hdul['SCI'], fits.CompImageHDU)
    summary = fill_drizzle_uncovered_with_sky(path, drop_single_ctx_edge_pix=0)
    assert summary.get('skipped') is False
    after = path.stat().st_size
    # Must remain compressed (not ~ny*nx*4*n_ext plain floats).
    assert after < 2_000_000
    with fits.open(path) as hdul:
        assert isinstance(hdul['SCI'], fits.CompImageHDU)
        assert hdul['SCI'].compression_type == 'RICE_1'
        sci_o = np.asarray(hdul['SCI'].data)
        wht_o = np.asarray(hdul['WHT'].data)
        assert np.all(sci_o[wht_o <= 0] == 0.0)


def test_fill_drizzle_uncovered_with_sky_ctx_and_nan(tmp_path: Path):
    """CTX=0 and NaN SCI pixels become exterior zeros; WHT stays 0."""
    ny = nx = 32
    sci = np.full((ny, nx), 2.5, dtype=np.float32)
    sci[0:8, :] = np.nan  # uncovered NaNs
    sci[20, 20] = 100.0  # bright outlier (should not dominate sky)
    wht = np.ones((ny, nx), dtype=np.float32)
    wht[0:8, :] = 0.0
    # Multi-bit CTX in the core so single-bit drop (WFPC2 default) is a no-op here.
    ctx = np.full((ny, nx), 3, dtype=np.int32)  # bits 0+1
    ctx[0:8, :] = 0
    path = tmp_path / 'coadd_wfpc2_f606w_drz.fits'
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'WFPC2'
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
        ]
    ).writeto(path)

    summary = fill_drizzle_uncovered_with_sky(path)
    assert summary['n_filled'] > 0
    assert summary['sky'] is not None
    with fits.open(path) as hdul:
        data = np.asarray(hdul['SCI'].data)
        assert np.isfinite(data).all()
        # Exterior SCI is exact 0 (ST123CSY keeps the measured sky).
        assert np.allclose(data[0:8, :], 0.0, rtol=0, atol=1e-5)
        assert float(hdul[0].header['ST123CSY']) == pytest.approx(
            float(summary['sky']), abs=1e-5
        )
        assert float(hdul['WHT'].data[2, 2]) == 0.0
        assert int(hdul['CTX'].data[2, 2]) == 0
        # Illuminated core unchanged (aside from the bright pixel).
        assert float(data[16, 16]) == 2.5
        assert hdul[0].header.get('ST123CTX') is True
        dq = np.asarray(hdul['DQ'].data)
        assert int(dq[2, 2]) & HSTDataModel.L3_DQ_NO_DATA
        assert int(dq[16, 16]) == 0


def test_fill_drizzle_drops_wfpc2_edge_single_bit_ctx(tmp_path: Path):
    """WFPC2 drops only near-edge single-bit CTX; interior singles are kept."""
    ny = nx = 48
    sci = np.full((ny, nx), 2.5, dtype=np.float32)
    wht = np.full((ny, nx), 100.0, dtype=np.float32)
    ctx = np.full((ny, nx), 3, dtype=np.int32)  # dual coverage core
    # Uncovered rim on the left.
    ctx[:, 0:2] = 0
    wht[:, 0:2] = 0.0
    sci[:, 0:2] = np.nan
    # Noisy single-coverage overhang next to the rim (should be dropped).
    sci[:, 2:8] = 9.0
    ctx[:, 2:8] = 1
    # Interior single-bit island far from the rim (should be kept).
    sci[20:28, 30:38] = 4.0
    ctx[20:28, 30:38] = 1
    path = tmp_path / 'coadd_wfpc2_f814w_drz.fits'
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'WFPC2'
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
        ]
    ).writeto(path)

    summary = fill_drizzle_uncovered_with_sky(
        path, drop_single_ctx_edge_pix=16
    )
    assert summary['drop_single_ctx_edge_pix'] == 16
    assert summary['n_single_ctx'] > 0
    with fits.open(path) as hdul:
        # Edge single-bit overhang: keep SCI, drop WHT, flag DQ.
        assert np.allclose(hdul['SCI'].data[:, 2:8], 9.0)
        assert np.all(hdul['WHT'].data[:, 2:8] == 0)
        assert np.all(hdul['CTX'].data[:, 2:8] == 1)
        dq = np.asarray(hdul['DQ'].data)
        assert np.all(dq[:, 2:8] & HSTDataModel.L3_DQ_UNRELIABLE)
        # True uncovered rim is exact 0 + no-data DQ (ST123CSY has sky).
        assert np.allclose(hdul['SCI'].data[:, 0:2], 0.0)
        assert float(hdul[0].header['ST123CSY']) == pytest.approx(
            float(summary['sky']), abs=1e-5
        )
        assert np.all(dq[:, 0:2] & HSTDataModel.L3_DQ_NO_DATA)
        # Interior single-bit island retained as good.
        assert float(hdul['SCI'].data[24, 34]) == 4.0
        assert int(hdul['CTX'].data[24, 34]) == 1
        assert float(hdul['SCI'].data[16, 16]) == 2.5
        assert hdul[0].header.get('ST123SGE') == 16
        assert hdul[0].header.get('ST123SGL') is None

    # WFC3 products do not apply the edge-single cut by default.
    path2 = tmp_path / 'coadd_wfc3_f625w_drc.fits'
    primary2 = fits.PrimaryHDU()
    primary2.header['INSTRUME'] = 'WFC3'
    sci2 = np.full((ny, nx), 2.5, dtype=np.float32)
    sci2[:, 2:8] = 9.0
    wht2 = np.full((ny, nx), 100.0, dtype=np.float32)
    ctx2 = np.full((ny, nx), 3, dtype=np.int32)
    ctx2[:, 0:2] = 0
    wht2[:, 0:2] = 0.0
    ctx2[:, 2:8] = 1
    fits.HDUList(
        [
            primary2,
            fits.ImageHDU(sci2, name='SCI'),
            fits.ImageHDU(wht2, name='WHT'),
            fits.ImageHDU(ctx2, name='CTX'),
        ]
    ).writeto(path2)
    summary2 = fill_drizzle_uncovered_with_sky(path2)
    assert summary2['drop_single_ctx_edge_pix'] == 0
    with fits.open(path2) as hdul:
        assert float(hdul['SCI'].data[16, 4]) == 9.0
        assert int(hdul['CTX'].data[16, 4]) == 1


def test_optical_drizzle_masking_policy_thin_and_crowded():
    thin = optical_drizzle_masking_policy(1, is_ir=False)
    assert thin['run_cosmic'] is False
    assert thin['driz_cr'] is False
    assert thin['static'] is False
    assert thin['combine_type'] == 'median'
    two = optical_drizzle_masking_policy(2, is_ir=False)
    assert two['driz_cr'] is False
    mid = optical_drizzle_masking_policy(4, is_ir=False)
    assert mid['run_cosmic'] is True
    assert mid['driz_cr'] is True
    assert mid['combine_type'] == 'minmed'
    deep = optical_drizzle_masking_policy(22, is_ir=False)
    assert deep['run_cosmic'] is False
    assert deep['driz_cr'] is False
    assert deep['combine_type'] == 'median'
    ir = optical_drizzle_masking_policy(6, is_ir=True)
    assert ir['run_cosmic'] is False
    assert ir['driz_cr'] is False


def test_optical_drizzle_bits_drops_hot_for_optical_stacks():
    thin = optical_drizzle_bits(2, base_bits=112, is_ir=False)
    thick = optical_drizzle_bits(4, base_bits=112, is_ir=False)
    ir = optical_drizzle_bits(4, base_bits=576, is_ir=True)
    assert thin == 96
    assert thick == 96
    assert thin & HSTDataModel.HOT_DQ_BIT == 0
    assert ir == 576


def test_fill_drizzle_keeps_wfpc2_single_coverage_footprint(tmp_path: Path):
    """1-frame WFPC2 (no multi-bit CTX) must not carve chip-gap edges."""
    ny = nx = 48
    sci = np.full((ny, nx), 2.5, dtype=np.float32)
    wht = np.full((ny, nx), 100.0, dtype=np.float32)
    ctx = np.full((ny, nx), 1, dtype=np.int32)
    ctx[:, 0:2] = 0
    wht[:, 0:2] = 0.0
    sci[:, 0:2] = np.nan
    # Near-gap single coverage that DROP_SINGLE would have wiped.
    sci[:, 2:8] = 9.0
    path = tmp_path / 'coadd_wfpc2_f606w_drz.fits'
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'WFPC2'
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
        ]
    ).writeto(path)

    summary = fill_drizzle_uncovered_with_sky(path)
    assert summary['drop_single_ctx_edge_pix'] == 0
    assert summary['n_single_ctx'] == 0
    with fits.open(path) as hdul:
        assert float(hdul['SCI'].data[16, 4]) == 9.0
        assert int(hdul['CTX'].data[16, 4]) == 1
        assert float(hdul['WHT'].data[16, 4]) == 100.0
        # True uncovered rim still filled.
        assert float(hdul['WHT'].data[16, 0]) == 0.0


def test_fill_drizzle_inpaints_small_holes_and_flags_dq(tmp_path: Path):
    """Interior speckle holes are interpolated; coverage restored for *mask."""
    ny = nx = 64
    sci = np.full((ny, nx), 5.0, dtype=np.float32)
    sci[20:24, 20:24] = np.nan
    wht = np.full((ny, nx), 50.0, dtype=np.float32)
    wht[20:24, 20:24] = 0.0
    ctx = np.full((ny, nx), 3, dtype=np.int32)
    ctx[20:24, 20:24] = 0
    path = tmp_path / 'coadd_wfpc2_f300w_drz.fits'
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'WFPC2'
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
        ]
    ).writeto(path)

    summary = fill_drizzle_uncovered_with_sky(path, drop_single_ctx_edge_pix=0)
    assert summary['n_inpaint'] == 16
    with fits.open(path) as hdul:
        hole = np.asarray(hdul['SCI'].data)[20:24, 20:24]
        assert np.isfinite(hole).all()
        assert np.allclose(hole, 5.0, atol=1e-5)
        # Restored coverage: acsmask uses CTX (default) and must not DMIN these.
        assert np.all(hdul['WHT'].data[20:24, 20:24] > 0)
        assert np.all(hdul['CTX'].data[20:24, 20:24] != 0)
        dq = np.asarray(hdul['DQ'].data)
        assert np.all(dq[20:24, 20:24] & HSTDataModel.L3_DQ_INPAINT)
        assert int(dq[40, 40]) == 0
        assert hdul[0].header.get('ST123DQ') is True


def test_fill_drizzle_hot_clip_off_by_default(tmp_path: Path):
    """Default fill must not MAD-clip galaxy-core pixels into sky speckles."""
    assert HSTDataModel.L3_HOT_CLIP is False
    ny = nx = 64
    rng = np.random.default_rng(0)
    sci = np.full((ny, nx), 5.0, dtype=np.float32)
    sci += rng.normal(0.0, 0.05, (ny, nx)).astype(np.float32)
    # Steep bright core (would trip global MAD hot-clip).
    yy, xx = np.mgrid[0:ny, 0:nx]
    sci += 80.0 * np.exp(-(((yy - 32) / 3.0) ** 2 + ((xx - 32) / 3.0) ** 2))
    sci[40, 40] = 200.0
    wht = np.full((ny, nx), 50.0, dtype=np.float32)
    ctx = np.full((ny, nx), 5, dtype=np.int32)
    path = tmp_path / 'coadd_acs_f555w_drc.fits'
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'ACS'
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
        ]
    ).writeto(path)

    summary = fill_drizzle_uncovered_with_sky(path, drop_single_ctx_edge_pix=0)
    assert summary['n_hot'] == 0
    with fits.open(path) as hdul:
        assert float(hdul['SCI'].data[40, 40]) == pytest.approx(200.0, abs=1e-3)
        assert float(hdul['WHT'].data[40, 40]) > 0
        assert float(hdul['SCI'].data[32, 32]) > 50.0
        assert hdul[0].header.get('ST123HOT') in (None, 0)


def test_fill_drizzle_does_not_sky_fill_galaxy_core_holes(tmp_path: Path):
    """Bright-core holes get smooth SCI fill, not sky, and keep WHT=0."""
    ny = nx = 64
    sky = 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    sci = np.full((ny, nx), sky, dtype=np.float32)
    sci += 80.0 * np.exp(-(((yy - 32) / 4.0) ** 2 + ((xx - 32) / 4.0) ** 2))
    # CR-like hole at the peak.
    sci[30:34, 30:34] = np.nan
    wht = np.full((ny, nx), 50.0, dtype=np.float32)
    wht[30:34, 30:34] = 0.0
    ctx = np.full((ny, nx), 5, dtype=np.int32)
    ctx[30:34, 30:34] = 0
    path = tmp_path / 'coadd_wfc3_f555w_drc.fits'
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'WFC3'
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
        ]
    ).writeto(path)

    summary = fill_drizzle_uncovered_with_sky(path, drop_single_ctx_edge_pix=0)
    assert summary.get('n_hot', 0) == 0
    assert int(summary.get('n_source', 0)) >= 1
    with fits.open(path) as hdul:
        hole = np.asarray(hdul['SCI'].data)[31:33, 31:33]
        sky_out = float(summary['sky'])
        assert np.all(np.isfinite(hole))
        # Follow local galaxy SB -- not sky pedestal, not exact zero.
        assert float(np.min(hole)) > sky_out + 1.0
        assert float(np.min(hole)) > 1.0
        assert np.all(np.asarray(hdul['WHT'].data)[31:33, 31:33] <= 0)
        assert float(hdul['SCI'].data[32, 28]) > 20.0


def test_fill_drizzle_smooth_fills_large_interior_holes(tmp_path: Path):
    """Interior caverns larger than L3_INPAINT_MAX_PIX must not become exterior zeros."""
    ny = nx = 128
    sky = 2.0
    sci = np.full((ny, nx), sky, dtype=np.float32)
    yy, xx = np.mgrid[0:ny, 0:nx]
    sci += 40.0 * np.exp(-(((yy - 64) / 12.0) ** 2 + ((xx - 64) / 12.0) ** 2))
    # Large interior void (bigger than default max_pix=2048 would have been
    # exterior-zeroed under the old size gate -- use a 50x50=2500 hole).
    sci[40:90, 40:90] = 0.0
    wht = np.full((ny, nx), 20.0, dtype=np.float32)
    wht[40:90, 40:90] = 0.0
    ctx = np.full((ny, nx), 3, dtype=np.int32)
    ctx[40:90, 40:90] = 0
    path = tmp_path / 'coadd_acs_f814w_drc.fits'
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'ACS'
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
        ]
    ).writeto(path)

    summary = fill_drizzle_uncovered_with_sky(path, drop_single_ctx_edge_pix=0)
    assert int(summary.get('n_source', 0)) >= 2500
    with fits.open(path) as hdul:
        hole = np.asarray(hdul['SCI'].data)[50:80, 50:80]
        assert float(np.median(hole)) > 1.0
        assert np.all(np.asarray(hdul['WHT'].data)[50:80, 50:80] <= 0)
        assert np.all(
            (np.asarray(hdul['DQ'].data)[50:80, 50:80] & HSTDataModel.L3_DQ_INPAINT) != 0
        )


def test_astrodrizzle_sky_kwargs_disables_skysub_after_per_chip():
    """Per-chip sky subtract must not be followed by AstroDrizzle match."""
    from st123.stages.mosaic.hst_drizzle import astrodrizzle_sky_kwargs

    kw = astrodrizzle_sky_kwargs(
        True, [{'path': 'sub.fits', 'sky_override': 11.7}]
    )
    assert kw['skysub'] is False
    kw_full = astrodrizzle_sky_kwargs(True, [{'path': 'full.fits', 'sky_override': None}])
    assert kw_full['skysub'] is False
    assert kw_full['skymethod'] == 'match'
    kw_ir = astrodrizzle_sky_kwargs(False, [])
    assert kw_ir['skymethod'] == 'globalmin+match'
    assert kw_ir['skysub'] is True


def test_scale_group_photflam_equalizes_visit_throughput(tmp_path: Path):
    from st123.stages.mosaic.hst_drizzle import scale_group_photflam

    def _write(name: str, photflam: float, level: float) -> Path:
        path = tmp_path / name
        prim = fits.PrimaryHDU()
        sci = fits.ImageHDU(
            np.full((16, 16), level, dtype=np.float32),
            name='SCI',
            header=fits.Header({'EXTVER': 1, 'PHOTFLAM': photflam}),
        )
        fits.HDUList([prim, sci]).writeto(path)
        return path

    a = _write('a_flc.fits', 1.0e-19, 10.0)
    b = _write('b_flc.fits', 1.1e-19, 10.0)
    reps = scale_group_photflam([a, b])
    by = {Path(r['path']).name: r for r in reps}
    assert by['b_flc.fits']['scale'] == pytest.approx(1.1 / 1.05, rel=1e-4)
    with fits.open(b) as hdul:
        assert float(np.mean(hdul['SCI'].data)) == pytest.approx(
            10.0 * (1.1e-19 / 1.05e-19), rel=1e-4
        )
        assert hdul['SCI'].header.get('ST123PFS') is not None


def test_photflam_runs_before_sky_in_drizzle_source_order():
    """PHOTFLAM must precede sky borrow so pedestals share one throughput scale."""
    import inspect

    from st123.stages.mosaic import hst_drizzle as mod

    src = inspect.getsource(mod.drizzle_filter_group)
    i_phot = src.find('scale_group_photflam(staged)')
    i_sky = src.find('subtract_per_chip_sky_group(staged)')
    assert i_phot >= 0 and i_sky >= 0
    assert i_phot < i_sky


def test_fill_drizzle_optional_hot_clip_keeps_weight(tmp_path: Path):
    """Opt-in hot-clip inpaints SCI but must not zero WHT / force sky."""
    ny = nx = 64
    rng = np.random.default_rng(0)
    sci = np.full((ny, nx), 5.0, dtype=np.float32)
    sci += rng.normal(0.0, 0.05, (ny, nx)).astype(np.float32)
    sci[40, 40] = 80.0
    sci[12:18, 12:18] = 20.0
    wht = np.full((ny, nx), 50.0, dtype=np.float32)
    ctx = np.full((ny, nx), 5, dtype=np.int32)
    path = tmp_path / 'coadd_acs_f555w_hotclip_drc.fits'
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'ACS'
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
        ]
    ).writeto(path)

    summary = fill_drizzle_uncovered_with_sky(
        path, drop_single_ctx_edge_pix=0, clip_hot_pixels=True
    )
    assert summary['n_hot'] >= 1
    with fits.open(path) as hdul:
        assert float(hdul['SCI'].data[40, 40]) < 20.0
        assert float(hdul['WHT'].data[40, 40]) > 0.0
        assert int(hdul['DQ'].data[40, 40]) & HSTDataModel.L3_DQ_INPAINT
        assert float(hdul['SCI'].data[15, 15]) > 15.0


def _sparse_subarray_coadd(
    path: Path,
    *,
    instrument: str,
    filt: str,
) -> None:
    """Build a sparse island with same-row blot fringe (F300X-class)."""
    ny, nx = 64, 96
    sci = np.full((ny, nx), 0.5, dtype=np.float32)  # junk outside
    wht = np.zeros((ny, nx), dtype=np.float32)
    ctx = np.zeros((ny, nx), dtype=np.int32)
    # Illuminated subarray island.
    sci[20:40, 30:70] = 1.0
    wht[20:40, 30:70] = 20.0
    ctx[20:40, 30:70] = 1
    # Drizzle blot fringe (same rows, low weight, high SCI).
    sci[20:40, 20:30] = 3.5
    wht[20:40, 20:30] = 0.5  # << 0.05 * 20
    ctx[20:40, 20:30] = 1
    # Residual uncovered junk in the same rows.
    sci[20:40, 70:90] = np.linspace(0.1, 2.0, 20 * 20, dtype=np.float32).reshape(
        20, 20
    )
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = instrument
    primary.header['FILTER'] = filt
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
        ]
    ).writeto(path)


@pytest.mark.parametrize(
    'name,instrument,filt',
    [
        ('coadd_0_0_wfc3_f300x_drc.fits', 'WFC3', 'F300X'),
        ('coadd_0_0_wfc3_f475x_drc.fits', 'WFC3', 'F475X'),
        ('coadd_0_1_acs_f625w_drc.fits', 'ACS', 'F625W'),
    ],
)
def test_fill_drizzle_zeros_subarray_row_band_and_fringe(
    tmp_path: Path, name: str, instrument: str, filt: str
):
    """Sparse/subarray footprints must not leave a noisy SCI band at WHT=0."""
    from st123.stages.mosaic.hst_drizzle import illuminated_row_exterior_sky_stats

    path = tmp_path / name
    _sparse_subarray_coadd(path, instrument=instrument, filt=filt)

    summary = fill_drizzle_uncovered_with_sky(path, drop_single_ctx_edge_pix=0)
    assert summary.get('skipped') is False
    assert summary.get('sky') is not None
    with fits.open(path) as hdul:
        out = np.asarray(hdul['SCI'].data)
        wht_o = np.asarray(hdul['WHT'].data)
        ctx_o = np.asarray(hdul['CTX'].data)
        # Explicit blot fringe (same rows, was WHT=0.5) is now uncovered.
        fringe = (slice(20, 40), slice(20, 30))
        assert np.all(wht_o[fringe] <= 0)
        assert np.allclose(out[fringe], 0.0, rtol=0, atol=1e-6)
        assert np.all(ctx_o[fringe] == 0)
        # Same-row uncovered / fringe is exact 0 and zero weight.
        band = (slice(20, 40), slice(0, 96))
        zero = wht_o[band] <= 0
        assert zero.any()
        assert np.allclose(out[band][zero], 0.0, rtol=0, atol=1e-6)
        assert float(np.std(out[band][zero])) < 1e-6
        assert int(np.unique(out[band][zero]).size) == 1
        # Core coverage survives.
        assert float(wht_o[30, 50]) > 0
        assert float(out[30, 50]) == pytest.approx(1.0, abs=1e-5)

    # Production on-disk path: Rice SCI with uncovered forced to 0 (ds9-safe;
    # non-zero sky exteriors reintroduce the band under Rice quantization).
    HSTDataModel.compress_l3_file(path, force=True)
    stats = illuminated_row_exterior_sky_stats(path)
    assert stats['ok'] is True, stats
    assert stats['nunique'] == 1
    assert float(stats['max_abs_sky']) <= 1.0e-6
    with fits.open(path) as hdul:
        assert isinstance(hdul['SCI'], fits.CompImageHDU)
        assert hdul['SCI'].compression_type == 'RICE_1'
        assert isinstance(hdul['WHT'], fits.CompImageHDU)
        wht = np.asarray(hdul['WHT'].data)
        sci = np.asarray(hdul['SCI'].data)
        assert np.all(sci[wht <= 0] == 0.0)


def test_quantized_rice_row_tiles_break_nonzero_exterior_constant(tmp_path: Path):
    """Lock the failure mode: Rice + non-zero exterior pedestal paints a band."""
    from st123.stages.mosaic.hst_drizzle import illuminated_row_exterior_sky_stats

    # Wide stamp + bright sources so Rice quantization (q=16, row tiles)
    # re-levels a non-zero exterior differently on each illuminated row --
    # the sn2020zbv F300X failure mode when exterior was left at sky.
    ny, nx = 128, 512
    sky0 = -0.0004
    sci = np.full((ny, nx), sky0, dtype=np.float32)
    wht = np.zeros((ny, nx), dtype=np.float32)
    ctx = np.zeros((ny, nx), dtype=np.int32)
    sci[40:90, 200:300] = 1.0
    sci[50:70, 220:280] = 50.0  # bright core
    wht[40:90, 200:300] = 400.0
    ctx[40:90, 200:300] = 1
    path = tmp_path / 'coadd_0_0_wfc3_f300x_drc.fits'
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'WFC3'
    primary.header['FILTER'] = 'F300X'
    primary.header['ST123CSY'] = sky0
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
        ]
    ).writeto(path)
    # Production fill zeros the exterior; metric must pass before compress.
    fill_drizzle_uncovered_with_sky(path, drop_single_ctx_edge_pix=0)
    pre = illuminated_row_exterior_sky_stats(path)
    assert pre['ok'] is True, pre
    # Force the old (broken) encoding: Rice with a large non-zero exterior
    # pedestal (small sky values can round to 0 under q=16).
    pedestal = 2.5
    with fits.open(path) as hdul:
        new = fits.HDUList([fits.PrimaryHDU(header=hdul[0].header.copy())])
        for hdu in hdul[1:]:
            name = str(getattr(hdu, 'name', '') or '').upper()
            if name == 'SCI':
                broken = np.asarray(hdu.data, dtype=np.float32).copy()
                wht_a = np.asarray(hdul['WHT'].data)
                broken[wht_a <= 0] = np.float32(pedestal)
                new.append(
                    fits.CompImageHDU(
                        data=broken,
                        header=hdu.header.copy(),
                        name='SCI',
                        compression_type='RICE_1',
                        quantize_level=16.0,
                        tile_shape=(1, int(hdu.data.shape[1])),
                    )
                )
            else:
                new.append(hdu.copy())
        new.writeto(path, overwrite=True)
    stats = illuminated_row_exterior_sky_stats(path)
    assert stats['ok'] is False, stats
    assert float(stats['max_abs_sky']) > 1.0e-3


def test_measure_extension_sky_prefers_floor_on_source_filled(tmp_path: Path):
    """Galaxy-filled subarrays must not take the source-biased median sky."""
    from st123.stages.mosaic.hst_drizzle import _measure_extension_sky

    rng = np.random.default_rng(1)
    data = rng.normal(2.0, 0.2, size=(256, 256)).astype(np.float32)
    # Bright galaxy core dominating the median.
    data[80:180, 80:180] += 30.0
    sky = _measure_extension_sky(data)
    assert sky is not None
    assert sky < 5.0
    assert sky == pytest.approx(2.0, abs=0.5)


def test_is_subarray_exposure_respects_false_flag(tmp_path: Path):
    """SUBARRAY=False must win over a small SCI shape heuristic."""
    from st123.stages.mosaic.hst_drizzle import _is_subarray_exposure

    path = tmp_path / 'cropped_full_flc.fits'
    prim = fits.PrimaryHDU()
    prim.header['INSTRUME'] = 'WFC3'
    prim.header['DETECTOR'] = 'UVIS'
    prim.header['SUBARRAY'] = False
    fits.HDUList(
        [
            prim,
            fits.ImageHDU(
                np.ones((512, 512), dtype=np.float32),
                name='SCI',
                header=fits.Header({'EXTVER': 1}),
            ),
        ]
    ).writeto(path)
    assert _is_subarray_exposure(path) is False


def _write_sky_frame(
    path: Path,
    *,
    shape: tuple[int, int],
    sky: float,
    subarray: bool,
    galaxy_offset: float = 0.0,
    instrument: str = 'WFC3',
    filt: str = 'F555W',
) -> None:
    rng = np.random.default_rng(0)
    sci = rng.normal(sky, 0.3, size=shape).astype(np.float32)
    if galaxy_offset:
        sci += float(galaxy_offset)
    prim = fits.PrimaryHDU()
    prim.header['INSTRUME'] = instrument
    prim.header['DETECTOR'] = 'UVIS' if instrument == 'WFC3' else 'WFC'
    prim.header['FILTER'] = filt
    prim.header['SUBARRAY'] = subarray
    fits.HDUList(
        [prim, fits.ImageHDU(sci, name='SCI', header=fits.Header({'EXTVER': 1}))]
    ).writeto(path)


def test_subtract_per_chip_sky_group_borrows_fullframe_sky(tmp_path: Path):
    """1K subarrays borrow sky from full-frame siblings in the same group."""
    from st123.stages.mosaic.hst_drizzle import subtract_per_chip_sky_group

    full = tmp_path / 'full_flc.fits'
    sub = tmp_path / 'sub_flc.fits'
    _write_sky_frame(full, shape=(400, 400), sky=10.0, subarray=False)
    _write_sky_frame(
        sub, shape=(256, 256), sky=10.0, subarray=True, galaxy_offset=40.0
    )

    reps = subtract_per_chip_sky_group([full, sub])
    by = {Path(r['path']).name: r for r in reps}
    assert by['full_flc.fits'].get('sky_override') is None
    assert by['sub_flc.fits'].get('sky_override') is not None
    assert by['sub_flc.fits']['chips'][0].get('borrowed') is True
    assert float(by['sub_flc.fits']['sky_override']) == pytest.approx(10.0, abs=1.0)
    with fits.open(sub) as hdul:
        assert hdul[0].header.get('ST123PSK') is True
        assert hdul['SCI'].header.get('ST123SBW') is True
        # After borrow, residual corner should be near the +40 galaxy offset,
        # not near zero from a locally biased ~50e- sky subtract.
        assert float(np.nanmedian(hdul['SCI'].data[:32, :32])) == pytest.approx(
            40.0, abs=2.0
        )
    with fits.open(full) as hdul:
        assert hdul['SCI'].header.get('ST123SBW') in (None, False)


def test_subtract_per_chip_sky_group_no_borrow_without_fullframe(tmp_path: Path):
    """Subarray-only groups keep a local sky (no full-frame sibling to borrow)."""
    from st123.stages.mosaic.hst_drizzle import subtract_per_chip_sky_group

    sub_a = tmp_path / 'sub_a_flc.fits'
    sub_b = tmp_path / 'sub_b_flc.fits'
    _write_sky_frame(
        sub_a, shape=(256, 256), sky=12.0, subarray=True, galaxy_offset=40.0
    )
    _write_sky_frame(
        sub_b, shape=(256, 256), sky=12.0, subarray=True, galaxy_offset=40.0
    )

    reps = subtract_per_chip_sky_group([sub_a, sub_b])
    for rep in reps:
        assert rep.get('sky_override') is None
        assert not any(c.get('borrowed') for c in rep.get('chips') or [])
        with fits.open(rep['path']) as hdul:
            assert hdul['SCI'].header.get('ST123SBW') in (None, False)


def test_repair_zero_exptime_from_expstart_expend(tmp_path: Path):
    """ACS FLCs can ship EXPTIME=0 with valid EXPSTART/EXPEND (MJD)."""
    path = tmp_path / 'acs_zero_exptime.fits'
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'ACS'
    primary.header['EXPTIME'] = 0.0
    # ~381 s
    primary.header['EXPSTART'] = 60256.96379241
    primary.header['EXPEND'] = 60256.96820280
    sci = fits.ImageHDU(np.ones((8, 8), dtype=np.float32), name='SCI')
    fits.HDUList([primary, sci]).writeto(path)

    with fits.open(path, mode='update') as hdul:
        repaired = _repair_zero_exptime(hdul)
        hdul.flush()
    assert repaired is not None
    assert 380.0 < repaired < 382.0
    assert 380.0 < float(fits.getval(path, 'EXPTIME')) < 382.0
    assert 380.0 < _header_exptime(path) < 382.0


def test_assert_drizzle_product_nonempty_rejects_naxis0(tmp_path: Path):
    path = tmp_path / 'empty_drc.fits'
    primary = fits.PrimaryHDU()
    primary.header['EXPTIME'] = 0.0
    sci = fits.ImageHDU(name='SCI')  # NAXIS=0 / no data
    fits.HDUList([primary, sci]).writeto(path)
    try:
        _assert_drizzle_product_nonempty(path)
        raised = False
    except RuntimeError:
        raised = True
    assert raised


def test_shared_stamp_uses_stamp_scale_not_instrument_default():
    """ACS vs WFC3 must not get different NAXIS on the same shared stamp."""
    from astropy.wcs import WCS

    from st123.stages.mosaic.hst_drizzle import (
        _default_final_scale,
        _pixel_scale_arcsec_from_wcs,
        build_boxed_drizzle_wcs,
    )

    stamp = WCS(naxis=2)
    stamp.wcs.crpix = [200.5, 200.5]
    stamp.wcs.cd = [[-0.04 / 3600.0, 0.0], [0.0, 0.04 / 3600.0]]
    stamp.wcs.crval = [140.27, 64.25]
    stamp.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    stamp.pixel_shape = (400, 400)
    stamp._naxis = [400, 400]
    stamp_scale = _pixel_scale_arcsec_from_wcs(stamp)
    assert stamp_scale == pytest.approx(0.04, rel=0.01)
    # Bug: ACS default 0.05" rescaled the stamp to a coarser grid.
    acs_default = float(_default_final_scale('acs') or 0.05)
    hdr_bad, _ = build_boxed_drizzle_wcs(stamp, acs_default)
    hdr_good, _ = build_boxed_drizzle_wcs(stamp, stamp_scale)
    assert int(hdr_bad['NAXIS1']) != int(hdr_good['NAXIS1'])
    assert int(hdr_good['NAXIS1']) == 400
    assert _pixel_scale_arcsec_from_wcs(hdr_good) == pytest.approx(
        stamp_scale, rel=0.01
    )


def test_astrodrizzle_wcs_kwargs_from_shared_box():
    """Boxed HST drizzle must pin final_* geometry to the shared stamp."""
    from astropy.wcs import WCS

    from st123.stages.mosaic.hst_drizzle import (
        _wcs_orientat_deg,
        astrodrizzle_wcs_kwargs_from_header,
        build_boxed_drizzle_wcs,
        recenter_wcs_on_array,
    )
    from st123.stages.mosaic.mosaic import slice_box_wcs
    import shapely

    group = WCS(naxis=2)
    group.wcs.crpix = [500.0, 500.0]
    group.wcs.cdelt = [-0.031 / 3600.0, 0.031 / 3600.0]
    group.wcs.crval = [185.742, 15.830]
    group.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    group.pixel_shape = (1000, 1000)
    group._naxis = [1000, 1000]
    bbox = shapely.box(100, 200, 400, 500)
    box_wcs = slice_box_wcs(group, bbox)
    hdr, out_wcs = build_boxed_drizzle_wcs(box_wcs, 0.05)
    kwargs = astrodrizzle_wcs_kwargs_from_header(hdr)
    nx, ny = int(hdr['NAXIS1']), int(hdr['NAXIS2'])
    assert kwargs['final_wcs'] is True
    assert kwargs['final_outnx'] == nx
    assert kwargs['final_outny'] == ny
    assert kwargs['final_scale'] == pytest.approx(0.05, rel=0.05)
    # CRPIX must sit on the array (not a group-level exterior CRPIX).
    assert 1.0 <= float(kwargs['final_crpix1']) <= nx
    assert 1.0 <= float(kwargs['final_crpix2']) <= ny
    assert kwargs['final_crpix1'] == pytest.approx((nx + 1) * 0.5)
    assert kwargs['final_crpix2'] == pytest.approx((ny + 1) * 0.5)
    assert kwargs['final_ra'] == pytest.approx(float(out_wcs.wcs.crval[0]))
    assert kwargs['final_dec'] == pytest.approx(float(out_wcs.wcs.crval[1]))
    assert kwargs['final_rot'] == pytest.approx(_wcs_orientat_deg(out_wcs))
    recentered = recenter_wcs_on_array(out_wcs)
    fp0 = np.asarray(out_wcs.calc_footprint(center=False), dtype=float)
    fp1 = np.asarray(recentered.calc_footprint(center=False), dtype=float)
    assert np.allclose(fp0, fp1, atol=1e-8)


def test_filter_frames_overlapping_box_drops_nonoverlap(tmp_path: Path):
    from astropy.wcs import WCS

    from st123.stages.mosaic.mosaic import filter_frames_overlapping_box
    import shapely

    def _write(path: Path, ra: float, dec: float) -> Path:
        primary = fits.PrimaryHDU()
        primary.header['INSTRUME'] = 'ACS'
        sci = fits.ImageHDU(np.ones((32, 32), dtype=np.float32), name='SCI')
        sci.header['CRPIX1'] = 16.0
        sci.header['CRPIX2'] = 16.0
        sci.header['CRVAL1'] = ra
        sci.header['CRVAL2'] = dec
        sci.header['CDELT1'] = -0.05 / 3600.0
        sci.header['CDELT2'] = 0.05 / 3600.0
        sci.header['CTYPE1'] = 'RA---TAN'
        sci.header['CTYPE2'] = 'DEC--TAN'
        fits.HDUList([primary, sci]).writeto(path)
        return path

    inside = _write(tmp_path / 'in_jhat.fits', 185.742, 15.830)
    outside = _write(tmp_path / 'out_jhat.fits', 185.80, 15.90)
    group = WCS(naxis=2)
    group.wcs.crpix = [100.0, 100.0]
    group.wcs.cdelt = [-0.05 / 3600.0, 0.05 / 3600.0]
    group.wcs.crval = [185.742, 15.830]
    group.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    group.pixel_shape = (200, 200)
    group._naxis = [200, 200]
    # Pixel box around the CRVAL pointing.
    bbox = shapely.box(50, 50, 150, 150)
    kept = filter_frames_overlapping_box(
        [inside, outside], bbox, mosaic_wcs=group, min_overlap=0.01
    )
    assert str(inside) in kept
    assert str(outside) not in kept


def test_drop_catastrophic_jhat_frames(tmp_path: Path):
    from st123.stages.mosaic.hst_drizzle import _drop_catastrophic_jhat_frames

    good = tmp_path / 'good_jhat.fits'
    bad = tmp_path / 'bad_jhat.fits'
    for p, disp, ncal in ((good, 0.012, 460), (bad, 0.316, 16)):
        hdu = fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32))
        hdu.header['JWDISPD'] = disp
        hdu.header['JWNCAL'] = ncal
        hdu.writeto(p)
    kept, rejected = _drop_catastrophic_jhat_frames([good, bad])
    assert kept == [good.resolve()]
    assert len(rejected) == 1
    assert 'catastrophic' in rejected[0]['error']


def test_reject_catastrophic_l3_coadds(tmp_path: Path):
    from st123.stages.mosaic.hst_drizzle import _reject_catastrophic_l3_coadds

    good = tmp_path / 'coadd_0_0_acs_f814w_drc.fits'
    bad = tmp_path / 'coadd_0_0_acs_f606w_drc.fits'
    good.write_bytes(b'good')
    bad.write_bytes(b'bad')
    results = [
        {
            'status': 'ok',
            'instrument': 'acs',
            'filter': 'f814w',
            'output': str(good),
        },
        {
            'status': 'ok',
            'instrument': 'acs',
            'filter': 'f606w',
            'output': str(bad),
        },
    ]
    qa = {
        'ok': False,
        'pairs': [
            {
                'a': good.name,
                'b': bad.name,
                'ok': False,
                'n_match': 0,
            }
        ],
    }
    dropped = _reject_catastrophic_l3_coadds(
        results, qa, abs_ref_name=good.name
    )
    # Keep-all clinic policy: flag isolated coadds, do not sideline.
    assert dropped == []
    assert results[0]['status'] == 'ok'
    assert results[1]['status'] == 'ok'
    assert results[1].get('l3_isolated_kept') is True
    assert bad.is_file()
    assert not Path(str(bad).replace('.fits', '.rejected.fits')).is_file()


def test_best_ok_coadd_record_prefers_wfc3_over_wfpc2_uv(tmp_path: Path):
    from st123.stages.mosaic.hst_drizzle import _best_ok_coadd_record

    records = [
        {
            'status': 'ok',
            'instrument': 'wfpc2',
            'filter': 'f255w',
            'output': str(tmp_path / 'coadd_0_0_wfpc2_f255w_drz.fits'),
        },
        {
            'status': 'ok',
            'instrument': 'wfc3',
            'filter': 'f814w',
            'output': str(tmp_path / 'coadd_0_0_wfc3_f814w_drc.fits'),
        },
        {
            'status': 'failed',
            'instrument': 'wfc3',
            'filter': 'f225w',
            'output': str(tmp_path / 'coadd_0_0_wfc3_f225w_drc.rejected.fits'),
        },
    ]
    for rec in records:
        Path(rec['output']).write_text(rec['filter'])
    best = _best_ok_coadd_record(records)
    assert best['filter'] == 'f814w'


def test_unify_or_keep_coadds_survives_lookup_error():
    from st123.stages.mosaic import hst_drizzle as drizzle

    ok = [
        {
            'status': 'ok',
            'instrument': 'wfc3',
            'filter': 'f814w',
            'output': '/tmp/coadd_0_0_wfc3_f814w_drc.fits',
        }
    ]

    def _boom(*_args, **_kwargs):
        raise KeyError("Extension ('D2IMARR', 2.0) not found.")

    original = drizzle.unify_hst_astrometric_frame
    drizzle.unify_hst_astrometric_frame = _boom
    try:
        report = drizzle._unify_or_keep_coadds(
            ok=ok,
            out=Path('/tmp'),
            group_id=0,
            box_id=0,
            num_cores=1,
            final_pixfrac=0.8,
            final_scale=None,
            preferred_abs_ref=None,
            output_wcs=None,
            assume_aligned=True,
            final_qa={'ok': False},
            reason='assume_aligned_qa_failed',
        )
    finally:
        drizzle.unify_hst_astrometric_frame = original
    assert report['ok'] is True
    assert 'D2IMARR' in str(report.get('error') or '')
    assert report['reason'].startswith('unify_raised')


def _write_multi_ext_with_d2im(path: Path, *, crval1: float = 150.0) -> Path:
    """Minimal 2-SCI HST-like FITS with D2IMARR EXTVER 1..4 resolvable."""
    primary = fits.PrimaryHDU()
    primary.header['TELESCOP'] = 'HST'
    primary.header['INSTRUME'] = 'WFC3'
    hdus = [primary]
    for sci_ver, d2_a, d2_b in ((1, 1, 2), (2, 3, 4)):
        sci = fits.ImageHDU(
            np.ones((8, 8), dtype=np.float32),
            name='SCI',
        )
        sci.header['EXTVER'] = sci_ver
        sci.header['CRVAL1'] = crval1
        sci.header['CRVAL2'] = -10.0
        sci.header['CRPIX1'] = 4.0
        sci.header['CRPIX2'] = 4.0
        sci.header['CD1_1'] = -1.0e-4
        sci.header['CD1_2'] = 0.0
        sci.header['CD2_1'] = 0.0
        sci.header['CD2_2'] = 1.0e-4
        sci.header['CTYPE1'] = 'RA---TAN'
        sci.header['CTYPE2'] = 'DEC--TAN'
        sci.header['D2IMDIS1'] = 'LOOKUP'
        sci.header['D2IM1.EXTVER'] = float(d2_a)
        sci.header['D2IM1.NAXES'] = 2.0
        sci.header['D2IMDIS2'] = 'LOOKUP'
        sci.header['D2IM2.EXTVER'] = float(d2_b)
        sci.header['D2IM2.NAXES'] = 2.0
        hdus.append(sci)
    for ver in (1, 2, 3, 4):
        d2 = fits.ImageHDU(
            np.zeros((4, 4), dtype=np.float32),
            name='D2IMARR',
        )
        d2.header['EXTVER'] = ver
        hdus.append(d2)
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path


def test_apply_sky_shift_preserves_d2imarr_extvers(tmp_path: Path):
    from st123.stages.mosaic.hst_drizzle import apply_sky_shift_to_fits

    path = _write_multi_ext_with_d2im(tmp_path / 'frame_jhat.fits')
    n = apply_sky_shift_to_fits(path, 1.0 / 3600.0, -0.5 / 3600.0)
    assert n == 2
    with fits.open(path) as hdul:
        d2_vers = sorted(
            int(h.header['EXTVER'])
            for h in hdul
            if h.name == 'D2IMARR'
        )
        assert d2_vers == [1, 2, 3, 4]
        assert float(hdul['SCI', 1].header['CRVAL1']) == pytest.approx(
            150.0 + 1.0 / 3600.0
        )



def test_restore_hst_lookup_tables_repairs_collapsed_d2im(tmp_path: Path):
    from astropy.wcs import WCS

    from st123.datamodels.hst import (
        hst_lookup_tables_resolvable,
        restore_hst_lookup_tables,
    )

    raw = _write_multi_ext_with_d2im(tmp_path / 'raw_flc.fits')
    jhat = tmp_path / 'frame_jhat.fits'
    import shutil
    shutil.copy2(raw, jhat)
    with fits.open(jhat, mode='update') as hdul:
        idxs = [i for i, h in enumerate(hdul) if h.name == 'D2IMARR']
        for i in reversed(idxs):
            del hdul[i]
        collapsed = fits.ImageHDU(
            np.zeros((4, 4), dtype=np.float32),
            name='D2IMARR',
        )
        hdul.append(collapsed)
        hdul.flush()
        assert hst_lookup_tables_resolvable(hdul) is False
    n = restore_hst_lookup_tables(jhat, source=raw)
    assert n == 4
    with fits.open(jhat) as hdul:
        assert hst_lookup_tables_resolvable(hdul) is True
        vers = sorted(
            int(h.header['EXTVER']) for h in hdul if h.name == 'D2IMARR'
        )
        assert vers == [1, 2, 3, 4]


def test_apply_sky_shift_refuses_broken_d2imarr(tmp_path: Path):
    from st123.stages.mosaic.hst_drizzle import apply_sky_shift_to_fits

    path = _write_multi_ext_with_d2im(tmp_path / 'broken_jhat.fits')
    with fits.open(path, mode='update') as hdul:
        # Collapse lookup tables the way a bad JHAT write can.
        idxs = [i for i, h in enumerate(hdul) if h.name == 'D2IMARR']
        for i in reversed(idxs):
            del hdul[i]
        collapsed = fits.ImageHDU(
            np.zeros((4, 4), dtype=np.float32),
            name='D2IMARR',
        )
        # EXTVER deliberately missing -- SCI still references 1..4.
        hdul.append(collapsed)
        hdul.flush()
    with pytest.raises(KeyError, match='D2IMARR'):
        apply_sky_shift_to_fits(path, 1.0 / 3600.0, 0.0)


def test_unify_refuses_huge_smooth_peak_apply(tmp_path: Path, monkeypatch):
    """Optical smooth_peak ~100\" must not be written into L2 CRVALs."""
    from st123.stages.mosaic import hst_drizzle as drizzle

    abs_ref = tmp_path / 'coadd_wfc3_f625w_drc.fits'
    mover = tmp_path / 'coadd_wfc3_f438w_drc.fits'
    frame = tmp_path / 'frame_f438w_jhat.fits'
    _write_multi_ext_with_d2im(frame, crval1=150.0)
    for p in (abs_ref, mover):
        sci = fits.ImageHDU(np.ones((16, 16), dtype=np.float32), name='SCI')
        sci.header['CRVAL1'] = 150.0
        sci.header['CRVAL2'] = -10.0
        sci.header['CRPIX1'] = 8.0
        sci.header['CRPIX2'] = 8.0
        sci.header['CD1_1'] = -1.0e-4
        sci.header['CD2_2'] = 1.0e-4
        sci.header['CTYPE1'] = 'RA---TAN'
        sci.header['CTYPE2'] = 'DEC--TAN'
        fits.HDUList([fits.PrimaryHDU(), sci]).writeto(p, overwrite=True)

    crval1_before = float(fits.getheader(frame, extname='SCI')['CRVAL1'])

    huge = {
        'ok': True,
        'method': 'smooth_peak',
        'abs_arcsec': 208.0,
        'dra_arcsec': 208.0,
        'ddec_arcsec': 0.0,
        'dra_deg': 208.0 / 3600.0,
        'ddec_deg': 0.0,
        'n_match': 1,
    }
    refused_multi = {'ok': False, 'abs_arcsec': None}

    monkeypatch.setattr(
        drizzle,
        '_pick_coadd_abs_ref',
        lambda *_a, **_k: abs_ref.resolve(),
    )

    import st123.stages.alignment.hst_jhat as hj

    monkeypatch.setattr(
        hj,
        'measure_hst_sky_offset_smooth_peak',
        lambda *_a, **_k: dict(huge),
    )
    monkeypatch.setattr(
        hj,
        'measure_hst_sky_offset_multi_peak',
        lambda *_a, **_k: dict(refused_multi),
    )
    monkeypatch.setattr(
        hj,
        'measure_hst_sky_offset_image_xcorr',
        lambda *_a, **_k: dict(huge),
    )
    monkeypatch.setattr(
        hj,
        'arbitrate_hst_l3_sky_offset',
        lambda *_a, **_k: dict(huge),
    )
    monkeypatch.setattr(
        hj,
        'measure_hst_sky_offset_2dhist',
        lambda *_a, **_k: {'ok': False},
    )
    monkeypatch.setattr(
        hj,
        '_count_colocated_smoothed_peaks',
        lambda *_a, **_k: 0,
    )
    monkeypatch.setattr(
        hj,
        'validate_hst_coadds_alignment',
        lambda *_a, **_k: {'ok': True, 'max_abs_arcsec': 0.0, 'n_coadds': 2},
    )

    records = [
        {
            'status': 'ok',
            'instrument': 'wfc3',
            'filter': 'f625w',
            'output': str(abs_ref),
            'frames': [],
        },
        {
            'status': 'ok',
            'instrument': 'wfc3',
            'filter': 'f438w',
            'output': str(mover),
            'frames': [str(frame)],
        },
    ]
    report = drizzle.unify_hst_astrometric_frame(
        records,
        outdir=tmp_path / 'unify',
        remosaic=False,
        max_iters=1,
    )
    groups = report.get('groups') or []
    assert groups, report
    mover_rows = [
        r
        for r in groups
        if Path(r.get('coadd', '')).name == mover.name
    ]
    assert mover_rows, groups
    measure = mover_rows[0].get('measure') or {}
    assert measure.get('ok') is False
    assert measure.get('method') in (
        'image_lock_refused',
        'uv_image_refused',
    )
    assert mover_rows[0].get('applied') is False
    crval1_after = float(fits.getheader(frame, extname='SCI')['CRVAL1'])
    assert crval1_after == pytest.approx(crval1_before)
