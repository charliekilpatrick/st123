"""Regression: compressed L2/L3 FITS products must open in SAOImageDS9."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from st123.datamodels.instrument import InstrumentDataModel
from st123.utils.ds9_fits import assert_ds9_parseable, find_ds9, find_xvfb


pytestmark = pytest.mark.skipif(
    find_ds9() is None,
    reason='ds9 not installed (set ST123_DS9 or conda install ds9)',
)


def _require_display_or_xvfb() -> None:
    import os

    if (os.environ.get('DISPLAY') or '').strip():
        return
    if find_xvfb() is None:
        pytest.skip('No DISPLAY and no Xvfb (set ST123_XVFB or install xvfb)')


def _l3_hdul(ny: int = 96, nx: int = 128) -> fits.HDUList:
    sky = -4.12e-4
    sci = np.full((ny, nx), sky, dtype=np.float32)
    wht = np.zeros((ny, nx), dtype=np.float32)
    ctx = np.zeros((ny, nx), dtype=np.int32)
    dq = np.ones((ny, nx), dtype=np.int16)
    sci[20:70, 30:90] = 1.0
    sci[35:55, 45:75] = 40.0
    wht[20:70, 30:90] = 200.0
    ctx[20:70, 30:90] = 1
    dq[20:70, 30:90] = 0
    prim = fits.PrimaryHDU()
    prim.header['ST123CSY'] = sky
    return fits.HDUList(
        [
            prim,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
            fits.ImageHDU(dq, name='DQ'),
        ]
    )


def _l2_hdul(ny: int = 64, nx: int = 64) -> fits.HDUList:
    """Minimal calibrated-frame MEF (SCI / ERR / DQ)."""
    sci = np.full((ny, nx), 11.5, dtype=np.float32)
    sci[10:40, 10:40] = 80.0
    err = np.full((ny, nx), 0.2, dtype=np.float32)
    dq = np.zeros((ny, nx), dtype=np.int16)
    dq[0, :] = 1
    prim = fits.PrimaryHDU()
    prim.header['INSTRUME'] = 'WFC3'
    prim.header['FILTER'] = 'F555W'
    return fits.HDUList(
        [
            prim,
            fits.ImageHDU(sci, name='SCI', header=fits.Header({'EXTVER': 1})),
            fits.ImageHDU(err, name='ERR', header=fits.Header({'EXTVER': 1})),
            fits.ImageHDU(dq, name='DQ', header=fits.Header({'EXTVER': 1})),
        ]
    )


def test_l3_compressed_product_opens_in_ds9(tmp_path: Path):
    _require_display_or_xvfb()
    path = tmp_path / 'coadd_0_0_wfc3_f300x_drc.fits'
    InstrumentDataModel.write_l3_fits(path, _l3_hdul(), overwrite=True)
    with fits.open(path) as hdul:
        assert isinstance(hdul['SCI'], fits.CompImageHDU)
        assert hdul['SCI'].compression_type == 'RICE_1'
        assert isinstance(hdul['WHT'], fits.CompImageHDU)
    summary = assert_ds9_parseable(path)
    assert summary['png_bytes'] >= 32


def test_l2_compressed_product_opens_in_ds9(tmp_path: Path):
    _require_display_or_xvfb()
    path = tmp_path / 'iex614rzq_jhat.fits'
    InstrumentDataModel.write_l2_fits(path, _l2_hdul(), overwrite=True)
    with fits.open(path) as hdul:
        assert isinstance(hdul['SCI'], fits.CompImageHDU)
        assert hdul['SCI'].compression_type == 'RICE_1'
        assert isinstance(hdul['DQ'], fits.CompImageHDU)
        assert hdul[0].header.get('ST123LVL') == 'L2'
    summary = assert_ds9_parseable(path)
    assert summary['png_bytes'] >= 32


def test_ds9_rejects_illegal_zbitpix(tmp_path: Path):
    """Guard: intentionally broken CompImageHDU must not look parseable."""
    _require_display_or_xvfb()
    path = tmp_path / 'bad_zbitpix.fits'
    data = np.random.default_rng(0).normal(size=(48, 48)).astype(np.float32)
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.CompImageHDU(
                data,
                name='SCI',
                compression_type='RICE_1',
                quantize_level=16.0,
                tile_shape=(16, 16),
            ),
        ]
    ).writeto(path, overwrite=True)
    with fits.open(path, mode='update', disable_image_compression=True) as hdul:
        hdul['SCI'].header['ZBITPIX'] = 3
        hdul.flush()
    with pytest.raises(RuntimeError, match='timed out|illegal bytepix|PNG'):
        assert_ds9_parseable(path, timeout_s=12.0)
