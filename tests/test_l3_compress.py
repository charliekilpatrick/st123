"""L3 coadd CompImageHDU compression (InstrumentDataModel.write_l3_fits)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from st123.datamodels.hst.hst import HSTDataModel
from st123.datamodels.instrument import InstrumentDataModel


def _sparse_coadd_hdul(ny: int = 64, nx: int = 64, *, cov_frac: float = 0.05) -> fits.HDUList:
    rng = np.random.default_rng(0)
    sci = np.full((ny, nx), 0.005, dtype=np.float32)
    wht = np.zeros((ny, nx), dtype=np.float32)
    ctx = np.zeros((ny, nx), dtype=np.int32)
    dq = np.ones((ny, nx), dtype=np.int16)
    n_cov = max(1, int(ny * nx * cov_frac))
    yy = rng.integers(0, ny, size=n_cov)
    xx = rng.integers(0, nx, size=n_cov)
    sci[yy, xx] = rng.normal(1.0, 0.1, size=n_cov).astype(np.float32)
    wht[yy, xx] = 10.0
    ctx[yy, xx] = 1
    dq[yy, xx] = 0
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'ACS'
    primary.header['FILTER'] = 'F435W'
    return fits.HDUList(
        [
            primary,
            fits.ImageHDU(sci, name='SCI'),
            fits.ImageHDU(wht, name='WHT'),
            fits.ImageHDU(ctx, name='CTX'),
            fits.ImageHDU(dq, name='DQ'),
        ]
    )


def test_write_l3_fits_compresses_and_roundtrips(tmp_path: Path):
    hdul = _sparse_coadd_hdul()
    sci0 = np.asarray(hdul['SCI'].data).copy()
    wht0 = np.asarray(hdul['WHT'].data).copy()
    path = tmp_path / 'coadd_0_0_acs_f435w_drc.fits'
    InstrumentDataModel.write_l3_fits(path, hdul, overwrite=True)
    raw = tmp_path / 'raw.fits'
    hdul.writeto(raw, overwrite=True)
    assert path.stat().st_size < raw.stat().st_size
    with fits.open(path) as out:
        assert out[0].header.get('ST123CMP') is True
        assert isinstance(out['SCI'], fits.CompImageHDU)
        assert isinstance(out['WHT'], fits.CompImageHDU)
        assert isinstance(out['CTX'], fits.CompImageHDU)
        assert isinstance(out['DQ'], fits.CompImageHDU)
        # Quantized float SCI: close, not bit-identical.
        assert np.allclose(out['SCI'].data, sci0, rtol=0.05, atol=0.05)
        assert np.allclose(out['WHT'].data, wht0, rtol=0.05, atol=0.05)
        assert np.array_equal(out['CTX'].data, hdul['CTX'].data)
        assert np.array_equal(out['DQ'].data, hdul['DQ'].data)


def test_compress_l3_file_skips_when_already_compressed(tmp_path: Path):
    path = tmp_path / 'coadd_0_0_acs_f435w_drc.fits'
    InstrumentDataModel.write_l3_fits(path, _sparse_coadd_hdul(), overwrite=True)
    first = path.stat().st_size
    summary = HSTDataModel.compress_l3_file(path)
    assert summary['skipped'] is True
    assert path.stat().st_size == first


def test_l3_compress_default_true():
    assert InstrumentDataModel.L3_COMPRESS is True
    assert HSTDataModel.L3_COMPRESS is True
    assert InstrumentDataModel.L3_COMPRESSION_TYPE == 'RICE_1'


def test_write_l3_fits_can_disable_compression(tmp_path: Path):
    path = tmp_path / 'coadd_plain.fits'
    InstrumentDataModel.write_l3_fits(
        path, _sparse_coadd_hdul(), overwrite=True, compress=False
    )
    with fits.open(path) as hdul:
        assert not any(isinstance(h, fits.CompImageHDU) for h in hdul)
        assert hdul[0].header.get('ST123CMP') is None


def test_decompress_l3_file_expands_compimage(tmp_path: Path):
    path = tmp_path / 'coadd_0_0_acs_f435w_drc.fits'
    InstrumentDataModel.write_l3_fits(path, _sparse_coadd_hdul(), overwrite=True)
    with fits.open(path) as hdul:
        assert isinstance(hdul['SCI'], fits.CompImageHDU)
        sci0 = np.asarray(hdul['SCI'].data).copy()
    summary = InstrumentDataModel.decompress_l3_file(path)
    assert summary['skipped'] is False
    with fits.open(path) as hdul:
        assert not any(isinstance(h, fits.CompImageHDU) for h in hdul)
        assert isinstance(hdul['SCI'], fits.ImageHDU)
        assert hdul[0].header.get('ST123CMP') is None
        assert np.allclose(hdul['SCI'].data, sci0, rtol=0.05, atol=0.05)
    again = InstrumentDataModel.decompress_l3_file(path)
    assert again['skipped'] is True
    assert again['reason'] == 'not_compressed'
