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
    cov = wht0 > 0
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
        # Covered SCI close under Rice; uncovered forced to exact 0.
        assert np.allclose(out['SCI'].data[cov], sci0[cov], rtol=0.05, atol=0.05)
        assert np.all(out['SCI'].data[~cov] == 0.0)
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
    assert InstrumentDataModel.L2_COMPRESS is True
    assert HSTDataModel.L3_COMPRESS is True
    assert InstrumentDataModel.L3_COMPRESSION_TYPE == 'RICE_1'
    assert InstrumentDataModel.L3_SCI_COMPRESSION_TYPE == 'RICE_1'
    assert float(InstrumentDataModel.L3_SCI_QUANTIZE_LEVEL) == 16.0


def test_write_l3_fits_sci_uses_rice_with_zero_exterior(tmp_path: Path):
    """SCI Rice + zero uncovered -- GZIP hangs ds9 on large coadds."""
    path = tmp_path / 'coadd_0_0_wfc3_f300x_drc.fits'
    InstrumentDataModel.write_l3_fits(path, _sparse_coadd_hdul(), overwrite=True)
    with fits.open(path) as hdul:
        assert isinstance(hdul['SCI'], fits.CompImageHDU)
        assert hdul['SCI'].compression_type == 'RICE_1'
        assert isinstance(hdul['WHT'], fits.CompImageHDU)
        assert hdul['WHT'].compression_type == 'RICE_1'
        assert hdul[0].header.get('ST123SCC') == 'RICE_1'
        wht = np.asarray(hdul['WHT'].data)
        sci = np.asarray(hdul['SCI'].data)
        assert np.all(sci[wht <= 0] == 0.0)


def test_production_sci_codec_is_rice_not_gzip():
    """Large float GZIP CompImageHDUs hang Fitsy++; production SCI stays Rice."""
    assert InstrumentDataModel.L3_SCI_COMPRESSION_TYPE == 'RICE_1'
    assert InstrumentDataModel.L3_COMPRESSION_TYPE == 'RICE_1'
    assert float(InstrumentDataModel.L3_SCI_QUANTIZE_LEVEL) == 16.0


def test_zero_uncovered_sci_for_compress_forces_exact_zeros():
    hdul = _sparse_coadd_hdul()
    # Leave a non-zero pedestal on uncovered pixels (the band failure mode).
    sci = np.asarray(hdul['SCI'].data)
    wht = np.asarray(hdul['WHT'].data)
    sci[wht <= 0] = -4.12e-4
    out = InstrumentDataModel.zero_uncovered_sci_for_compress(hdul)
    sci2 = np.asarray(out['SCI'].data)
    wht2 = np.asarray(out['WHT'].data)
    assert np.all(sci2[wht2 <= 0] == 0.0)
    assert np.allclose(sci2[wht2 > 0], sci[wht > 0])


def test_zero_uncovered_preserves_inpaint_sci():
    """Bright-core cosmetic fills keep SCI when WHT=0 and DQ inpaint is set."""
    hdul = _sparse_coadd_hdul()
    sci = np.asarray(hdul['SCI'].data)
    wht = np.asarray(hdul['WHT'].data)
    dq = np.asarray(hdul['DQ'].data)
    # Exterior pedestal (must zero) vs inpaint hole (must keep).
    sci[wht <= 0] = -4.12e-4
    sci[10, 10] = 12.5
    wht[10, 10] = 0.0
    dq[10, 10] = HSTDataModel.L3_DQ_INPAINT
    hdul['SCI'].data = sci
    hdul['WHT'].data = wht
    hdul['DQ'].data = dq
    out = InstrumentDataModel.zero_uncovered_sci_for_compress(hdul)
    sci2 = np.asarray(out['SCI'].data)
    assert float(sci2[10, 10]) == pytest.approx(12.5, abs=1e-5)
    ext = (np.asarray(out['WHT'].data) <= 0) & (
        (np.asarray(out['DQ'].data) & HSTDataModel.L3_DQ_INPAINT) == 0
    )
    assert np.all(sci2[ext] == 0.0)


def test_compress_image_hdu_clamps_tiles_to_array_shape():
    """ZTILE > NAXIS makes single-tile GZIP floats that hang Fitsy++/ds9."""
    sci = fits.ImageHDU(np.zeros((96, 128), dtype=np.float32), name='SCI')
    out = InstrumentDataModel.compress_image_hdu(
        sci, compression_type='GZIP_1', quantize_level=0.0, tile_shape=(256, 256)
    )
    assert isinstance(out, fits.CompImageHDU)
    assert tuple(out.tile_shape) == (96, 128)


def test_compress_l3_file_rewrites_gzip_sci_to_rice(tmp_path: Path):
    """Legacy GZIP SCI products must be rewritten to Rice for ds9."""
    path = tmp_path / 'coadd_legacy_gzip_sci.fits'
    hdul = _sparse_coadd_hdul()
    out = fits.HDUList([fits.PrimaryHDU()])
    out.append(
        fits.CompImageHDU(
            data=np.asarray(hdul['SCI'].data),
            name='SCI',
            compression_type='GZIP_1',
            quantize_level=0.0,
            tile_shape=(32, 32),
        )
    )
    out.append(
        fits.CompImageHDU(
            data=np.asarray(hdul['WHT'].data),
            name='WHT',
            compression_type='RICE_1',
            quantize_level=16.0,
            tile_shape=(32, 32),
        )
    )
    out.writeto(path, overwrite=True)
    summary = HSTDataModel.compress_l3_file(path)
    assert summary['skipped'] is False
    with fits.open(path) as rewritten:
        assert isinstance(rewritten['SCI'], fits.CompImageHDU)
        assert rewritten['SCI'].compression_type == 'RICE_1'
        assert rewritten[0].header.get('ST123SCC') == 'RICE_1'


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
