"""Tests for WCS-accurate rigid transforms and hub L3 input capping."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from st123.stages.alignment.wcs_shift import (
    apply_crval_shift_to_fits,
    apply_sky_translation,
    guess_offset_to_sky_deg,
    pixel_offset_to_sky_deg,
    select_hub_l3_inputs,
)


def _write_tan_fits(path: Path, *, crval1: float = 185.0, crval2: float = 15.0) -> None:
    hdu = fits.PrimaryHDU(np.zeros((64, 64), dtype=np.float32))
    hdu.header['CRVAL1'] = crval1
    hdu.header['CRVAL2'] = crval2
    hdu.header['CRPIX1'] = 32.5
    hdu.header['CRPIX2'] = 32.5
    hdu.header['CD1_1'] = -1.0e-4  # 0.36 "/pix
    hdu.header['CD1_2'] = 0.0
    hdu.header['CD2_1'] = 0.0
    hdu.header['CD2_2'] = 1.0e-4
    hdu.header['CTYPE1'] = 'RA---TAN'
    hdu.header['CTYPE2'] = 'DEC--TAN'
    hdu.writeto(path, overwrite=True)


def test_pixel_offset_to_sky_matches_wcs(tmp_path: Path) -> None:
    path = tmp_path / 'tan.fits'
    _write_tan_fits(path)
    dx, dy = 10.0, -4.0
    dra, ddec = pixel_offset_to_sky_deg(path, dx, dy)
    wcs = WCS(fits.getheader(path))
    x0 = float(wcs.wcs.crpix[0]) - 1.0
    y0 = float(wcs.wcs.crpix[1]) - 1.0
    ra0, dec0 = wcs.pixel_to_world_values(x0, y0)
    ra1, dec1 = wcs.pixel_to_world_values(x0 + dx, y0 + dy)
    assert dra == pytest.approx(float(ra1 - ra0), rel=0, abs=1e-12)
    assert ddec == pytest.approx(float(dec1 - dec0), rel=0, abs=1e-12)
    # Differs from fixed 0.031" TAN used historically for NIRCam short.
    tan_dra, tan_ddec = guess_offset_to_sky_deg((dx, dy), pixel_scale_arcsec=0.031)
    assert abs(dra - tan_dra) > 1e-7


def test_guess_offset_uses_wcs_path(tmp_path: Path) -> None:
    path = tmp_path / 'tan.fits'
    _write_tan_fits(path)
    a = guess_offset_to_sky_deg((5.0, 2.0), wcs_path=path)
    b = pixel_offset_to_sky_deg(path, 5.0, 2.0)
    assert a == pytest.approx(b)


def test_apply_crval_shift(tmp_path: Path) -> None:
    path = tmp_path / 'tan.fits'
    _write_tan_fits(path, crval1=10.0, crval2=20.0)
    n = apply_crval_shift_to_fits(path, 0.001, -0.002)
    assert n >= 1
    with fits.open(path) as hdul:
        assert hdul[0].header['CRVAL1'] == pytest.approx(10.001)
        assert hdul[0].header['CRVAL2'] == pytest.approx(19.998)


def test_apply_sky_translation_crval_fallback(tmp_path: Path) -> None:
    path = tmp_path / 'tan.fits'
    _write_tan_fits(path)
    os.environ['ST123_GWCS_SHIFT'] = '0'
    try:
        status = apply_sky_translation(path, 0.01, 0.02, prefer_gwcs=False)
    finally:
        os.environ.pop('ST123_GWCS_SHIFT', None)
    assert status['ok']
    assert status['method'] == 'crval'


def test_select_hub_l3_inputs_caps_deterministically() -> None:
    paths = [f'/tmp/frame_{i:03d}_jhat.fits' for i in range(20)]
    out = select_hub_l3_inputs(paths, max_frames=5)
    assert len(out) == 5
    assert out == select_hub_l3_inputs(paths, max_frames=5)
    assert select_hub_l3_inputs(paths, max_frames=None) == paths
    assert select_hub_l3_inputs(paths, max_frames=100) == paths


@pytest.mark.skipif(
    not Path('/data/ckilpatrick/sn2019ehk/reduction/jhat_jwst').is_dir()
    and not Path('/data/ckilpatrick/sn2019ehk/reduction/jhat').is_dir(),
    reason='sn2019ehk JHAT products not on disk',
)
def test_gwcs_shift_on_real_jhat(tmp_path: Path) -> None:
    """Thorough GWCS probe on a real NIRCam JHAT before full pipeline use."""
    roots = [
        Path('/data/ckilpatrick/sn2019ehk/reduction/jhat_jwst'),
        Path('/data/ckilpatrick/sn2019ehk/reduction/jhat'),
    ]
    src = None
    for root in roots:
        if root.is_dir():
            hits = sorted(root.glob('*_jhat.fits'))
            if hits:
                src = hits[0]
                break
    if src is None:
        pytest.skip('no JHAT files')

    import shutil

    from jwst.datamodels import ImageModel

    from st123.stages.alignment.wcs_shift import apply_gwcs_sky_shift

    dest = tmp_path / src.name
    shutil.copy2(src, dest)
    model = ImageModel(str(dest))
    wcs = model.meta.wcs
    assert wcs is not None
    ny, nx = model.data.shape[-2:]
    x0, y0 = (nx - 1) / 2.0, (ny - 1) / 2.0
    ra0, dec0 = wcs(x0, y0)
    dra = 0.1 / 3600.0
    ddec = 0.05 / 3600.0
    report = apply_gwcs_sky_shift(dest, dra, ddec, update_sip=True)
    assert report['ok'], report
    model2 = ImageModel(str(dest))
    ra1, dec1 = model2.meta.wcs(x0, y0)
    # Lon Shift is in degree coordinates; cos(dec) projects to ~96 mas for 100.
    d_ra_mas = (ra1 - ra0) * np.cos(np.deg2rad(dec0)) * 3.6e6
    d_dec_mas = (dec1 - dec0) * 3.6e6
    assert d_ra_mas == pytest.approx(dra * np.cos(np.deg2rad(dec0)) * 3.6e6, abs=1.0)
    assert d_dec_mas == pytest.approx(50.0, abs=1.0)
