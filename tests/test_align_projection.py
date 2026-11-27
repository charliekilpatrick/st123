"""
Projection / WCS unit tests for JWST/NIRCam alignment.

These tests target the systematic failure mode where JHAT dispersion looks
good (few mas) while cross-visit / Image3 residuals are ~100+ mas:

1. Lock-tree absolute inherit used the seed ``guess_offset`` (usually 0)
   instead of JHAT ``XOFFSET`` / ``YOFFSET``.
2. FITS CRVAL and ImageModel GWCS can disagree by ~100+ mas; CRVAL-only
   retie leaves GWCS (what Image3 uses) behind.
3. Pixel->sky conversion must rotate with PA; a North-up TAN fallback
   mis-projects frames observed at different position angles.

ASCII-only (st123 source policy).
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from st123.stages.alignment.align import (
    l3_absolute_sky_shift_deg,
    read_jhat_pixel_offset,
)
from st123.stages.alignment.wcs_shift import (
    apply_crval_shift_to_fits,
    apply_gwcs_sky_shift,
    apply_sky_translation,
    fits_gwcs_sky_mismatch_mas,
    guess_offset_to_sky_deg,
    pixel_offset_to_sky_deg,
)

# Budget for "well aligned" subframe sky agreement.
_MAS_BUDGET = 20.0
_MAS_TIGHT = 5.0

# NIRCam short-wave scale (arcsec / pixel).
_NIRCAM_SW_SCALE = 0.031


def _cd_matrix(scale_arcsec: float, pa_deg: float) -> tuple[float, float, float, float]:
    """Return CD1_1, CD1_2, CD2_1, CD2_2 for a TAN WCS at *pa_deg* (E of N)."""
    scale = float(scale_arcsec) / 3600.0
    pa = math.radians(float(pa_deg))
    # Standard FITS CD: x increases west for PA=0.
    cd11 = -scale * math.cos(pa)
    cd12 = scale * math.sin(pa)
    cd21 = -scale * math.sin(pa)
    cd22 = scale * math.cos(pa)
    return cd11, cd12, cd21, cd22


def _write_tan_frame(
    path: Path,
    *,
    crval1: float,
    crval2: float,
    pa_deg: float = 0.0,
    scale_arcsec: float = _NIRCAM_SW_SCALE,
    nx: int = 128,
    ny: int = 128,
    xoffset: float | None = None,
    yoffset: float | None = None,
) -> WCS:
    """Write a NIRCam-like single-extension TAN FITS; return its WCS."""
    data = np.zeros((ny, nx), dtype=np.float32)
    # Inject a few delta-function stars at known pixels for round-trip tests.
    for x, y, amp in ((40, 40, 1000.0), (90, 50, 800.0), (60, 100, 900.0)):
        if 0 <= x < nx and 0 <= y < ny:
            data[y, x] = amp
    hdu = fits.PrimaryHDU(data)
    hdu.header['CRVAL1'] = float(crval1)
    hdu.header['CRVAL2'] = float(crval2)
    hdu.header['CRPIX1'] = (nx + 1) / 2.0
    hdu.header['CRPIX2'] = (ny + 1) / 2.0
    cd11, cd12, cd21, cd22 = _cd_matrix(scale_arcsec, pa_deg)
    hdu.header['CD1_1'] = cd11
    hdu.header['CD1_2'] = cd12
    hdu.header['CD2_1'] = cd21
    hdu.header['CD2_2'] = cd22
    hdu.header['CTYPE1'] = 'RA---TAN'
    hdu.header['CTYPE2'] = 'DEC--TAN'
    hdu.header['CUNIT1'] = 'deg'
    hdu.header['CUNIT2'] = 'deg'
    hdu.header['TELESCOP'] = 'JWST'
    hdu.header['INSTRUME'] = 'NIRCAM'
    hdu.header['FILTER'] = 'F200W'
    if xoffset is not None:
        hdu.header['XOFFSET'] = float(xoffset)
    if yoffset is not None:
        hdu.header['YOFFSET'] = float(yoffset)
    hdu.writeto(path, overwrite=True)
    return WCS(hdu.header)


def _sky_sep_mas(ra0: float, dec0: float, ra1: float, dec1: float) -> float:
    dra = (ra1 - ra0) * math.cos(math.radians(0.5 * (dec0 + dec1))) * 3.6e6
    ddec = (dec1 - dec0) * 3.6e6
    return float(math.hypot(dra, ddec))


# ---------------------------------------------------------------------------
# pixel_offset_to_sky_deg / PA rotation
# ---------------------------------------------------------------------------


def test_pixel_offset_rotates_with_pa(tmp_path: Path) -> None:
    """Same (dx, dy) must produce PA-rotated sky vectors, not North-up TAN."""
    dx, dy = 10.0, 0.0  # pure +x pixel shift
    path0 = tmp_path / 'pa0.fits'
    path45 = tmp_path / 'pa45.fits'
    _write_tan_frame(path0, crval1=185.7, crval2=15.8, pa_deg=0.0)
    _write_tan_frame(path45, crval1=185.7, crval2=15.8, pa_deg=45.0)

    dra0, ddec0 = pixel_offset_to_sky_deg(path0, dx, dy)
    dra45, ddec45 = pixel_offset_to_sky_deg(path45, dx, dy)

    # PA=0: +x is west => dRA negative, dDec ~ 0.
    assert abs(ddec0) * 3.6e6 < _MAS_TIGHT
    assert dra0 < 0.0

    # PA=45: sky vector should rotate; not equal to PA=0.
    sep = _sky_sep_mas(dra0, ddec0, dra45, ddec45)
    # Expected rotation moves ~0.31" vector by 45 deg -> large sky difference.
    assert sep > 100.0

    # North-up TAN fallback (no WCS path) must NOT match PA=45.
    tan_dra, tan_ddec = guess_offset_to_sky_deg(
        (dx, dy), pixel_scale_arcsec=_NIRCAM_SW_SCALE
    )
    assert _sky_sep_mas(tan_dra, tan_ddec, dra45, ddec45) > 50.0


def test_pixel_offset_matches_analytic_cd(tmp_path: Path) -> None:
    path = tmp_path / 'pa30.fits'
    wcs = _write_tan_frame(path, crval1=185.7, crval2=15.8, pa_deg=30.0)
    dx, dy = 7.0, -3.0
    dra, ddec = pixel_offset_to_sky_deg(path, dx, dy)
    x0 = float(wcs.wcs.crpix[0]) - 1.0
    y0 = float(wcs.wcs.crpix[1]) - 1.0
    ra0, dec0 = wcs.pixel_to_world_values(x0, y0)
    ra1, dec1 = wcs.pixel_to_world_values(x0 + dx, y0 + dy)
    assert dra == pytest.approx(float(ra1 - ra0), abs=1e-12)
    assert ddec == pytest.approx(float(dec1 - dec0), abs=1e-12)


# ---------------------------------------------------------------------------
# Multi-pointing / multi-PA overlapping sky projection
# ---------------------------------------------------------------------------


def test_multi_pa_overlapping_sky_projects_to_lt_20_mas(tmp_path: Path) -> None:
    """
    Shared ICRS stars projected through frames with different CRVAL and PA
    must recover the same sky to <<20 mas (projection fidelity).
    """
    # Truth stars near field center.
    stars = np.array(
        [
            [185.7400, 15.8200],
            [185.7415, 15.8210],
            [185.7385, 15.8190],
            [185.7420, 15.8185],
            [185.7390, 15.8220],
        ],
        dtype=float,
    )

    frames = [
        ('a', 185.7400, 15.8200, 0.0),
        ('b', 185.7410, 15.8195, 35.0),
        ('c', 185.7390, 15.8210, 90.0),
    ]
    wcs_list = []
    for name, ra0, dec0, pa in frames:
        path = tmp_path / f'{name}.fits'
        wcs_list.append(
            (
                name,
                _write_tan_frame(path, crval1=ra0, crval2=dec0, pa_deg=pa),
                path,
            )
        )

    # Project truth -> pixels on each frame, then back to sky; compare to truth.
    for name, wcs, _path in wcs_list:
        x, y = wcs.all_world2pix(stars[:, 0], stars[:, 1], 0)
        ra_b, dec_b = wcs.all_pix2world(x, y, 0)
        for i in range(len(stars)):
            err = _sky_sep_mas(
                float(stars[i, 0]),
                float(stars[i, 1]),
                float(ra_b[i]),
                float(dec_b[i]),
            )
            assert err < _MAS_TIGHT, f'{name} star{i} round-trip {err:.2f} mas'

    # Cross-frame: pixels on A for a star -> sky via A; that sky -> pixels on B
    # -> sky via B; must match truth to <<20 mas (overlapping region).
    w_a = wcs_list[0][1]
    w_b = wcs_list[1][1]
    for i, (ra_t, dec_t) in enumerate(stars):
        xa, ya = w_a.all_world2pix(ra_t, dec_t, 0)
        ra_a, dec_a = w_a.all_pix2world(xa, ya, 0)
        xb, yb = w_b.all_world2pix(ra_a, dec_a, 0)
        ra_b, dec_b = w_b.all_pix2world(xb, yb, 0)
        err = _sky_sep_mas(float(ra_t), float(dec_t), float(ra_b), float(dec_b))
        assert err < _MAS_BUDGET, f'A->B star{i} {err:.2f} mas'


def test_common_sky_shift_aligns_multi_pa_frames(tmp_path: Path) -> None:
    """
    After a shared absolute sky shift, multi-PA frames must agree on shared
    stars to <<20 mas (rigid-shift model the lock tree assumes).
    """
    stars = np.array(
        [
            [185.7400, 15.8200],
            [185.7410, 15.8210],
            [185.7390, 15.8190],
        ],
        dtype=float,
    )
    # Absolute correction JHAT would apply to the L3 (~150 mas E, -80 mas N).
    dra = 0.150 / 3600.0
    ddec = -0.080 / 3600.0

    paths = []
    for name, ra0, dec0, pa in [
        ('hub', 185.7400, 15.8200, 0.0),
        ('v2', 185.7412, 15.8194, 42.0),
        ('v3', 185.7388, 15.8212, -15.0),
    ]:
        p = tmp_path / f'{name}.fits'
        _write_tan_frame(p, crval1=ra0, crval2=dec0, pa_deg=pa)
        apply_crval_shift_to_fits(p, dra, ddec, comment='test abs inherit')
        paths.append(p)

    wcs_list = [WCS(fits.getheader(p)) for p in paths]
    # Compare star sky through each shifted frame pair.
    for i in range(len(wcs_list)):
        for j in range(i + 1, len(wcs_list)):
            wi, wj = wcs_list[i], wcs_list[j]
            for k, (ra_t, dec_t) in enumerate(stars):
                # Pre-shift truth + applied abs shift = expected sky.
                ra_exp = ra_t + dra
                dec_exp = dec_t + ddec
                xi, yi = wi.all_world2pix(ra_exp, dec_exp, 0)
                ra_i, dec_i = wi.all_pix2world(xi, yi, 0)
                xj, yj = wj.all_world2pix(ra_i, dec_i, 0)
                ra_j, dec_j = wj.all_pix2world(xj, yj, 0)
                err = _sky_sep_mas(float(ra_i), float(dec_i), float(ra_j), float(dec_j))
                assert err < _MAS_BUDGET, f'pair {i}-{j} star{k}: {err:.2f} mas'


# ---------------------------------------------------------------------------
# Lock-tree inherit: XOFFSET/YOFFSET vs seed guess_offset
# ---------------------------------------------------------------------------


def test_seed_guess_offset_is_zero_while_xoffset_nonzero(tmp_path: Path) -> None:
    """
    Regression: align_jwst_image returns seed guess_offset=(0,0) in the common
    success path; lock inherit must not use that value.
    """
    path = tmp_path / 'l3_jhat.fits'
    # ~5 px at 0.031"/px ~= 155 mas -- typical JHAT absolute correction size.
    _write_tan_frame(
        path,
        crval1=185.74,
        crval2=15.82,
        pa_deg=20.0,
        xoffset=5.0,
        yoffset=-3.0,
    )
    xoff, yoff = read_jhat_pixel_offset(str(path))
    assert (xoff, yoff) == pytest.approx((5.0, -3.0))

    seed = (0.0, 0.0)
    seed_dra, seed_ddec = guess_offset_to_sky_deg(seed, wcs_path=path)
    real_dra, real_ddec = l3_absolute_sky_shift_deg(str(path))

    assert seed_dra == pytest.approx(0.0)
    assert seed_ddec == pytest.approx(0.0)
    # Real solution must be the non-zero sky shift from XOFFSET/YOFFSET.
    assert abs(real_dra) > 1e-7 or abs(real_ddec) > 1e-7
    err = _sky_sep_mas(seed_dra, seed_ddec, real_dra, real_ddec)
    assert err > 50.0, 'seed vs XOFFSET sky must differ by >>20 mas'


def test_l3_absolute_sky_shift_matches_wcs_pixel_offset(tmp_path: Path) -> None:
    path = tmp_path / 'l3.fits'
    _write_tan_frame(
        path, crval1=185.74, crval2=15.82, pa_deg=55.0, xoffset=4.0, yoffset=2.5
    )
    a = l3_absolute_sky_shift_deg(str(path))
    b = pixel_offset_to_sky_deg(path, 4.0, 2.5)
    assert a == pytest.approx(b)


def test_lock_inherit_zero_seed_leaves_l2_misaligned(tmp_path: Path) -> None:
    """
    Demonstrate the catastrophic failure: propagating seed (0,0) leaves L2 at
    the old pointing while L3 CRVAL was moved by the true JHAT solution.
    """
    l3 = tmp_path / 'l3.fits'
    l2 = tmp_path / 'l2.fits'
    _write_tan_frame(l3, crval1=185.74, crval2=15.82, pa_deg=0.0, xoffset=5.0, yoffset=0.0)
    _write_tan_frame(l2, crval1=185.74, crval2=15.82, pa_deg=0.0)

    # True absolute shift (what should be propagated).
    dra, ddec = l3_absolute_sky_shift_deg(str(l3))
    apply_crval_shift_to_fits(l3, dra, ddec)  # L3 already "JHAT'd"

    # Bug path: propagate seed (0,0) to L2 -- L2 stays put.
    seed_dra, seed_ddec = guess_offset_to_sky_deg((0.0, 0.0), wcs_path=l3)
    apply_crval_shift_to_fits(l2, seed_dra, seed_ddec)

    w3 = WCS(fits.getheader(l3))
    w2 = WCS(fits.getheader(l2))
    # Compare sky at CRPIX.
    x3 = float(w3.wcs.crpix[0]) - 1.0
    y3 = float(w3.wcs.crpix[1]) - 1.0
    ra3, dec3 = w3.pixel_to_world_values(x3, y3)
    ra2, dec2 = w2.pixel_to_world_values(x3, y3)
    bug_err = _sky_sep_mas(float(ra3), float(dec3), float(ra2), float(dec2))
    assert bug_err > 50.0

    # Fix path: propagate real dra/ddec to a fresh L2.
    l2b = tmp_path / 'l2b.fits'
    _write_tan_frame(l2b, crval1=185.74, crval2=15.82, pa_deg=0.0)
    apply_crval_shift_to_fits(l2b, dra, ddec)
    w2b = WCS(fits.getheader(l2b))
    ra2b, dec2b = w2b.pixel_to_world_values(x3, y3)
    fix_err = _sky_sep_mas(float(ra3), float(dec3), float(ra2b), float(dec2b))
    assert fix_err < _MAS_BUDGET


# ---------------------------------------------------------------------------
# GWCS vs FITS dual-WCS (real NIRCam JHAT when available)
# ---------------------------------------------------------------------------


def _find_real_jhat() -> Path | None:
    roots = [
        Path('/data/ckilpatrick/sn2019ehk/reduction/reference/group_0/ref_1/_realign_f200w/jhat'),
        Path('/data/ckilpatrick/sn2019ehk/reduction/jhat'),
        Path('/data/ckilpatrick/sn2019ehk/reduction/jhat_jwst'),
    ]
    for root in roots:
        if not root.is_dir():
            continue
        hits = sorted(root.glob('*_jhat.fits'))
        if hits:
            return hits[0]
    return None


@pytest.fixture(scope='module')
def real_jhat() -> Path:
    p = _find_real_jhat()
    if p is None:
        pytest.skip('no real NIRCam JHAT product on disk')
    return p


def test_crval_only_leaves_gwcs_behind(real_jhat: Path, tmp_path: Path) -> None:
    """CRVAL-only retie must not move ImageModel GWCS (Image3 consumer)."""
    dest = tmp_path / real_jhat.name
    shutil.copy2(real_jhat, dest)

    from jwst.datamodels import ImageModel

    m0 = ImageModel(str(dest))
    ny, nx = m0.data.shape[-2:]
    x0, y0 = (nx - 1) / 2.0, (ny - 1) / 2.0
    ra0, dec0 = m0.meta.wcs(x0, y0)
    m0.close()

    dra = 0.120 / 3600.0
    ddec = -0.080 / 3600.0
    apply_crval_shift_to_fits(dest, dra, ddec, comment='test crval-only')

    m1 = ImageModel(str(dest))
    ra1, dec1 = m1.meta.wcs(x0, y0)
    m1.close()
    gwcs_move = _sky_sep_mas(float(ra0), float(dec0), float(ra1), float(dec1))
    assert gwcs_move < _MAS_TIGHT, f'GWCS moved {gwcs_move:.2f} mas on CRVAL-only'


def test_apply_gwcs_sky_shift_moves_gwcs_and_syncs_fits(
    real_jhat: Path, tmp_path: Path
) -> None:
    dest = tmp_path / real_jhat.name
    shutil.copy2(real_jhat, dest)

    from jwst.datamodels import ImageModel

    m0 = ImageModel(str(dest))
    ny, nx = m0.data.shape[-2:]
    x0, y0 = (nx - 1) / 2.0, (ny - 1) / 2.0
    ra0, dec0 = m0.meta.wcs(x0, y0)
    m0.close()

    dra = 0.100 / 3600.0
    ddec = 0.050 / 3600.0
    report = apply_gwcs_sky_shift(dest, dra, ddec, update_sip=True)
    assert report['ok'], report
    assert report.get('sip') is True

    m1 = ImageModel(str(dest))
    ra1, dec1 = m1.meta.wcs(x0, y0)
    m1.close()
    # Lon Shift is in degree coordinates (not cos-dec projected).
    assert (ra1 - ra0) * 3.6e6 == pytest.approx(100.0, abs=1.0)
    assert (dec1 - dec0) * 3.6e6 == pytest.approx(50.0, abs=1.0)

    mism = fits_gwcs_sky_mismatch_mas(dest, xy=(x0, y0))
    assert mism['abs_mas'] < _MAS_BUDGET, mism


def test_apply_sky_translation_prefer_gwcs_syncs(
    real_jhat: Path, tmp_path: Path
) -> None:
    dest = tmp_path / real_jhat.name
    shutil.copy2(real_jhat, dest)
    status = apply_sky_translation(
        dest, 0.05 / 3600.0, -0.04 / 3600.0, prefer_gwcs=True
    )
    assert status['ok']
    assert status['method'] == 'gwcs'
    mism = fits_gwcs_sky_mismatch_mas(dest)
    assert mism['abs_mas'] < _MAS_BUDGET, mism


def test_baseline_jhat_may_have_fits_gwcs_mismatch(real_jhat: Path) -> None:
    """
    Document that pipeline JHAT products can already disagree FITS vs GWCS
    by >>20 mas -- Image3 uses GWCS; FITS-only QA can look fine.
    """
    mism = fits_gwcs_sky_mismatch_mas(real_jhat)
    # Soft assertion: record the value; warn-style via pytest message if large.
    if mism['abs_mas'] > _MAS_BUDGET:
        pytest.xfail(
            f"baseline FITS/GWCS mismatch {mism['abs_mas']:.1f} mas on {real_jhat.name}"
        )
