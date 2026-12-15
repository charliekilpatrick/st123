"""Tests for :mod:`st123.stages.alignment.hst_jhat` WFPC2 / filter helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from st123.stages.alignment.hst_jhat import (
    _align_hst_on_refcat_chip,
    _harmonize_filter_group_worker,
    _joint_pair_weight,
    _post_jhat_refcat_refine,
    _refcat_in_bounds_counts,
    _refcat_sci_order,
    ensure_wfpc2_jhat_patch,
    frame_holds_gaia_wcs,
    harmonize_hst_jhat_dir,
    hst_jhat_product_is_readable,
    measure_hst_refcat_offset_2dhist,
    propagate_jhat_wcs_to_all_sci,
    quarantine_unreadable_hst_jhat,
    rebake_hst_jhat_from_calibrated_raw,
    solve_joint_sky_translations,
    wfpc2_filter_key_and_name,
)


def test_wfpc2_filter_prefers_filtnam_over_numeric_filter1():
    h = fits.Header()
    h['INSTRUME'] = 'WFPC2'
    h['FILTER1'] = 0  # unpatched JHAT: TypeError ('CLEAR' not in int)
    h['FILTNAM1'] = 'F300W'
    k, name = wfpc2_filter_key_and_name(h)
    assert k == 'FILTNAM1'
    assert name == 'F300W'


def test_wfpc2_filter_filtnam2_when_filtnam1_clear():
    h = fits.Header()
    h['FILTNAM1'] = 'CLEAR'
    h['FILTNAM2'] = 'F814W'
    k, name = wfpc2_filter_key_and_name(h)
    assert k == 'FILTNAM2'
    assert name == 'F814W'


def test_wfpc2_filter_fallback_clear():
    h = fits.Header()
    k, name = wfpc2_filter_key_and_name(h)
    assert k == 'FILTNAM1'
    assert name == 'CLEAR'


def test_refcat_sci_order_skips_empty_first_chip():
    assert _refcat_sci_order([0, 879, 0, 0]) == 1
    assert _refcat_sci_order([5, 100]) is None
    assert _refcat_sci_order([0, 2]) is None
    assert _refcat_sci_order([]) is None


def test_refcat_in_bounds_uses_the_chip_that_contains_the_catalog(tmp_path: Path):
    """A catalog on the second chip is not counted on the first."""
    pri = fits.PrimaryHDU(header=fits.Header({'TELESCOP': 'HST', 'INSTRUME': 'WFPC2'}))
    chip1 = fits.ImageHDU(
        np.ones((80, 80), dtype=np.float32),
        header=_wcs_header(crval1=10.0, crval2=0.0, crpix1=40.0, crpix2=40.0),
        name='SCI',
    )
    chip2 = fits.ImageHDU(
        np.ones((80, 80), dtype=np.float32),
        header=_wcs_header(crval1=10.05, crval2=0.0, crpix1=40.0, crpix2=40.0),
        name='SCI',
    )
    chip1.header['EXTVER'] = 1
    chip2.header['EXTVER'] = 2
    image = tmp_path / 'u_c0m.fits'
    fits.HDUList([pri, chip1, chip2]).writeto(image)
    # Chip 2 center. 1e-5 deg/pix * 40 pix = 0.0004 deg, so 10.05 is on chip 2
    # and far off chip 1.
    catalog = tmp_path / 'ref.txt'
    catalog.write_text(
        'ra dec mag\n'
        '10.05 0.0 18.0\n'
        '10.0501 0.0001 18.2\n'
        '10.0499 -0.0001 18.4\n'
    )
    counts = _refcat_in_bounds_counts(image, catalog, border=5)
    assert counts[0] == 0
    assert counts[1] == 3
    assert _refcat_sci_order(counts) == 1


def test_ensure_wfpc2_jhat_patch_idempotent():
    pytest.importorskip('jhat')
    import jhat.simple_jwst_phot as sjp

    ensure_wfpc2_jhat_patch()
    first = sjp.hst_photclass.load_image
    assert getattr(first, '__name__', '') == 'load_image_st123_wfpc2'
    ensure_wfpc2_jhat_patch()
    second = sjp.hst_photclass.load_image
    assert second is first


def _wcs_header(*, crval1: float, crval2: float, crpix1: float = 50.0, crpix2: float = 50.0):
    h = fits.Header()
    h['NAXIS'] = 2
    h['NAXIS1'] = 100
    h['NAXIS2'] = 100
    h['CTYPE1'] = 'RA---TAN'
    h['CTYPE2'] = 'DEC--TAN'
    h['CRPIX1'] = crpix1
    h['CRPIX2'] = crpix2
    h['CRVAL1'] = crval1
    h['CRVAL2'] = crval2
    h['CD1_1'] = -1.0e-5
    h['CD1_2'] = 0.0
    h['CD2_1'] = 0.0
    h['CD2_2'] = 1.0e-5
    h['CUNIT1'] = 'deg'
    h['CUNIT2'] = 'deg'
    return h


def test_rebake_hst_jhat_restores_detector_from_raw(tmp_path: Path):
    """Tweakreg-stripped SCI headers must be rebaked onto the calibrated MEF."""
    data = np.ones((80, 80), dtype=np.float32)
    raw = tmp_path / 'u6eai104m_c0m.fits'
    jhat = tmp_path / 'u6eai104m_jhat.fits'
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'WFPC2'
    primary.header['TELESCOP'] = 'HST'
    raw_hdus = [primary]
    for det, dra in [(1, 0.0), (2, 0.01), (3, 0.0), (4, -0.01)]:
        h = _wcs_header(crval1=121.53 + dra, crval2=-27.52)
        h['DETECTOR'] = det
        h['EXTVER'] = det
        h['BACKGRND'] = 12.0 + det
        raw_hdus.append(fits.ImageHDU(data.copy(), header=h, name='SCI'))
    fits.HDUList(raw_hdus).writeto(raw)

    # Simulate tweakreg rewrite: SCI1 DETECTOR wrong, SCI2+ WCS-only, ASDF present.
    bad_primary = fits.PrimaryHDU(header=primary.header.copy())
    bad_primary.header['S_TWKREG'] = 'COMPLETE'
    bad_primary.header['DATAMODL'] = 'MultiSlitModel'
    bad_hdus = [bad_primary]
    for det, dra in [(1, 0.0), (2, 0.01), (3, 0.0), (4, -0.01)]:
        h = _wcs_header(
            crval1=121.53 + dra,
            crval2=-27.52 + (1.5 / 3600.0),
        )
        h['EXTVER'] = det
        if det == 1:
            h['DETECTOR'] = 4
            h['BACKGRND'] = 99.0
        bad_hdus.append(fits.ImageHDU(data.copy(), header=h, name='SCI'))
    asdf = fits.BinTableHDU(name='ASDF')
    bad_hdus.append(asdf)
    fits.HDUList(bad_hdus).writeto(jhat)

    assert rebake_hst_jhat_from_calibrated_raw(jhat, raw) is True
    with fits.open(jhat) as hdul, fits.open(raw) as raw_hdul:
        assert not any(str(getattr(h, 'name', '')).upper() == 'ASDF' for h in hdul)
        assert hdul[0].header.get('ST123RBK') is True
        assert 'S_TWKREG' not in hdul[0].header
        assert 'DATAMODL' not in hdul[0].header
        for i, det in enumerate((1, 2, 3, 4), start=1):
            assert hdul[i].header['DETECTOR'] == det
            assert hdul[i].header['BACKGRND'] == 12.0 + det
            # Distortion / CD stay bit-identical to the calibrated raw.
            assert hdul[i].header['CD1_1'] == raw_hdul[i].header['CD1_1']
            assert hdul[i].header['CD2_2'] == raw_hdul[i].header['CD2_2']
            assert abs(hdul[i].header['CRVAL2'] - (-27.52 + 1.5 / 3600.0)) < 1e-10


def test_propagate_jhat_wcs_to_all_sci(tmp_path: Path):
    data = np.ones((100, 100), dtype=np.float32)
    # Source: 4 chips, identical CRVAL baseline with small chip-to-chip offsets.
    src = tmp_path / 'u_test_c0m.fits'
    aln = tmp_path / 'u_test_jhat.fits'
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'WFPC2'
    src_hdus = [primary]
    aln_hdus = [fits.PrimaryHDU(header=primary.header.copy())]
    base_ra, base_dec = 177.66, 55.35
    for i, (dra, ddec) in enumerate(
        [(0.0, 0.0), (0.01, 0.0), (0.0, 0.01), (-0.01, 0.0)]
    ):
        hs = _wcs_header(crval1=base_ra + dra, crval2=base_dec + ddec)
        ha = _wcs_header(crval1=base_ra + dra, crval2=base_dec + ddec)
        if i == 0:
            # JHAT only tweaked SCI1: +1 arcsec in Dec.
            ha['CRVAL2'] = base_dec + ddec + (1.0 / 3600.0)
        src_hdus.append(fits.ImageHDU(data.copy(), header=hs, name='SCI'))
        aln_hdus.append(fits.ImageHDU(data.copy(), header=ha, name='SCI'))
    fits.HDUList(src_hdus).writeto(src)
    fits.HDUList(aln_hdus).writeto(aln)

    stats = propagate_jhat_wcs_to_all_sci(aln, src)
    assert stats['n_sci'] == 4
    assert stats['n_updated'] == 3

    with fits.open(aln) as hdul, fits.open(src) as src_hdul:
        assert hdul[0].header.get('ST123WPR') is True
        for k in range(4):
            # All aligned SCI should now be ~1" north of source SCI.
            w0 = WCS(src_hdul[k + 1].header, naxis=2)
            w1 = WCS(hdul[k + 1].header, naxis=2)
            ra0, dec0 = w0.pixel_to_world_values(50, 50)
            ra1, dec1 = w1.pixel_to_world_values(50, 50)
            ddec_as = (dec1 - dec0) * 3600.0
            assert abs(ddec_as - 1.0) < 0.05


def test_post_jhat_skips_global_when_per_chip_updates(tmp_path):
    recovered = tmp_path / 'frame_jhat.fits'
    recovered.touch()
    phot = tmp_path / 'ref.phot.txt'
    phot.write_text('ra dec mag\n')

    with (
        patch(
            'st123.stages.alignment.hst_jhat.refine_hst_wcs_per_chip_from_refcat',
            return_value={'n_updated': 2},
        ) as mock_chip,
        patch(
            'st123.stages.alignment.hst_jhat.refine_hst_wcs_from_refcat',
            return_value={'applied': True},
        ) as mock_global,
    ):
        stats = _post_jhat_refcat_refine(
            recovered, phot, refine_refcat=True, refine_per_chip=True
        )

    mock_chip.assert_called_once()
    mock_global.assert_not_called()
    assert stats['per_chip_updated'] == 2
    assert stats['global_ran'] is False


def test_post_jhat_global_fallback_when_per_chip_updates_none(tmp_path):
    recovered = tmp_path / 'frame_jhat.fits'
    recovered.touch()
    phot = tmp_path / 'ref.phot.txt'
    phot.write_text('ra dec mag\n')

    with (
        patch(
            'st123.stages.alignment.hst_jhat.refine_hst_wcs_per_chip_from_refcat',
            return_value={'n_updated': 0},
        ) as mock_chip,
        patch(
            'st123.stages.alignment.hst_jhat.refine_hst_wcs_from_refcat',
            return_value={'applied': True},
        ) as mock_global,
    ):
        stats = _post_jhat_refcat_refine(
            recovered, phot, refine_refcat=True, refine_per_chip=True
        )

    mock_chip.assert_called_once()
    mock_global.assert_called_once()
    assert stats['global_ran'] is True
    assert stats['global_applied'] is True


def test_post_jhat_global_when_per_chip_disabled(tmp_path):
    recovered = tmp_path / 'frame_jhat.fits'
    recovered.touch()
    phot = tmp_path / 'ref.phot.txt'
    phot.write_text('ra dec mag\n')

    with (
        patch(
            'st123.stages.alignment.hst_jhat.refine_hst_wcs_per_chip_from_refcat',
        ) as mock_chip,
        patch(
            'st123.stages.alignment.hst_jhat.refine_hst_wcs_from_refcat',
            return_value={'applied': False},
        ) as mock_global,
    ):
        stats = _post_jhat_refcat_refine(
            recovered, phot, refine_refcat=True, refine_per_chip=False
        )

    mock_chip.assert_not_called()
    mock_global.assert_called_once()
    assert stats['global_ran'] is True


def test_refcat_2dhist_recovers_a_six_arcsec_shift(tmp_path: Path):
    """Chance neighbors at 0.4\" must not hide a coherent 6\" catalog offset."""
    rng = np.random.default_rng(3)
    ny = nx = 200
    crpix = 100.0
    # 1 arcsec/pixel, stars 40" apart, so a 6" match does not alias onto a neighbor.
    header = _wcs_header(crval1=30.0, crval2=-20.0, crpix1=crpix, crpix2=crpix)
    header['NAXIS1'] = nx
    header['NAXIS2'] = ny
    header['CD1_1'] = -1.0 / 3600.0
    header['CD2_2'] = 1.0 / 3600.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    data = rng.normal(10.0, 1.5, (ny, nx)).astype(np.float32)
    wcs = WCS(header)
    rows: list[tuple[float, float, float]] = []
    for x0 in np.linspace(40, 160, 4):
        for y0 in np.linspace(40, 160, 4):
            data += (
                400.0
                * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 1.4**2))
            ).astype(np.float32)
            ra, dec = wcs.pixel_to_world_values(float(x0), float(y0))
            cosd = float(np.cos(np.radians(float(dec))))
            rows.append((float(ra) - (6.0 / 3600.0) / cosd, float(dec), 18.0))
    for ra, dec, _mag in rows[:4]:
        cosd = float(np.cos(np.radians(dec)))
        rows.append((ra + (5.6 / 3600.0) / cosd, dec, 18.0))

    empty = _wcs_header(crval1=32.0, crval2=-20.0, crpix1=crpix, crpix2=crpix)
    pri = fits.PrimaryHDU(header=fits.Header({'TELESCOP': 'HST', 'INSTRUME': 'WFPC2'}))
    chip1 = fits.ImageHDU(np.ones((ny, nx), dtype=np.float32), header=empty, name='SCI')
    chip2 = fits.ImageHDU(data, header=header, name='SCI')
    chip1.header['EXTVER'] = 1
    chip2.header['EXTVER'] = 2
    image = tmp_path / 'wf_c0m.fits'
    fits.HDUList([pri, chip1, chip2]).writeto(image)
    catalog = tmp_path / 'ref.txt'
    lines = ['ra dec mag']
    lines.extend(f'{ra:.8f} {dec:.8f} {mag:.2f}' for ra, dec, mag in rows)
    catalog.write_text('\n'.join(lines) + '\n')

    off = measure_hst_refcat_offset_2dhist(image, catalog, sci_order=1)
    assert off['ok'] is True
    assert off['dra_arcsec'] == pytest.approx(6.0, abs=0.35)
    assert abs(off['ddec_arcsec']) < 0.35
    assert off['n_sources'] >= 12
    assert off['search_radius_arcsec'] >= 10.0

    prod = _align_hst_on_refcat_chip(
        image,
        tmp_path,
        sci_order=1,
        n_on_chip=16,
        photfilename=str(catalog),
        verbose=False,
        jhat_params=None,
        refine_refcat=True,
        refine_per_chip=True,
    )
    with fits.open(image) as raw, fits.open(prod) as aligned:
        assert aligned[0].header['ST123ALG'] == '2dhist'
        assert int(aligned[0].header['ST123SCI']) == 2
        for ext in (1, 2):
            w0 = WCS(raw[ext].header, raw, naxis=2)
            w1 = WCS(aligned[ext].header, aligned, naxis=2)
            ra0, dec0 = w0.pixel_to_world_values(crpix, crpix)
            ra1, dec1 = w1.pixel_to_world_values(crpix, crpix)
            cosd = float(np.cos(np.radians(float(dec0))))
            dra = (float(ra1) - float(ra0)) * 3600.0 * cosd
            ddec = (float(dec1) - float(dec0)) * 3600.0
            assert dra == pytest.approx(-6.0, abs=0.4)
            assert abs(ddec) < 0.4


def test_joint_pair_weight_prefers_a_tight_peak():
    tight = _joint_pair_weight(
        {
            'ok': True,
            'n_sources': 20,
            'dispersion_arcsec': 0.05,
            'abs_arcsec': 0.02,
        }
    )
    broad = _joint_pair_weight(
        {
            'ok': True,
            'n_sources': 40,
            'dispersion_arcsec': 0.40,
            'abs_arcsec': 0.10,
        }
    )
    assert tight is not None and broad is not None
    assert tight > broad
    assert _joint_pair_weight(
        {
            'ok': False,
            'n_sources': 100,
            'dispersion_arcsec': 0.01,
            'abs_arcsec': 0.0,
        }
    ) is None
    assert _joint_pair_weight(
        {
            'ok': True,
            'n_sources': 3,
            'dispersion_arcsec': 0.01,
            'abs_arcsec': 0.0,
        }
    ) is None


def test_joint_translation_closes_a_consistent_shift():
    """A frame 1" east of two that already agree moves onto their mean."""
    shifts = solve_joint_sky_translations(
        3,
        [
            (0, 1, 1.0, 0.0, 1.0),
            (0, 2, 1.0, 0.0, 1.0),
            (1, 2, 0.0, 0.0, 1.0),
        ],
    )
    assert shifts[0][0] == pytest.approx(-2.0 / 3.0, abs=1e-6)
    assert shifts[1][0] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert shifts[2][0] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert shifts[0][1] == pytest.approx(0.0, abs=1e-6)


def test_joint_translation_splits_an_inconsistent_triangle():
    """sn2017bzb group 0: the 0.055" pair falls to about 0.015"."""
    pairs = [
        (0, 1, 0.0104, 0.0125, 157.0),
        (0, 2, -0.0142, -0.0327, 187.0),
        (1, 2, 0.0123, -0.0536, 217.0),
    ]
    shifts = solve_joint_sky_translations(3, pairs)
    assert sum(s[0] for s in shifts) == pytest.approx(0.0, abs=1e-6)
    assert sum(s[1] for s in shifts) == pytest.approx(0.0, abs=1e-6)
    worst = 0.0
    for i, j, dra, ddec, _weight in pairs:
        res_ra = dra + shifts[i][0] - shifts[j][0]
        res_dec = ddec + shifts[i][1] - shifts[j][1]
        worst = max(worst, float(np.hypot(res_ra, res_dec)))
    assert worst < 0.02
    # A frame with no pair is left alone.
    alone = solve_joint_sky_translations(2, [(0, 0, 1.0, 0.0, 1.0)])
    assert alone == [(0.0, 0.0), (0.0, 0.0)]


def test_joint_translation_pins_gaia_anchor():
    """A Gaia frame stays put; frames 1" off it take the full shift."""
    shifts = solve_joint_sky_translations(
        3,
        [
            (0, 1, 1.0, 0.0, 1.0),
            (0, 2, 1.0, 0.0, 1.0),
            (1, 2, 0.0, 0.0, 1.0),
        ],
        anchors=[0],
    )
    assert shifts[0] == pytest.approx((0.0, 0.0), abs=1e-4)
    assert shifts[1][0] == pytest.approx(1.0, abs=1e-4)
    assert shifts[2][0] == pytest.approx(1.0, abs=1e-4)
    assert shifts[1][1] == pytest.approx(0.0, abs=1e-4)


def test_joint_translation_two_gaia_anchors_stay_on_sky():
    """Disagreeing Gaia frames are not averaged off the absolute solution."""
    shifts = solve_joint_sky_translations(
        2,
        [(0, 1, 2.7, -1.0, 10.0)],
        anchors=[0, 1],
    )
    assert shifts[0] == pytest.approx((0.0, 0.0), abs=1e-3)
    assert shifts[1] == pytest.approx((0.0, 0.0), abs=1e-3)


def test_joint_translation_anchor_outside_component_keeps_zero_sum():
    shifts = solve_joint_sky_translations(
        3,
        [(0, 1, 1.0, 0.0, 1.0)],
        anchors=[2],
    )
    assert shifts[0][0] == pytest.approx(-0.5, abs=1e-4)
    assert shifts[1][0] == pytest.approx(0.5, abs=1e-4)
    assert shifts[2] == (0.0, 0.0)


def test_frame_holds_gaia_wcs(tmp_path: Path):
    gaia = tmp_path / 'uv.fits'
    fits.HDUList([fits.PrimaryHDU()]).writeto(gaia)
    with fits.open(gaia, mode='update') as hdul:
        hdul[0].header['ALGNMODE'] = 'UV_GAIA'
        hdul[0].header['GAIASIMP'] = True
    other = tmp_path / 'opt.fits'
    fits.HDUList([fits.PrimaryHDU()]).writeto(other)
    with fits.open(other, mode='update') as hdul:
        hdul[0].header['ALGNMODE'] = 'JHAT'
    assert frame_holds_gaia_wcs(gaia) is True
    assert frame_holds_gaia_wcs(other) is False


def _write_simple_jhat(path: Path, *, filt: str = 'F110W') -> None:
    pri = fits.PrimaryHDU(
        header=fits.Header(
            {
                'TELESCOP': 'HST',
                'INSTRUME': 'WFC3',
                'FILTER': filt,
                'EXPTIME': 100.0,
            }
        )
    )
    sci = fits.ImageHDU(
        np.ones((32, 32), dtype=np.float32),
        header=_wcs_header(crval1=10.0, crval2=0.0, crpix1=16.0, crpix2=16.0),
        name='SCI',
    )
    fits.HDUList([pri, sci]).writeto(path, overwrite=True)


def test_hst_jhat_product_rejects_truncated_mef(tmp_path: Path):
    good = tmp_path / 'good_jhat.fits'
    _write_simple_jhat(good)
    assert hst_jhat_product_is_readable(good) is True

    bad = tmp_path / 'bad_jhat.fits'
    _write_simple_jhat(bad)
    # Truncate after write -- primary header still readable, MEF is not.
    with open(bad, 'r+b') as fh:
        fh.truncate(max(2000, bad.stat().st_size // 4))
    assert hst_jhat_product_is_readable(bad) is False

    quarantined = quarantine_unreadable_hst_jhat(bad)
    assert quarantined is not None
    assert quarantined.name.endswith('.corrupt')
    assert not bad.exists()
    assert quarantined.is_file()


def test_harmonize_dir_skips_unreadable_jhat(tmp_path: Path):
    good = tmp_path / 'a_jhat.fits'
    bad = tmp_path / 'b_jhat.fits'
    _write_simple_jhat(good)
    _write_simple_jhat(bad)
    with open(bad, 'r+b') as fh:
        fh.truncate(max(2000, bad.stat().st_size // 4))

    with patch(
        'st123.stages.alignment.hst_jhat._harmonize_filter_group_worker',
        side_effect=lambda job: {
            'instrument': job['instrument'],
            'filter': job['filter'],
            'status': 'ok',
            'harmonize': {'ok': True, 'method': 'test'},
            'images': list(job['images']),
        },
    ) as worker:
        rows = harmonize_hst_jhat_dir(tmp_path, workers=1)

    assert not bad.exists()
    assert list(tmp_path.glob('*.corrupt'))
    filt_rows = [r for r in rows if r.get('filter') != 'visit_cross_filter']
    assert len(filt_rows) == 1
    assert filt_rows[0]['status'] == 'ok'
    called_images = worker.call_args[0][0]['images']
    assert len(called_images) == 1
    assert Path(called_images[0]).name == 'a_jhat.fits'


def test_jhat_kept_harmonize_is_soft_skip(tmp_path: Path):
    """2d-hist / keep-JHAT paths must not MidRun-fail align (#20)."""
    a = tmp_path / 'a_jhat.fits'
    b = tmp_path / 'b_jhat.fits'
    _write_simple_jhat(a)
    _write_simple_jhat(b)
    job = {
        'instrument': 'wfc3',
        'filter': 'f110w',
        'images': [str(a), str(b)],
        'abs_ref': None,
        'max_internal_arcsec': 0.05,
    }
    with patch(
        'st123.stages.alignment.hst_jhat.harmonize_hst_group_wcs',
        return_value={
            'ok': False,
            'method': 'jhat_kept',
            'n_frames': 2,
        },
    ):
        row = _harmonize_filter_group_worker(job)
    assert row['status'] == 'skipped'
    assert row['harmonize']['method'] == 'jhat_kept'

    with patch(
        'st123.stages.alignment.hst_jhat.harmonize_hst_group_wcs',
        return_value={
            'ok': False,
            'method': 'jhat_kept_unharmonized',
            'n_frames': 2,
        },
    ):
        row2 = _harmonize_filter_group_worker(job)
    assert row2['status'] == 'skipped'
