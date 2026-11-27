"""Permanent FITS detection-cache persistence and QA/retie reuse."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from st123.datamodels.detection_cache import (
    detection_extname,
    ensure_pixel_detections,
    has_pixel_detections,
    read_pixel_detections,
    skycoord_from_cache,
    warm_detection_caches,
)
from st123.stages.alignment.hst_jhat import (
    _HUB_XCORR_CUTOUT_CACHE,
    _hub_xcorr_cutout,
    measure_hst_sky_offset_image_xcorr,
    retie_overlapping_optical_frames,
    validate_hst_group_internal_alignment,
)


def _sci_header(*, crval1: float = 10.0, crval2: float = 20.0) -> fits.Header:
    h = fits.Header()
    h['NAXIS'] = 2
    h['NAXIS1'] = 64
    h['NAXIS2'] = 64
    h['CTYPE1'] = 'RA---TAN'
    h['CTYPE2'] = 'DEC--TAN'
    h['CRPIX1'] = 32.0
    h['CRPIX2'] = 32.0
    h['CRVAL1'] = float(crval1)
    h['CRVAL2'] = float(crval2)
    h['CD1_1'] = -0.05 / 3600.0
    h['CD1_2'] = 0.0
    h['CD2_1'] = 0.0
    h['CD2_2'] = 0.05 / 3600.0
    return h


def _synthetic_flc(
    path: Path,
    *,
    instrument: str = 'WFC3',
    filt: str = 'F814W',
    crval1: float = 10.0,
    crval2: float = 20.0,
    n_stars: int = 12,
) -> Path:
    # Quiet background + bright isolated Gaussians so DAOStarFinder is stable.
    data = np.full((64, 64), 10.0, dtype=np.float32)
    ys = np.linspace(8, 56, n_stars, dtype=int)
    xs = np.linspace(8, 56, n_stars, dtype=int)
    yy, xx = np.mgrid[0:64, 0:64]
    for y, x in zip(ys, xs):
        data += (200.0 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2.0 * 1.2**2))).astype(
            np.float32
        )
    pri = fits.PrimaryHDU(
        header=fits.Header(
            {
                'TELESCOP': 'HST',
                'INSTRUME': instrument,
                'FILTER': filt,
                'EXPTIME': 600.0,
                'EXPFLAG': 'NORMAL',
            }
        )
    )
    sci = fits.ImageHDU(
        data,
        header=_sci_header(crval1=crval1, crval2=crval2),
        name='SCI',
    )
    sci.header['EXTVER'] = 1
    fits.HDUList([pri, sci]).writeto(path, overwrite=True)
    return path


def test_detection_cache_written_once_and_reused(tmp_path: Path):
    path = _synthetic_flc(tmp_path / 'a_flc.fits')
    ext = detection_extname(nsig=4.0, zero_mask=True)
    assert not has_pixel_detections(path, nsig=4.0, zero_mask=True)

    first = ensure_pixel_detections(path, nsig=4.0, zero_mask=True)
    assert has_pixel_detections(path, nsig=4.0, zero_mask=True)
    assert first['x'].size >= 3
    with fits.open(path) as hdul:
        assert ext in hdul
        n_src = len(hdul[ext].data)

    # Second call must not overwrite; file content unchanged.
    mtime = path.stat().st_mtime_ns
    second = ensure_pixel_detections(path, nsig=4.0, zero_mask=True)
    assert path.stat().st_mtime_ns == mtime
    np.testing.assert_array_equal(first['x'], second['x'])
    with fits.open(path) as hdul:
        assert len(hdul[ext].data) == n_src

    sky = skycoord_from_cache(path, nbright=20, nsig=4.0, zero_mask=True)
    assert sky is not None
    assert len(sky) >= 5


def test_detection_cache_survives_crval_shift(tmp_path: Path):
    path = _synthetic_flc(tmp_path / 'b_flc.fits')
    ensure_pixel_detections(path, nsig=4.0, zero_mask=True)
    sky0 = skycoord_from_cache(path, nbright=20, nsig=4.0, zero_mask=True)
    assert sky0 is not None
    ra0 = float(sky0.ra.deg[0])

    with fits.open(path, mode='update') as hdul:
        hdul['SCI'].header['CRVAL1'] = float(hdul['SCI'].header['CRVAL1']) + 1.0 / 3600.0
        hdul.flush()

    # Pixel table untouched; sky coords move with WCS.
    cached = read_pixel_detections(path, nsig=4.0, zero_mask=True)
    assert cached is not None
    sky1 = skycoord_from_cache(path, nbright=20, nsig=4.0, zero_mask=True)
    assert sky1 is not None
    assert abs(float(sky1.ra.deg[0]) - ra0) > 0.0002


def test_warm_detection_caches_writes_both_param_sets(tmp_path: Path):
    paths = [
        _synthetic_flc(tmp_path / f'{name}_flc.fits')
        for name in ('c', 'd')
    ]
    rep = warm_detection_caches(paths, workers=1)
    assert rep['n_ok'] == 2
    assert rep['n_failed'] == 0
    for path in paths:
        assert has_pixel_detections(path, nsig=4.0, zero_mask=True)
        assert has_pixel_detections(path, nsig=5.0, zero_mask=False)


def test_validate_internal_detects_once_per_frame(tmp_path: Path):
    a = _synthetic_flc(tmp_path / 'qa_a_flc.fits')
    b = _synthetic_flc(tmp_path / 'qa_b_flc.fits', crval1=10.0 + 0.1 / 3600.0)
    calls: list[str] = []
    real = ensure_pixel_detections

    def _counting(path, **kwargs):
        calls.append(str(Path(path).name))
        return real(path, **kwargs)

    with patch(
        'st123.datamodels.detection_cache.ensure_pixel_detections',
        side_effect=_counting,
    ):
        report = validate_hst_group_internal_alignment([a, b], min_matches=3)
    # One ensure per frame for the 5-sigma QA cache (not per pair).
    assert calls.count('qa_a_flc.fits') == 1
    assert calls.count('qa_b_flc.fits') == 1
    assert 'pairs' in report


def test_retie_memoizes_failed_pairs(tmp_path: Path):
    a = _synthetic_flc(tmp_path / 'rt_a_jhat.fits', filt='F606W')
    b = _synthetic_flc(
        tmp_path / 'rt_b_jhat.fits',
        filt='F814W',
        crval1=10.5,
        crval2=20.5,
    )
    measure_calls: list[tuple[str, str]] = []

    def _overlap(_a, _b):
        return 0.5

    def _measure(path_img, path_ref, **_kwargs):
        measure_calls.append((Path(path_img).name, Path(path_ref).name))
        return {
            'ok': False,
            'peak_count': 0,
            'dra_deg': 0.0,
            'ddec_deg': 0.0,
            'abs_arcsec': 0.0,
        }

    # Force both frames into one component via overlap_fn. Failed
    # (pending, ref) measurements must not be retried every round.
    rep = retie_overlapping_optical_frames(
        [a, b],
        min_overlap=0.05,
        min_peak=30,
        overlap_fn=_overlap,
        measure_fn=_measure,
    )
    assert rep['n_optical'] == 2
    # Anchor is deepest (equal EXPTIME -> first); pending measures once.
    assert len(measure_calls) == 1


def test_hub_xcorr_cutout_cached(tmp_path: Path):
    _HUB_XCORR_CUTOUT_CACHE.clear()
    # Small bright blob as a hub nucleus.
    data = np.zeros((128, 128), dtype=np.float32)
    data[60:68, 60:68] = 100.0
    pri = fits.PrimaryHDU(
        header=fits.Header({'TELESCOP': 'HST', 'INSTRUME': 'WFC3'})
    )
    sci = fits.ImageHDU(data, header=_sci_header(), name='SCI')
    hub = tmp_path / 'hub_drc.fits'
    fits.HDUList([pri, sci]).writeto(hub)

    first = _hub_xcorr_cutout(hub, cutout_pix=64, max_offset_arcsec=5.0)
    second = _hub_xcorr_cutout(hub, cutout_pix=64, max_offset_arcsec=5.0)
    assert first is not None and second is not None
    assert first is second
    assert len(_HUB_XCORR_CUTOUT_CACHE) == 1

    img = _synthetic_flc(tmp_path / 'cand_flc.fits')
    stats = measure_hst_sky_offset_image_xcorr(
        img, hub, cutout_pix=64, max_offset_arcsec=5.0
    )
    assert 'method' in stats
    # Still a single hub cache entry after measuring a candidate.
    assert len(_HUB_XCORR_CUTOUT_CACHE) == 1
