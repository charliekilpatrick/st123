"""
Roman WFI absolute alignment against Gaia DR3.

JHAT has no Roman driver (``st_wcs_align`` is HST/JWST tweakreg). This stage
is the Roman counterpart of the Euclid Gaia CRVAL anchor: convert each
level-2 ASDF (or copy an existing FITS) into ``reduction/jhat_roman``,
measure one translation from Gaia stars on the science image, and write it
into ``CRVAL1/2``. Inputs under ``download/`` and ``raw_roman`` are not
modified.

DOLPHOT ``romanmaskfits`` needs a 4-extension FITS (DATA, DQ, ERR,
VAR_POISSON) at 4088x4088 with WFI cards on the primary HDU. ASDF products
are converted to that layout here. A 4096-pixel SCA is cropped by 4
reference pixels on each edge.
"""

from __future__ import annotations

import logging
import math
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from st123.datamodels.roman.wfi import RomanWFIDataModel
from st123.stages.alignment.euclid_align import (
    _gaia_arrays,
    _load_gaia,
    _robust_offset,
    build_stamp_wcs,
    euclid_reduction_dir,
    parse_sky_coord,
)
from st123.stages.alignment.gaia_simple import _centroid

logger = logging.getLogger(__name__)

__all__ = [
    'ROMAN_PIXEL_SCALE_ARCSEC',
    'asdf_to_dolphot_fits',
    'discover_roman_frames',
    'roman_jhat_dir',
    'run_roman_alignment',
]

ROMAN_PIXEL_SCALE_ARCSEC = RomanWFIDataModel.PIXEL_SCALE_ARCSEC
SCIENCE_SHAPE = (4088, 4088)
GAIA_MAG_RANGE = (16.0, 20.5)
COARSE_RADIUS_ARCSEC = 1.5
FINE_RADIUS_ARCSEC = 0.4
MIN_MATCHES = 5
MAX_SHIFT_ARCSEC = 3.0
MATCH_TARGET = 150
EDGE_METHOD = 'roman_gaia'


def roman_jhat_dir(reduction: str | Path) -> Path:
    """``<reduction>/jhat_roman`` (aligned single-detector FITS)."""
    return Path(reduction) / 'jhat_roman'


def _project_root(reduction: Path) -> Path:
    return reduction.parent if reduction.name == 'reduction' else reduction


def discover_roman_frames(reduction: str | Path) -> list[Path]:
    """
    Calibrated Roman images.

    Prefers ``reduction/raw_roman``, then ``<project>/download/Roman``.
    """
    red = Path(reduction).expanduser().resolve()
    roots = [red / 'raw_roman', _project_root(red) / 'download' / 'Roman']
    for root in roots:
        if not root.is_dir():
            continue
        seen: dict[str, Path] = {}
        for pattern in ('*.asdf', '*.fits'):
            for p in sorted(root.rglob(pattern)):
                name = p.name
                if name.startswith('.') or name.lower().endswith('.sky.fits'):
                    continue
                if not p.is_file():
                    continue
                if p.suffix.lower() == '.fits' and not _fits_looks_roman(p):
                    # Skip unrelated FITS that happen to sit in the tree.
                    token = RomanWFIDataModel.filter_from_filename(name)
                    if token is None and 'wfi' not in name.lower():
                        continue
                seen.setdefault(name, p)
        if seen:
            return [seen[k] for k in sorted(seen)]
    return []


def _fits_looks_roman(path: Path) -> bool:
    try:
        hdr = fits.getheader(path, 0)
    except Exception:
        return False
    inst = str(hdr.get('INSTRUME') or '').upper()
    tel = str(hdr.get('TELESCOP') or '').upper()
    return 'WFI' in inst or 'ROMAN' in tel or 'ROMAN' in inst


def _crop_science(arr: np.ndarray) -> np.ndarray:
    """Drop the 4-pixel reference border when the SCA is 4096 on a side."""
    data = np.asarray(arr)
    if data.shape == (4096, 4096):
        return np.ascontiguousarray(data[4:4092, 4:4092])
    return np.ascontiguousarray(data)


def _exposure_mid_mjd(exposure) -> float | None:
    """MJD at mid-exposure.

    Flight L2 products carry ``start_time`` and ``end_time``. Some schemas
    also have ``mid_time``. Missing both leaves the FITS card unset.
    """
    from astropy.time import Time

    mid = getattr(exposure, 'mid_time', None)
    if mid is not None:
        return float(Time(str(mid), format='isot', scale='utc').mjd)
    start = getattr(exposure, 'start_time', None)
    end = getattr(exposure, 'end_time', None)
    if start is None or end is None:
        return None
    t0 = Time(str(start), format='isot', scale='utc')
    t1 = Time(str(end), format='isot', scale='utc')
    return float((t0.mjd + t1.mjd) / 2.0)


def asdf_to_dolphot_fits(src: Path, dst: Path) -> None:
    """
    Write a DOLPHOT ``romanmaskfits`` FITS file from a Roman ASDF product.

    Requires ``roman_datamodels``. Science, DQ, ERR, and VAR_POISSON are
    stored as image extensions; instrument cards go on the primary HDU.
    """
    try:
        import roman_datamodels as rdm
    except ImportError as exc:
        raise ImportError(
            'roman_datamodels is required to convert Roman ASDF products. '
            'Install it in the st123 environment before align --telescope roman.'
        ) from exc

    model = rdm.open(src)
    data = _crop_science(np.asarray(model.data))
    if data.shape != SCIENCE_SHAPE:
        raise ValueError(
            f'{src.name} science array is {data.shape}, expected {SCIENCE_SHAPE} '
            'or 4096x4096'
        )
    ny, nx = data.shape
    fits_wcs = model.meta.wcs.to_fits_sip(
        bounding_box=((-0.5, nx - 0.5), (-0.5, ny - 0.5))
    )
    instrument = str(getattr(model.meta.instrument, 'name', 'WFI') or 'WFI')
    detector = str(model.meta.instrument.detector)
    filter_name = str(model.meta.instrument.optical_element)
    exptime = float(model.meta.exposure.exposure_time)
    efftime = float(
        getattr(model.meta.exposure, 'effective_exposure_time', exptime) or exptime
    )
    mid_time = _exposure_mid_mjd(model.meta.exposure)
    cal_step = getattr(model.meta, 'cal_step', None)
    cal_flux = str(getattr(cal_step, 'flux', 'NONE') if cal_step is not None else 'NONE')
    phot = getattr(model.meta, 'photometry', None)

    primary = fits.PrimaryHDU()
    primary.header['TELESCOP'] = ('ROMAN', 'Observatory')
    primary.header['INSTRUME'] = (instrument, 'Instrument')
    primary.header['DETECTOR'] = (detector, 'Detector')
    primary.header['FILTER'] = (filter_name, 'Filter')
    primary.header['EFFTIME'] = (efftime, 'Effective exposure time [s]')
    primary.header['EXPTIME'] = (exptime, 'Exposure time [s]')
    if mid_time is not None:
        primary.header['MID_TIME'] = (mid_time, 'Mid-exposure time [MJD]')
    primary.header['CAL_FLUX'] = (cal_flux, 'Flux calibration step status')
    if phot is not None:
        photmjsr = getattr(phot, 'conversion_megajanskys', None)
        pixarea = getattr(phot, 'pixel_area', None)
        if photmjsr is not None:
            primary.header['PHOTMJSR'] = (
                float(photmjsr),
                'Flux density producing 1 DN/s [MJy/sr]',
            )
        if pixarea is not None:
            primary.header['PIXAREA'] = (float(pixarea), 'Nominal pixel area [sr]')

    def _ext(name: str, arr: np.ndarray, bitpix: str) -> fits.ImageHDU:
        cropped = _crop_science(arr)
        if cropped.shape != data.shape:
            cropped = np.zeros(data.shape, dtype=np.float32)
        if bitpix == 'uint32':
            payload = np.asarray(cropped, dtype=np.uint32)
        else:
            payload = np.asarray(cropped, dtype=np.float32)
        hdu = fits.ImageHDU(data=payload, header=fits_wcs)
        hdu.header['EXTNAME'] = name
        return hdu

    dq = np.asarray(getattr(model, 'dq', np.zeros(data.shape)))
    err = np.asarray(getattr(model, 'err', np.zeros(data.shape)))
    var = np.asarray(getattr(model, 'var_poisson', np.zeros(data.shape)))
    hdul = fits.HDUList(
        [
            primary,
            _ext('DATA', data, 'float32'),
            _ext('DQ', dq, 'uint32'),
            _ext('ERR', err, 'float32'),
            _ext('VAR_POISSON', var, 'float32'),
        ]
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    hdul.writeto(dst, overwrite=True)


def _output_name(src: Path) -> str:
    name = src.name
    if name.lower().endswith('.asdf'):
        return name[: -len('.asdf')] + '.fits'
    return name


def _science_index(hdul: fits.HDUList) -> int | None:
    for i, hdu in enumerate(hdul):
        name = str(hdu.name or '').upper()
        hdr = hdu.header
        if int(hdr.get('NAXIS', 0) or 0) != 2 or 'CRVAL1' not in hdr:
            continue
        if name in {'DATA', 'SCI'} or i == 0:
            return i
    return None


def _frame_touches_stamp(path: Path, stamp: WCS, margin_pix: float) -> bool:
    try:
        with fits.open(path, memmap=False) as hdul:
            idx = _science_index(hdul)
            if idx is None:
                return False
            hdr = hdul[idx].header
            w = WCS(hdr, naxis=2)
            nx = int(hdr['NAXIS1'])
            ny = int(hdr['NAXIS2'])
    except Exception as exc:
        logger.warning('Cannot test footprint of %s: %s', path.name, exc)
        return False
    corners = np.array([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], dtype=float)
    try:
        ra, dec = w.wcs_pix2world(corners[:, 0], corners[:, 1], 0)
        sx, sy = stamp.wcs_world2pix(ra, dec, 0)
    except Exception:
        return False
    snx, sny = stamp.pixel_shape
    return bool(
        np.any(np.isfinite(sx))
        and float(np.nanmin(sx)) < snx + margin_pix
        and float(np.nanmax(sx)) > -margin_pix
        and float(np.nanmin(sy)) < sny + margin_pix
        and float(np.nanmax(sy)) > -margin_pix
    )


def _measure_one(
    hdul: fits.HDUList,
    gaia: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    radius_arcsec: float,
    shift: tuple[float, float],
) -> list[tuple[float, float]]:
    idx = _science_index(hdul)
    if idx is None:
        return []
    g_ra, g_dec, _mag = gaia
    hdr = hdul[idx].header.copy()
    if 'CRVAL1' in hdr:
        hdr['CRVAL1'] = float(hdr['CRVAL1']) + shift[0]
        hdr['CRVAL2'] = float(hdr['CRVAL2']) + shift[1]
    w = WCS(hdr, naxis=2)
    data = np.asarray(hdul[idx].data, dtype=float)
    ny, nx = data.shape
    bad = ~np.isfinite(data)
    if 'DQ' in hdul and hdul['DQ'].data is not None:
        dq = np.asarray(hdul['DQ'].data)
        if dq.shape == data.shape:
            bad |= dq != 0
    try:
        scale = float(np.nanmedian(proj_plane_pixel_scales(w))) * 3600.0
        px, py = w.wcs_world2pix(g_ra, g_dec, 0)
    except Exception:
        return []
    if not np.isfinite(scale) or scale <= 0:
        return []
    r_pix = radius_arcsec / scale
    edge = r_pix + 3.0
    inside = (
        np.isfinite(px)
        & np.isfinite(py)
        & (px > edge)
        & (px < nx - 1 - edge)
        & (py > edge)
        & (py < ny - 1 - edge)
    )
    out: list[tuple[float, float]] = []
    for k in np.flatnonzero(inside)[:MATCH_TARGET]:
        try:
            xm, ym, flux = _centroid(
                data, bad, x0=float(px[k]), y0=float(py[k]), r_pix=r_pix
            )
        except Exception:
            continue
        if not (np.isfinite(xm) and np.isfinite(ym)) or flux <= 0:
            continue
        ra_m, dec_m = w.wcs_pix2world([xm], [ym], 0)
        dra = (float(g_ra[k] - ra_m[0]) + 180.0) % 360.0 - 180.0
        out.append((dra, float(g_dec[k] - dec_m[0])))
    return out


def _solve_gaia_shift(path: Path, gaia: tuple[np.ndarray, np.ndarray, np.ndarray]) -> dict[str, Any]:
    res: dict[str, Any] = {
        'ok': False,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'sigma_mas': 0.0,
        'n_match': 0,
        'reason': '',
    }
    if len(gaia[0]) == 0:
        res['reason'] = 'no_gaia'
        return res
    with fits.open(path, memmap=False) as hdul:
        coarse = _measure_one(
            hdul, gaia, radius_arcsec=COARSE_RADIUS_ARCSEC, shift=(0.0, 0.0)
        )
        d1, e1, sig1, n1 = _robust_offset(coarse)
        if n1 < MIN_MATCHES:
            res['reason'] = f'coarse_matches={n1}'
            return res
        fine = _measure_one(
            hdul, gaia, radius_arcsec=FINE_RADIUS_ARCSEC, shift=(d1, e1)
        )
    d2, e2, sig, n2 = _robust_offset(fine)
    if n2 < MIN_MATCHES:
        d2, e2, n2, sig = 0.0, 0.0, n1, sig1
    dra, ddec = d1 + d2, e1 + e2
    cosd = math.cos(math.radians(float(np.mean(gaia[1]))))
    shift_arcsec = math.hypot(dra * cosd, ddec) * 3600.0
    if not np.isfinite(shift_arcsec) or shift_arcsec > MAX_SHIFT_ARCSEC:
        res['reason'] = f'shift_too_large={shift_arcsec:.2f}arcsec'
        return res
    res.update(
        ok=True,
        dra_deg=float(dra),
        ddec_deg=float(ddec),
        sigma_mas=float(sig * 3.6e6),
        n_match=int(n2),
    )
    return res


def _apply_crval_shift(path: Path, dra: float, ddec: float, stats: dict) -> None:
    with fits.open(path, mode='update', memmap=False) as hdul:
        for hdu in hdul:
            hdr = hdu.header
            if 'CRVAL1' in hdr and 'CRVAL2' in hdr and stats.get('ok'):
                hdr['CRVAL1'] = float(hdr['CRVAL1']) + dra
                hdr['CRVAL2'] = float(hdr['CRVAL2']) + ddec
        ph = hdul[0].header
        ph['ALGNMODE'] = ('ROMAN_GAIA', 'JHAT-style Gaia CRVAL anchor')
        ph['ROMGAIA'] = (bool(stats.get('ok')), 'Gaia translation applied')
        ph['ROMGDRA'] = (float(dra) * 3600.0, 'applied dRA (arcsec, coord)')
        ph['ROMGDDE'] = (float(ddec) * 3600.0, 'applied dDec (arcsec)')
        ph['ROMGNM'] = (int(stats.get('n_match', 0)), 'Gaia matches used')
        ph['ROMGSIG'] = (float(stats.get('sigma_mas', 0.0)), 'match scatter (mas)')


def _align_one(
    src: str,
    dst: str,
    gaia: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {'src': src, 'dst': dst, 'ok': False, 'reason': '', 'copied': False}
    src_path = Path(src)
    dst_path = Path(dst)
    try:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if src_path.suffix.lower() == '.asdf':
            asdf_to_dolphot_fits(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)
        out['copied'] = True
    except Exception as exc:
        out['reason'] = f'copy_failed: {exc}'
        return out
    if gaia is None:
        stats: dict[str, Any] = {
            'ok': False,
            'reason': 'gaia_unavailable',
            'n_match': 0,
            'sigma_mas': 0.0,
            'dra_deg': 0.0,
            'ddec_deg': 0.0,
        }
    else:
        try:
            stats = _solve_gaia_shift(dst_path, gaia)
        except Exception as exc:
            stats = {
                'ok': False,
                'reason': f'solve_failed: {exc}',
                'n_match': 0,
                'sigma_mas': 0.0,
                'dra_deg': 0.0,
                'ddec_deg': 0.0,
            }
    try:
        _apply_crval_shift(
            dst_path,
            float(stats.get('dra_deg') or 0.0),
            float(stats.get('ddec_deg') or 0.0),
            stats,
        )
    except Exception as exc:
        stats = dict(stats, ok=False, reason=f'apply_failed: {exc}')
    out.update(stats)
    return out


def run_roman_alignment(
    base_dir: str | Path,
    *,
    ra: float | str,
    dec: float | str,
    stamp_arcmin: float = 6.0,
    ncores: int = 1,
    dry_run: bool = False,
) -> int:
    """
    Gaia-anchor Roman WFI frames that touch the stamp.

    Returns 0 when frames were copied (Gaia miss is a soft keep of the
    pipeline WCS) or when every frame misses the stamp. Returns 1 when no
    Roman images were found or none could be copied.
    """
    from st123.stages.alignment.graph_sync import sync_euclid_alignment_graph

    ra_deg, dec_deg = parse_sky_coord(ra, dec)
    reduction = euclid_reduction_dir(base_dir)
    frames = discover_roman_frames(reduction)
    if not frames:
        logger.error('No Roman images under %s/raw_roman or download/Roman', reduction)
        return 1
    stamp = build_stamp_wcs(
        ra_deg,
        dec_deg,
        stamp_arcmin=stamp_arcmin,
        pixel_scale_arcsec=ROMAN_PIXEL_SCALE_ARCSEC,
    )
    margin = 60.0 / ROMAN_PIXEL_SCALE_ARCSEC
    todo: list[tuple[Path, str]] = []
    for path in frames:
        filt = RomanWFIDataModel.filter_from_filename(path) or ''
        if filt.upper() in RomanWFIDataModel.SPECTROSCOPIC_ELEMENTS:
            logger.info('Skip %s (spectroscopic element)', path.name)
            continue
        if path.suffix.lower() != '.asdf' and not _frame_touches_stamp(path, stamp, margin):
            logger.info('Skip %s (misses %.1f arcmin stamp)', path.name, stamp_arcmin)
            continue
        if not filt:
            filt = 'UNKNOWN'
        todo.append((path, filt.upper()))
    logger.info('Roman align: %d/%d frame(s) selected', len(todo), len(frames))
    if not todo:
        logger.warning('No Roman frames intersect the stamp')
        return 0
    jhat_dir = roman_jhat_dir(reduction)
    if dry_run:
        for path, filt in todo:
            logger.info(
                '[dry-run] %s (%s) -> %s',
                path.name,
                filt,
                jhat_dir / _output_name(path),
            )
        return 0
    jhat_dir.mkdir(parents=True, exist_ok=True)
    try:
        gaia = _gaia_arrays(_load_gaia(reduction, ra_deg, dec_deg))
        # Re-apply the Roman magnitude window (the Euclid helper uses its own).
        mag = gaia[2]
        sel = (mag >= GAIA_MAG_RANGE[0]) & (mag <= GAIA_MAG_RANGE[1])
        if int(np.count_nonzero(sel)) >= MIN_MATCHES:
            gaia = (gaia[0][sel], gaia[1][sel], mag[sel])
        logger.info('Roman align: %d Gaia reference star(s)', len(gaia[0]))
    except Exception as exc:
        logger.warning('Gaia query failed (%s); keeping pipeline WCS', exc)
        gaia = None

    jobs = [
        (str(p), str(jhat_dir / _output_name(p)), gaia) for p, _f in todo
    ]
    # ASDF conversion is not picklable-cheap and roman_datamodels models
    # should stay in-process; still allow process workers for FITS copies.
    if int(ncores) > 1 and len(jobs) > 1 and all(not j[0].lower().endswith('.asdf') for j in jobs):
        with ProcessPoolExecutor(max_workers=int(ncores)) as pool:
            results = [f.result() for f in (pool.submit(_align_one, *j) for j in jobs)]
    else:
        results = [_align_one(*j) for j in jobs]

    filt_by_src = {str(p): f for p, f in todo}
    stats: dict[str, dict[str, Any]] = {}
    n_hard = n_soft = n_fail = 0
    for r in results:
        if not r.get('copied'):
            n_fail += 1
            logger.error('Roman align %s: %s', Path(r['src']).name, r.get('reason'))
            continue
        r['filter'] = filt_by_src.get(r['src'], '')
        stats[r['dst']] = r
        if r.get('ok'):
            n_hard += 1
            logger.info(
                'Roman align %s: dRA=%.3f dDec=%.3f arcsec n=%d sigma=%.0f mas',
                Path(r['dst']).name,
                float(r['dra_deg']) * 3600.0,
                float(r['ddec_deg']) * 3600.0,
                r['n_match'],
                r['sigma_mas'],
            )
        else:
            n_soft += 1
            logger.warning(
                'Roman align %s: Gaia match failed (%s); kept pipeline WCS',
                Path(r['dst']).name,
                r.get('reason'),
            )
    if stats:
        sync_euclid_alignment_graph(
            reduction,
            jhat_paths=list(stats),
            stats=stats,
            method=EDGE_METHOD,
            telescope='roman',
            instrument='WFI',
        )
    logger.info(
        'Roman align done: anchored=%d soft=%d copy_failed=%d',
        n_hard,
        n_soft,
        n_fail,
    )
    return 0 if stats else 1
