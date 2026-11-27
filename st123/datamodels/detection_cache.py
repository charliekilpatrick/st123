"""Persistent per-frame source detection cache (FITS BinTable extensions).

Align repeatedly re-runs DAOStarFinder on the same SCI pixels. This module
stores pixel-space detections once in the science FITS product under a
param-keyed ``ST123D*`` extension and always reuses that table on later
queries. Sky coordinates are derived from the *current* SCI WCS so CRVAL
shifts during harmonize / retie stay valid without re-detecting.

Never overwrite an existing matching extension -- detect only when absent.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from astropy.io import fits
from astropy.table import Table

from st123.datamodels.instrument import PathLike, as_datamodel, path_of

logger = logging.getLogger(__name__)

DETECTION_CACHE_VERSION = 1
# EXTNAME is 8 chars: ST123D{nsig*10:02d}{Z|N}  e.g. ST123D40Z, ST123D50N
_DEFAULT_NSIG = 4.0
_DEFAULT_FWHM = 2.5

__all__ = [
    'DETECTION_CACHE_VERSION',
    'detection_extname',
    'ensure_pixel_detections',
    'has_pixel_detections',
    'pixel_detections_to_skycoord',
    'read_pixel_detections',
    'skycoord_from_cache',
    'warm_detection_caches',
]


def detection_extname(
    *,
    nsig: float = _DEFAULT_NSIG,
    zero_mask: bool = True,
) -> str:
    """FITS EXTNAME for a detection-param set (max 8 chars)."""
    code = int(round(float(nsig) * 10.0))
    flag = 'Z' if zero_mask else 'N'
    return f'ST123D{code:02d}{flag}'


def has_pixel_detections(
    path: PathLike,
    *,
    nsig: float = _DEFAULT_NSIG,
    fwhm: float = _DEFAULT_FWHM,
    zero_mask: bool = True,
) -> bool:
    """True when a matching permanent detection extension already exists."""
    extname = detection_extname(nsig=nsig, zero_mask=zero_mask)
    try:
        with as_datamodel(path).open(memmap=True, sanitize=False) as hdul:
            if extname not in hdul:
                return False
            hdr = hdul[extname].header
            if int(hdr.get('ST123VER', -1) or -1) != DETECTION_CACHE_VERSION:
                return False
            if abs(float(hdr.get('ST123NSG', -1) or -1) - float(nsig)) > 1e-6:
                return False
            if abs(float(hdr.get('ST123FWH', -1) or -1) - float(fwhm)) > 1e-6:
                return False
            want_z = bool(zero_mask)
            have_z = bool(hdr.get('ST123ZMK', True))
            return want_z == have_z
    except Exception:
        return False


def read_pixel_detections(
    path: PathLike,
    *,
    nsig: float = _DEFAULT_NSIG,
    fwhm: float = _DEFAULT_FWHM,
    zero_mask: bool = True,
) -> dict[str, Any] | None:
    """
    Read permanent pixel detections without detecting.

    Returns ``None`` when the matching extension is absent. Keys:
    ``sci_order``, ``x``, ``y``, ``flux`` (1-d arrays), ``extname``.
    """
    if not has_pixel_detections(
        path, nsig=nsig, fwhm=fwhm, zero_mask=zero_mask
    ):
        return None
    extname = detection_extname(nsig=nsig, zero_mask=zero_mask)
    with as_datamodel(path).open(memmap=True, sanitize=False) as hdul:
        data = hdul[extname].data
        if data is None or len(data) == 0:
            return {
                'sci_order': np.asarray([], dtype=np.int16),
                'x': np.asarray([], dtype=np.float64),
                'y': np.asarray([], dtype=np.float64),
                'flux': np.asarray([], dtype=np.float64),
                'extname': extname,
            }
        return {
            'sci_order': np.asarray(data['SCIORD'], dtype=np.int16),
            'x': np.asarray(data['X'], dtype=np.float64),
            'y': np.asarray(data['Y'], dtype=np.float64),
            'flux': np.asarray(data['FLUX'], dtype=np.float64),
            'extname': extname,
        }


def _sci_indices(hdul: fits.HDUList) -> list[int]:
    idxs = [
        i
        for i, hdu in enumerate(hdul)
        if getattr(hdu, 'name', '').upper() == 'SCI'
    ]
    if idxs:
        return idxs
    out: list[int] = []
    for i, hdu in enumerate(hdul):
        data = getattr(hdu, 'data', None)
        if data is not None and getattr(data, 'ndim', 0) >= 2:
            out.append(i)
    return out


def _detect_all_sci(
    path: Path,
    *,
    nsig: float,
    fwhm: float,
    zero_mask: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run DAOStarFinder on every SCI; return sci_order, x, y, flux arrays."""
    from astropy.stats import sigma_clipped_stats
    from photutils.detection import DAOStarFinder

    sci_ords: list[int] = []
    xs: list[float] = []
    ys: list[float] = []
    fluxes: list[float] = []
    with as_datamodel(path).open(memmap=True, sanitize=False) as hdul:
        for sci_order, index in enumerate(_sci_indices(hdul)):
            ext = hdul[index]
            data = np.asarray(ext.data, dtype=float)
            if data.ndim > 2:
                data = data[0]
            mask = ~np.isfinite(data)
            if zero_mask:
                mask = mask | (data == 0)
            _, med, std = sigma_clipped_stats(
                data, mask=mask, sigma=3.0, maxiters=5
            )
            if not np.isfinite(std) or std <= 0:
                continue
            tbl = DAOStarFinder(
                fwhm=float(fwhm), threshold=float(nsig) * std
            )(data - med, mask=mask)
            if tbl is None or len(tbl) < 1:
                continue
            xcol = (
                'x_centroid' if 'x_centroid' in tbl.colnames else 'xcentroid'
            )
            ycol = (
                'y_centroid' if 'y_centroid' in tbl.colnames else 'ycentroid'
            )
            x = np.asarray(tbl[xcol], dtype=float)
            y = np.asarray(tbl[ycol], dtype=float)
            flux = np.asarray(tbl['flux'], dtype=float)
            for xi, yi, fi in zip(x, y, flux):
                if not (np.isfinite(xi) and np.isfinite(yi) and np.isfinite(fi)):
                    continue
                sci_ords.append(int(sci_order))
                xs.append(float(xi))
                ys.append(float(yi))
                fluxes.append(float(fi))
    return (
        np.asarray(sci_ords, dtype=np.int16),
        np.asarray(xs, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        np.asarray(fluxes, dtype=np.float64),
    )


def _write_detection_extension(
    path: Path,
    *,
    sci_order: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    flux: np.ndarray,
    nsig: float,
    fwhm: float,
    zero_mask: bool,
) -> None:
    """Append a permanent detection BinTable; never replace an existing one."""
    extname = detection_extname(nsig=nsig, zero_mask=zero_mask)
    table = Table(
        {
            'SCIORD': np.asarray(sci_order, dtype=np.int16),
            'X': np.asarray(x, dtype=np.float64),
            'Y': np.asarray(y, dtype=np.float64),
            'FLUX': np.asarray(flux, dtype=np.float64),
        }
    )
    hdu = fits.BinTableHDU(table, name=extname)
    hdu.header['ST123VER'] = (
        DETECTION_CACHE_VERSION,
        'st123 detection cache version',
    )
    hdu.header['ST123NSG'] = (float(nsig), 'DAOStarFinder nsigma threshold')
    hdu.header['ST123FWH'] = (float(fwhm), 'DAOStarFinder FWHM (pix)')
    hdu.header['ST123ZMK'] = (bool(zero_mask), 'mask SCI==0 pixels')
    hdu.header['ST123TEL'] = (
        str(as_datamodel(path).telescope or ''),
        'telescope at write',
    )
    hdu.header['ST123INS'] = (
        str(as_datamodel(path).instrument or ''),
        'instrument at write',
    )
    with fits.open(path, mode='update') as hdul:
        names = {
            str(getattr(h, 'name', '') or '').upper() for h in hdul
        }
        if extname.upper() in names:
            # Permanent: leave the existing table alone.
            return
        hdul.append(hdu)
        hdul.flush()
    logger.info(
        'Wrote permanent detection cache %s (%d sources) on %s',
        extname,
        int(x.size),
        path.name,
    )


def ensure_pixel_detections(
    path: PathLike,
    *,
    nsig: float = _DEFAULT_NSIG,
    fwhm: float = _DEFAULT_FWHM,
    zero_mask: bool = True,
) -> dict[str, Any]:
    """
    Return pixel detections, detecting + writing once when the cache is absent.

    Existing matching extensions are never overwritten.
    """
    resolved = path_of(path)
    existing = read_pixel_detections(
        resolved, nsig=nsig, fwhm=fwhm, zero_mask=zero_mask
    )
    if existing is not None:
        return existing
    sci, x, y, flux = _detect_all_sci(
        resolved, nsig=nsig, fwhm=fwhm, zero_mask=zero_mask
    )
    try:
        _write_detection_extension(
            resolved,
            sci_order=sci,
            x=x,
            y=y,
            flux=flux,
            nsig=nsig,
            fwhm=fwhm,
            zero_mask=zero_mask,
        )
    except Exception as exc:
        logger.warning(
            'Could not persist detection cache on %s: %s',
            resolved.name,
            exc,
        )
    return {
        'sci_order': sci,
        'x': x,
        'y': y,
        'flux': flux,
        'extname': detection_extname(nsig=nsig, zero_mask=zero_mask),
    }


def pixel_detections_to_skycoord(
    path: PathLike,
    detections: dict[str, Any],
    *,
    nbright: int = 400,
    sci_order: int | None = None,
):
    """
    Project cached pixel detections through the *current* SCI WCS.

    Returns an astropy ``SkyCoord`` or ``None`` when fewer than 5 sources
    survive. *sci_order* ``None`` stacks every chip (brightest *nbright*).
    """
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    import astropy.units as u

    sci = np.asarray(detections.get('sci_order'), dtype=np.int16)
    x = np.asarray(detections.get('x'), dtype=np.float64)
    y = np.asarray(detections.get('y'), dtype=np.float64)
    flux = np.asarray(detections.get('flux'), dtype=np.float64)
    if x.size < 1:
        return None
    ras: list[float] = []
    decs: list[float] = []
    fluxes: list[float] = []
    with as_datamodel(path).open(memmap=True, sanitize=False) as hdul:
        idxs = _sci_indices(hdul)
        if not idxs:
            return None
        orders = sorted(set(int(s) for s in sci.tolist()))
        if sci_order is not None:
            orders = [int(sci_order)]
        for order in orders:
            if order < 0 or order >= len(idxs):
                continue
            sel = sci == int(order)
            if not np.any(sel):
                continue
            try:
                wcs = WCS(hdul[idxs[order]].header, hdul, naxis=2)
            except Exception:
                continue
            try:
                ra, dec = wcs.pixel_to_world_values(x[sel], y[sel])
            except Exception:
                continue
            ras.extend(np.asarray(ra, dtype=float).tolist())
            decs.extend(np.asarray(dec, dtype=float).tolist())
            fluxes.extend(flux[sel].tolist())
    if len(ras) < 5:
        return None
    order = np.argsort(np.asarray(fluxes))[::-1][: int(nbright)]
    return SkyCoord(
        np.asarray(ras, dtype=float)[order] * u.deg,
        np.asarray(decs, dtype=float)[order] * u.deg,
    )


def skycoord_from_cache(
    path: PathLike,
    *,
    nbright: int = 400,
    nsig: float = _DEFAULT_NSIG,
    fwhm: float = _DEFAULT_FWHM,
    zero_mask: bool = True,
    sci_order: int | None = None,
):
    """Ensure permanent detections, then return sky positions for matching."""
    det = ensure_pixel_detections(
        path, nsig=nsig, fwhm=fwhm, zero_mask=zero_mask
    )
    return pixel_detections_to_skycoord(
        path, det, nbright=nbright, sci_order=sci_order
    )


def _warm_one(job: dict[str, Any]) -> dict[str, Any]:
    """
    ProcessPool worker: persist default + QA detection caches.

    Never raises -- returns ``{'ok': True/False, ...}`` so inline test
    pools and spawn workers can both soft-fail bad products.
    """
    path = Path(job['path'])
    try:
        ensure_pixel_detections(
            path,
            nsig=float(job.get('nsig', _DEFAULT_NSIG)),
            fwhm=float(job.get('fwhm', _DEFAULT_FWHM)),
            zero_mask=bool(job.get('zero_mask', True)),
        )
        # Relative QA uses 5-sigma without zero-mask.
        ensure_pixel_detections(
            path,
            nsig=5.0,
            fwhm=float(job.get('fwhm', _DEFAULT_FWHM)),
            zero_mask=False,
        )
        return {'ok': True, 'path': str(path), 'name': path.name}
    except Exception as exc:
        return {
            'ok': False,
            'path': str(path),
            'name': path.name,
            'error': f'{type(exc).__name__}: {exc}',
        }


def warm_detection_caches(
    paths: Sequence[PathLike],
    *,
    workers: int = 1,
    nsig: float = _DEFAULT_NSIG,
    fwhm: float = _DEFAULT_FWHM,
    zero_mask: bool = True,
) -> dict[str, Any]:
    """
    Persist detection caches for many frames (serial or ProcessPool).

    Safe to call repeatedly: existing extensions are left untouched.
    """
    resolved = [path_of(p) for p in paths if Path(p).is_file()]
    jobs = [
        {
            'path': str(p),
            'nsig': float(nsig),
            'fwhm': float(fwhm),
            'zero_mask': bool(zero_mask),
        }
        for p in resolved
    ]
    report = {'n_total': len(jobs), 'n_ok': 0, 'n_failed': 0, 'failed': []}
    if not jobs:
        return report

    def _ingest(result: dict[str, Any], job: dict[str, Any]) -> None:
        if result.get('ok'):
            report['n_ok'] += 1
            return
        report['n_failed'] += 1
        report['failed'].append(
            {
                'path': result.get('path') or job['path'],
                'error': result.get('error') or 'warm failed',
            }
        )

    n_workers = max(1, min(int(workers), len(jobs)))
    if n_workers <= 1:
        for job in jobs:
            _ingest(_warm_one(job), job)
        return report

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        futs = {pool.submit(_warm_one, job): job for job in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                _ingest(fut.result(), job)
            except Exception as exc:
                report['n_failed'] += 1
                report['failed'].append(
                    {'path': job['path'], 'error': str(exc)}
                )
    return report
