"""
Sky / WCS helpers for lock-tree rigid transforms.

Provides:
* WCS-accurate conversion of JHAT pixel offsets to (dRA, dDec)
* CRVAL header shifts for FITS/SIP consumers
* Optional GWCS compose+persist for JWST ASDF products (gated)

ASCII-only module (st123 source policy).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

PathLike = str | Path

# Env gate for GWCS-aware persist. Default on after probe verification; set
# ST123_GWCS_SHIFT=0 to force CRVAL/SIP-only (legacy) for A/B checks.
_GWCS_ENV = 'ST123_GWCS_SHIFT'


def gwcs_shift_enabled() -> bool:
    """Return True when GWCS-aware sky shifts are allowed."""
    raw = os.environ.get(_GWCS_ENV, '1').strip().lower()
    return raw not in {'0', 'false', 'no', 'off'}


def load_image_wcs(path: PathLike):
    """
    Load the best available celestial WCS for *path*.

    Prefers JWST ``ImageModel.meta.wcs`` (GWCS) when present and usable;
    otherwise falls back to the SCI (or primary) FITS WCS.
    """
    path_s = str(Path(path).expanduser().resolve())
    try:
        from jwst.datamodels import ImageModel

        model = ImageModel(path_s)
        wcs = getattr(getattr(model, 'meta', None), 'wcs', None)
        if wcs is not None:
            return wcs, 'gwcs', model
    except Exception as exc:
        logger.debug('ImageModel WCS unavailable for %s: %s', path_s, exc)

    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(path_s, memmap=True) as hdul:
        for hdu in hdul:
            hdr = hdu.header
            extname = str(hdr.get('EXTNAME', '') or '').upper()
            if hdu is not hdul[0] and extname not in {'', 'SCI', 'SCIENCE', 'PRIMARY'}:
                continue
            try:
                wcs = WCS(hdr, naxis=2)
            except Exception:
                continue
            if getattr(wcs, 'has_celestial', False):
                return wcs, 'fits', None
    raise ValueError(f'no celestial WCS found in {path_s}')


def _eval_wcs(wcs, x: float, y: float) -> tuple[float, float]:
    """Evaluate *wcs* at pixel (x, y); return (ra_deg, dec_deg)."""
    if hasattr(wcs, 'pixel_to_world_values'):
        ra, dec = wcs.pixel_to_world_values(x, y)
        return float(np.asarray(ra).ravel()[0]), float(np.asarray(dec).ravel()[0])
    # gwcs.WCS callable
    ra, dec = wcs(x, y)
    return float(np.asarray(ra).ravel()[0]), float(np.asarray(dec).ravel()[0])


def _crpix_xy(wcs, shape: tuple[int, int] | None = None) -> tuple[float, float]:
    """Return a stable reference pixel near the array / CRPIX center."""
    # Prefer CRPIX when present on FITS WCS.
    crpix = getattr(getattr(wcs, 'wcs', None), 'crpix', None)
    if crpix is not None and len(crpix) >= 2:
        # FITS CRPIX is 1-indexed; convert to 0-indexed for pixel_to_world.
        return float(crpix[0]) - 1.0, float(crpix[1]) - 1.0
    if shape is not None and len(shape) >= 2:
        ny, nx = int(shape[-2]), int(shape[-1])
        return (nx - 1) / 2.0, (ny - 1) / 2.0
    # GWCS bounding_box: ((xmin,xmax),(ymin,ymax)) in pixel coords.
    bb = getattr(wcs, 'bounding_box', None) or getattr(wcs, 'pixel_bounds', None)
    if bb is not None:
        try:
            (x0, x1), (y0, y1) = bb
            return 0.5 * (float(x0) + float(x1)), 0.5 * (float(y0) + float(y1))
        except Exception:
            pass
    return 0.0, 0.0


def pixel_offset_to_sky_deg(
    path_or_wcs: PathLike | Any,
    dx_px: float,
    dy_px: float,
    *,
    ref_xy: tuple[float, float] | None = None,
    pixel_scale_arcsec: float | None = None,
) -> tuple[float, float]:
    """
    Convert a JHAT-style pixel offset to (dRA, dDec) in degrees via WCS.

    Evaluates the WCS at ``ref_xy`` and ``ref_xy + (dx, dy)``. Falls back to a
    TAN approximation with *pixel_scale_arcsec* (default 0.031) only when no
    WCS can be loaded.

    Parameters
    ----------
    path_or_wcs :
        FITS path or an already-loaded WCS / GWCS object.
    dx_px, dy_px :
        Pixel offsets (JHAT xshift / yshift convention).
    ref_xy :
        Optional reference pixel (0-indexed). Default: CRPIX or array center.
    pixel_scale_arcsec :
        Fallback scale for the TAN approximation.
    """
    wcs = path_or_wcs
    shape = None
    if isinstance(path_or_wcs, (str, Path)):
        try:
            wcs, _kind, model = load_image_wcs(path_or_wcs)
            if model is not None and getattr(model, 'data', None) is not None:
                shape = tuple(model.data.shape)
        except Exception as exc:
            logger.warning(
                'WCS pixel->sky failed for %s (%s); using TAN approx',
                path_or_wcs,
                exc,
            )
            scale = float(pixel_scale_arcsec if pixel_scale_arcsec is not None else 0.031)
            return (-float(dx_px) * scale) / 3600.0, (float(dy_px) * scale) / 3600.0

    x0, y0 = ref_xy if ref_xy is not None else _crpix_xy(wcs, shape)
    ra0, dec0 = _eval_wcs(wcs, x0, y0)
    ra1, dec1 = _eval_wcs(wcs, x0 + float(dx_px), y0 + float(dy_px))
    return float(ra1 - ra0), float(dec1 - dec0)


def guess_offset_to_sky_deg(
    guess_offset_px: tuple[float, float],
    *,
    wcs_path: PathLike | None = None,
    pixel_scale_arcsec: float = 0.031,
) -> tuple[float, float]:
    """
    Convert a JHAT pixel guess offset into (dRA, dDec) degrees.

    When *wcs_path* is set, uses :func:`pixel_offset_to_sky_deg`. Otherwise
    falls back to a rough TAN with *pixel_scale_arcsec*.
    """
    dx_px, dy_px = float(guess_offset_px[0]), float(guess_offset_px[1])
    if wcs_path is not None:
        return pixel_offset_to_sky_deg(
            wcs_path,
            dx_px,
            dy_px,
            pixel_scale_arcsec=pixel_scale_arcsec,
        )
    dra_arcsec = -dx_px * float(pixel_scale_arcsec)
    ddec_arcsec = dy_px * float(pixel_scale_arcsec)
    return dra_arcsec / 3600.0, ddec_arcsec / 3600.0


def apply_crval_shift_to_fits(
    path: PathLike,
    dra_deg: float,
    ddec_deg: float,
    *,
    comment: str = 'st123: lock-tree rigid sky',
) -> int:
    """
    Add (dRA, dDec) in degrees to CRVAL on primary and SCI-like HDUs.

    Returns the number of headers updated. Does not touch the ASDF/GWCS
    extension (see :func:`apply_sky_translation`).
    """
    from astropy.io import fits

    path_s = str(Path(path).expanduser().resolve())
    n = 0
    with fits.open(path_s, mode='update') as hdul:
        for hdu in hdul:
            hdr = hdu.header
            if 'CRVAL1' not in hdr or 'CRVAL2' not in hdr:
                continue
            extname = str(hdr.get('EXTNAME', '') or '').upper()
            if hdu is not hdul[0] and extname and extname not in {
                'SCI',
                'SCIENCE',
                'PRIMARY',
            }:
                if getattr(hdu, 'data', None) is None:
                    continue
            hdr['CRVAL1'] = (
                float(hdr['CRVAL1']) + float(dra_deg),
                f'{comment} dRA',
            )
            hdr['CRVAL2'] = (
                float(hdr['CRVAL2']) + float(ddec_deg),
                f'{comment} dDec',
            )
            n += 1
        hdul.flush()
    return n


def _has_asdf_extension(path: PathLike) -> bool:
    from astropy.io import fits

    try:
        with fits.open(path, memmap=True) as hdul:
            return any(str(h.name).upper() == 'ASDF' for h in hdul)
    except Exception:
        return False


def apply_gwcs_sky_shift(
    path: PathLike,
    dra_deg: float,
    ddec_deg: float,
    *,
    comment: str = 'st123: lock-tree GWCS sky',
    update_sip: bool = True,
) -> dict[str, Any]:
    """
    Compose a lon/lat Shift onto the JWST GWCS and persist via ImageModel.

    ``ImageModel.save`` does **not** refresh SCI CRVAL. FITS readers are synced
    by rewriting the SCI WCS from the new GWCS via ``to_fits_sip`` (preferred).
    A bare CRVAL add is used only when SIP rewrite fails -- never *before* SIP,
    which would leave a stale dual-WCS residual on top of the intended shift.

    Returns a status dict.
    """
    path_s = str(Path(path).expanduser().resolve())
    report: dict[str, Any] = {
        'path': path_s,
        'method': 'gwcs',
        'ok': False,
        'sip': False,
        'crval': 0,
        'error': None,
    }
    if not _has_asdf_extension(path_s):
        report['error'] = 'no ASDF extension'
        return report
    try:
        from astropy.modeling.models import Shift
        from astropy.io import fits
        from gwcs import WCS as GWCS
        from jwst.datamodels import ImageModel

        model = ImageModel(path_s)
        wcs = model.meta.wcs
        if wcs is None:
            report['error'] = 'meta.wcs is None'
            return report
        new_fwd = wcs.forward_transform | (Shift(float(dra_deg)) & Shift(float(ddec_deg)))
        new_wcs = GWCS([(wcs.input_frame, new_fwd), (wcs.output_frame, None)])
        model.meta.wcs = new_wcs
        model.save(path_s, overwrite=True)

        if update_sip:
            try:
                shape = tuple(model.data.shape)
                ny, nx = int(shape[-2]), int(shape[-1])
                bb = ((0.0, float(nx - 1)), (0.0, float(ny - 1)))
                sip = new_wcs.to_fits_sip(bounding_box=bb, max_pix_error=0.01)
                with fits.open(path_s, mode='update') as hdul:
                    hdr = hdul['SCI'].header
                    for key, val in sip.items():
                        if str(key).startswith('NAXIS'):
                            continue
                        try:
                            hdr[key] = val
                        except Exception:
                            continue
                    # Record that FITS WCS was refreshed from GWCS.
                    hdr['ST123GWS'] = (True, comment)
                    hdul.flush()
                report['sip'] = True
                report['ok'] = True
                return report
            except Exception as exc:
                logger.debug('to_fits_sip skipped for %s: %s', path_s, exc)

        # SIP unavailable: fall back to CRVAL-only so FITS readers move at all.
        n_crval = apply_crval_shift_to_fits(
            path_s, dra_deg, ddec_deg, comment=comment
        )
        report['crval'] = int(n_crval)
        report['ok'] = n_crval > 0
        if not report['ok']:
            report['error'] = 'SIP failed and no CRVAL headers'
        return report
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        logger.warning('GWCS sky shift failed for %s: %s', path_s, exc)
        return report


def fits_gwcs_sky_mismatch_mas(
    path: PathLike,
    *,
    xy: tuple[float, float] | None = None,
) -> dict[str, float]:
    """
    Measure |GWCS - FITS| sky disagreement at a reference pixel, in mas.

    Returns keys ``dra_mas``, ``ddec_mas``, ``abs_mas``. Raises if either WCS
    layer is unavailable.
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    path_s = str(Path(path).expanduser().resolve())
    wcs_g, kind, model = load_image_wcs(path_s)
    if kind != 'gwcs' or model is None:
        raise ValueError(f'no GWCS ImageModel WCS for {path_s}')
    if xy is None:
        shape = tuple(model.data.shape) if model.data is not None else None
        xy = _crpix_xy(wcs_g, shape)
    ra_g, dec_g = _eval_wcs(wcs_g, float(xy[0]), float(xy[1]))
    with fits.open(path_s, memmap=True) as hdul:
        hdr = hdul['SCI'].header if 'SCI' in hdul else hdul[0].header
        wcs_f = WCS(hdr, naxis=2)
    ra_f, dec_f = wcs_f.pixel_to_world_values(float(xy[0]), float(xy[1]))
    dra = (float(ra_g) - float(ra_f)) * np.cos(np.deg2rad(float(dec_g))) * 3.6e6
    ddec = (float(dec_g) - float(dec_f)) * 3.6e6
    return {
        'dra_mas': float(dra),
        'ddec_mas': float(ddec),
        'abs_mas': float(np.hypot(dra, ddec)),
        'x': float(xy[0]),
        'y': float(xy[1]),
    }

def apply_sky_translation(
    path: PathLike,
    dra_deg: float,
    ddec_deg: float,
    *,
    comment: str = 'st123: lock-tree rigid sky',
    prefer_gwcs: bool | None = None,
) -> dict[str, Any]:
    """
    Apply a sky translation to a FITS product.

    When *prefer_gwcs* is True (default from :func:`gwcs_shift_enabled`) and
    the file has an ASDF extension, use :func:`apply_gwcs_sky_shift`. On
    failure or when disabled, fall back to CRVAL-only.

    Returns a status dict with ``method`` in ``{'gwcs','crval'}``.
    """
    use_gwcs = gwcs_shift_enabled() if prefer_gwcs is None else bool(prefer_gwcs)
    if use_gwcs and _has_asdf_extension(path):
        report = apply_gwcs_sky_shift(
            path, dra_deg, ddec_deg, comment=comment, update_sip=True
        )
        if report.get('ok'):
            return report
        logger.info(
            'GWCS shift unavailable for %s (%s); CRVAL fallback',
            path,
            report.get('error'),
        )
    n = apply_crval_shift_to_fits(path, dra_deg, ddec_deg, comment=comment)
    return {
        'path': str(Path(path).expanduser().resolve()),
        'method': 'crval',
        'ok': n > 0,
        'crval': int(n),
        'sip': False,
        'error': None if n > 0 else 'no CRVAL headers',
    }


def select_hub_l3_inputs(
    paths: list[str],
    *,
    max_frames: int | None,
    seed: int = 0,
) -> list[str]:
    """
    Cap hub Image3 inputs while preserving footprint coverage.

    When *max_frames* is None or >= len(paths), return *paths* unchanged.
    Otherwise keep a deterministic dither/module-strided subset of size
    *max_frames* (first/last always kept when possible).
    """
    if not paths:
        return []
    if max_frames is None or int(max_frames) <= 0 or len(paths) <= int(max_frames):
        return list(paths)
    n = int(max_frames)
    if n == 1:
        return [paths[0]]
    # Stride through sorted names for stability across runs.
    ordered = sorted(paths, key=lambda p: Path(p).name)
    idx = np.linspace(0, len(ordered) - 1, num=n, dtype=int)
    # Unique while preserving order.
    seen: set[int] = set()
    out: list[str] = []
    for i in idx:
        ii = int(i)
        if ii in seen:
            continue
        seen.add(ii)
        out.append(ordered[ii])
    # Pad if linspace collided.
    for p in ordered:
        if len(out) >= n:
            break
        if p not in out:
            out.append(p)
    del seed  # reserved for future random dither sampling
    return out[:n]
