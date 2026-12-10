"""
Thin Euclid (VIS + NISP) absolute alignment against Gaia DR3.

JHAT has no Euclid instrument driver (``st_wcs_align`` expects HST/JWST
datamodels). This stage is the Euclid extension of that absolute-WCS step:
one rigid Gaia sky offset per multi-extension FITS (MEF), applied to
``CRVAL1/2`` on every WCS-carrying extension. Calibrated frames already
carry a per-detector TPV WCS, so the fit is translation-only. Inputs are never modified: each MEF is copied to
``reduction/jhat_euclid/<basename>`` first, and one ``AlignmentGraph`` edge
(``method='euclid_gaia'``) is recorded per frame. When the Gaia match fails the
pipeline WCS is kept and a soft (unlocked) edge is recorded instead.

This module also hosts small helpers shared with the Euclid mosaic stage
(frame discovery, filter identification, stamp WCS, footprint test).
"""

from __future__ import annotations

import logging
import math
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clip
from astropy.table import Table
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

logger = logging.getLogger(__name__)

__all__ = [
    'EUCLID_FILTERS',
    'EUCLID_PIXEL_SCALE_ARCSEC',
    'build_stamp_wcs',
    'discover_euclid_frames',
    'dq_bad_mask',
    'euclid_filter_for_file',
    'euclid_frame_ext_names',
    'euclid_jhat_dir',
    'euclid_reduction_dir',
    'ext_overlaps_stamp',
    'list_sci_extensions',
    'parse_sky_coord',
    'partner_data',
    'run_euclid_alignment',
]

EUCLID_FILTERS: tuple[str, ...] = ('VIS', 'NIR_Y', 'NIR_J', 'NIR_H')
# Native pixel scales (arcsec/pix) used for stamps and coadds.
EUCLID_PIXEL_SCALE_ARCSEC: dict[str, float] = {
    'VIS': 0.101,
    'NIR_Y': 0.30,
    'NIR_J': 0.30,
    'NIR_H': 0.30,
}

# Gaia selection / match tuning (thin translation-only anchor).
GAIA_CONE_RADIUS_DEG = 0.6
GAIA_MAG_RANGE = (16.0, 20.5)
COARSE_RADIUS_ARCSEC = 2.0
FINE_RADIUS_ARCSEC = 0.6
MIN_MATCHES = 5
MAX_SHIFT_ARCSEC = 5.0
MATCH_TARGET = 200
MATCH_PER_EXT = 40
STAMP_MARGIN_ARCSEC = 60.0
EDGE_METHOD = 'euclid_gaia'
SOFT_SIGMA_MAS = 1000.0


# ---------------------------------------------------------------------------
# Shared helpers (also used by st123.stages.mosaic.euclid_coadd)
# ---------------------------------------------------------------------------


def parse_sky_coord(ra: object, dec: object) -> tuple[float, float]:
    """Return ICRS ``(ra_deg, dec_deg)`` from degrees or sexagesimal input."""
    try:
        return float(ra), float(dec)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        pass
    sc = SkyCoord(str(ra), str(dec), unit=(u.hourangle, u.deg), frame='icrs')
    return float(sc.ra.deg), float(sc.dec.deg)


def euclid_reduction_dir(base_dir: str | Path) -> Path:
    """Reduction workdir for *base_dir* (project root or reduction dir)."""
    from st123.scripts.utils.options import resolve_reduction_dir

    return Path(resolve_reduction_dir(Path(base_dir).expanduser()))


def euclid_jhat_dir(reduction: str | Path) -> Path:
    """``<reduction>/jhat_euclid`` (aligned Euclid MEF copies)."""
    return Path(reduction) / 'jhat_euclid'


def _project_root(reduction: Path) -> Path:
    return reduction.parent if reduction.name == 'reduction' else reduction


def discover_euclid_frames(reduction: str | Path) -> list[Path]:
    """
    Find calibrated Euclid MEFs.

    Prefers ``reduction/raw_euclid`` (symlinks from ``link-raw``), then
    ``<project>/download/Euclid``. Returns sorted unique paths by basename.
    """
    red = Path(reduction).expanduser().resolve()
    roots = [red / 'raw_euclid', _project_root(red) / 'download' / 'Euclid']
    for root in roots:
        if not root.is_dir():
            continue
        seen: dict[str, Path] = {}
        for p in sorted(root.rglob('*.fits')):
            name = p.name
            if name.lower().endswith('.sky.fits') or name.startswith('.'):
                continue
            if not p.is_file():  # broken symlink
                continue
            seen.setdefault(name, p)
        if seen:
            return [seen[k] for k in sorted(seen)]
    return []


def euclid_filter_for_file(path: str | Path) -> str | None:
    """
    Normalized filter (``VIS`` / ``NIR_Y`` / ``NIR_J`` / ``NIR_H``) for a MEF.

    Uses the PRIMARY header (``INSTRUME`` / ``FILTER`` / ``FWA_POS``), then the
    file name. Returns ``None`` for non-imaging or unidentifiable products.
    """
    from st123.stages.download.euclid import normalize_euclid_filter

    p = Path(path)
    try:
        hdr = fits.getheader(p, 0)
    except Exception as exc:
        logger.warning('Cannot read %s: %s', p.name, exc)
        return None
    gwa = str(hdr.get('GWA_POS') or '').strip().upper()
    if gwa and gwa not in ('OPEN', 'NONE', 'UNKNOWN') and (
        gwa.startswith(('RGS', 'BGS', 'GRISM'))
    ):
        return None
    inst = str(hdr.get('INSTRUME') or '').strip().upper()
    name = p.name.upper()
    if inst == 'VIS' or '_VIS_' in name or name.startswith('EUC_VIS'):
        return 'VIS'
    for key in ('FILTER', 'FWA_POS'):
        val = normalize_euclid_filter(hdr.get(key))
        if val in EUCLID_FILTERS:
            return val
    for tok, filt in (('_Y-', 'NIR_Y'), ('_J-', 'NIR_J'), ('_H-', 'NIR_H')):
        if tok in name:
            return filt
    return None


def list_sci_extensions(hdul: fits.HDUList) -> list[int]:
    """Indices of 2-D image extensions named ``SCI`` / ``*.SCI`` with a WCS."""
    import warnings

    out: list[int] = []
    # Euclid MEFs carry many non-standard / binary-junk cards; verifying every
    # HDU floods logs and can take minutes per file.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=fits.verify.VerifyWarning)
        warnings.simplefilter('ignore')
        for i, hdu in enumerate(hdul):
            if i == 0:
                continue
            name = str(hdu.name or '').upper()
            if not (name == 'SCI' or name.endswith('.SCI')):
                continue
            hdr = hdu.header
            if int(hdr.get('NAXIS', 0)) != 2 or 'CRVAL1' not in hdr:
                continue
            out.append(i)
    return out


def euclid_frame_ext_names(sci_name: str) -> dict[str, list[str]]:
    """Partner extension name candidates (RMS, DQ/FLG) for a SCI extension."""
    up = str(sci_name).upper()
    stem = up[: -len('SCI')] if up.endswith('SCI') else up
    return {
        'rms': [stem + 'RMS'],
        'dq': [stem + 'DQ', stem + 'FLG'],
    }


def build_stamp_wcs(
    ra: float,
    dec: float,
    *,
    stamp_arcmin: float,
    pixel_scale_arcsec: float,
) -> WCS:
    """
    North-up TAN stamp centered on (*ra*, *dec*), square, side *stamp_arcmin*.

    ``pixel_shape`` is set so callers can read ``(nx, ny)``.
    """
    n = max(1, int(math.ceil(float(stamp_arcmin) * 60.0 / float(pixel_scale_arcsec))))
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [float(ra), float(dec)]
    w.wcs.crpix = [(n + 1) / 2.0, (n + 1) / 2.0]
    scale = float(pixel_scale_arcsec) / 3600.0
    w.wcs.cdelt = [-scale, scale]
    w.wcs.cunit = ['deg', 'deg']
    w.wcs.radesys = 'ICRS'
    w.pixel_shape = (n, n)
    return w


def _edge_pixels(nx: int, ny: int, n: int = 9) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n)
    xs = np.concatenate([t * (nx - 1), t * (nx - 1), np.zeros(n), np.full(n, nx - 1.0)])
    ys = np.concatenate([np.zeros(n), np.full(n, ny - 1.0), t * (ny - 1), t * (ny - 1)])
    return xs, ys


def ext_overlaps_stamp(
    header: fits.Header,
    stamp_wcs: WCS,
    *,
    margin_pix: float = 0.0,
) -> tuple[int, int, int, int] | None:
    """
    Stamp-pixel bounding box ``(x0, x1, y0, y1)`` (half-open) of an extension.

    Returns ``None`` when the extension footprint misses the stamp (expanded
    by *margin_pix*) or its WCS is unusable.
    """
    import warnings

    nx = int(header.get('NAXIS1', 0))
    ny = int(header.get('NAXIS2', 0))
    if nx < 2 or ny < 2:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            w = WCS(header, naxis=2)
            xs, ys = _edge_pixels(nx, ny)
            ra, dec = w.wcs_pix2world(xs, ys, 0)
            sx, sy = stamp_wcs.wcs_world2pix(ra, dec, 0)
    except Exception:
        return None
    if not (np.all(np.isfinite(sx)) and np.all(np.isfinite(sy))):
        return None
    snx, sny = stamp_wcs.pixel_shape
    x0 = int(math.floor(np.min(sx) - margin_pix))
    x1 = int(math.ceil(np.max(sx) + margin_pix)) + 1
    y0 = int(math.floor(np.min(sy) - margin_pix))
    y1 = int(math.ceil(np.max(sy) + margin_pix)) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, int(snx)), min(y1, int(sny))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, x1, y0, y1


def _frame_touches_stamp(path: Path, stamp_wcs: WCS, margin_pix: float) -> bool:
    """True if any SCI extension (header-only check) overlaps the stamp."""
    try:
        with fits.open(path, memmap=True) as hdul:
            for i in list_sci_extensions(hdul):
                if ext_overlaps_stamp(hdul[i].header, stamp_wcs, margin_pix=margin_pix):
                    return True
    except Exception as exc:
        logger.warning('Cannot inspect %s: %s', path.name, exc)
    return False


# ---------------------------------------------------------------------------
# Gaia anchoring
# ---------------------------------------------------------------------------


def _load_gaia(reduction: Path, ra: float, dec: float) -> Table:
    """Gaia DR3 cone around the stamp center (cached under ``catalogs/``)."""
    from st123.stages.alignment.gaia_catalog import fetch_gaia_cone

    cache_dir = reduction / 'catalogs'
    cache = cache_dir / f'euclid_gaia_dr3_{ra:.4f}_{dec:+.4f}.ecsv'
    if cache.is_file():
        try:
            tab = Table.read(cache, format='ascii.ecsv')
            logger.info('Euclid Gaia cache %s (%d sources)', cache.name, len(tab))
            return tab
        except Exception as exc:
            logger.warning('Ignoring unreadable Gaia cache %s: %s', cache, exc)
    coord = SkyCoord(ra * u.deg, dec * u.deg, frame='icrs')
    tab = fetch_gaia_cone(coord, GAIA_CONE_RADIUS_DEG * u.deg, dr='gaiadr3')
    keep = [c for c in ('ra', 'dec', 'phot_g_mean_mag') if c in tab.colnames]
    tab = tab[keep]
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tab.write(cache, format='ascii.ecsv', overwrite=True)
    except Exception as exc:
        logger.warning('Could not cache Gaia table: %s', exc)
    return tab


def _gaia_arrays(tab: Table) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(ra, dec, mag)`` sorted by magnitude, restricted to usable stars."""
    ra = np.asarray(tab['ra'], dtype=float)
    dec = np.asarray(tab['dec'], dtype=float)
    if 'phot_g_mean_mag' in tab.colnames:
        mag = np.ma.filled(np.ma.asarray(tab['phot_g_mean_mag'], dtype=float), np.nan)
    else:
        mag = np.full(ra.shape, 19.0)
    ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mag)
    sel = ok & (mag >= GAIA_MAG_RANGE[0]) & (mag <= GAIA_MAG_RANGE[1])
    if int(np.count_nonzero(sel)) < 10:
        sel = ok & (mag <= 21.0)
    ra, dec, mag = ra[sel], dec[sel], mag[sel]
    order = np.argsort(mag)
    return ra[order], dec[order], mag[order]


# DQ flag names (HIERARCH MSK_FLAG_<NAME> = <bit>) treated as unusable; the
# same set DOLPHOT's nispmask masks as BAD or SATUR. Other flags are benign
# (e.g. HOT / LOW QE warnings) and set on nearly every pixel.
_DQ_BAD_FLAGS = frozenset(
    {
        'DISCONNECTED', 'ZEROQE', 'BADBASE', 'SUPERQE', 'RTN', 'SNOWBALL',
        'NLMODFAIL', 'PERSIST', 'COSMIC', 'GHOST', 'FLOWER', 'SATUR',
    }
)


def partner_data(hdul: fits.HDUList, names: Iterable[str], shape: tuple[int, ...]):
    """First same-shape partner extension (RMS / DQ) data, else ``None``."""
    for nm in names:
        if nm in hdul:
            data = hdul[nm].data
            if data is not None and data.shape == tuple(shape):
                return data
    return None


def dq_bad_mask(hdul: fits.HDUList, names: Iterable[str], shape: tuple[int, ...]):
    """
    Boolean mask of unusable pixels from the DQ/FLG extension, or ``None``.

    Only flags listed in ``_DQ_BAD_FLAGS`` count; the bit positions come from
    the extension's ``MSK_FLAG_*`` header cards. Without those cards no DQ
    masking is applied (finite / RMS checks still apply).
    """
    for nm in names:
        if nm not in hdul:
            continue
        hdu = hdul[nm]
        bits = 0
        for key, val in hdu.header.items():
            k = str(key).upper()
            if k.startswith('MSK_FLAG_') and k[len('MSK_FLAG_'):] in _DQ_BAD_FLAGS:
                try:
                    bits |= 1 << int(val)
                except (TypeError, ValueError):
                    continue
        if bits == 0 or hdu.data is None or hdu.data.shape != tuple(shape):
            continue
        return (np.asarray(hdu.data).astype(np.uint32) & np.uint32(bits)) != 0
    return None


def _measure_offsets(
    hdul: fits.HDUList,
    gaia: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    radius_arcsec: float,
    shift: tuple[float, float],
) -> list[tuple[float, float]]:
    """
    Per-star sky corrections ``(gaia - measured)`` in degrees (RA, Dec).

    *shift* is a trial ``(dRA, dDec)`` already added to each extension CRVAL.
    """
    import warnings

    from st123.stages.alignment.gaia_simple import _centroid

    g_ra, g_dec, _mag = gaia
    out: list[tuple[float, float]] = []
    for idx in list_sci_extensions(hdul):
        if len(out) >= MATCH_TARGET:
            break
        hdr = hdul[idx].header
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            w = WCS(hdr, naxis=2)
        w.wcs.crval = np.asarray(w.wcs.crval, dtype=float) + np.asarray(shift, dtype=float)
        nx, ny = int(hdr['NAXIS1']), int(hdr['NAXIS2'])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                px, py = w.wcs_world2pix(g_ra, g_dec, 0)
                scale = float(np.nanmedian(proj_plane_pixel_scales(w))) * 3600.0
        except Exception:
            continue
        if not np.isfinite(scale) or scale <= 0:
            continue
        r_pix = radius_arcsec / scale
        edge = r_pix + 3.0
        inside = (
            np.isfinite(px) & np.isfinite(py)
            & (px > edge) & (px < nx - 1 - edge)
            & (py > edge) & (py < ny - 1 - edge)
        )
        cand = np.flatnonzero(inside)[:MATCH_PER_EXT]
        if cand.size == 0:
            continue
        data = hdul[idx].data
        if data is None:
            continue
        data = np.asarray(data, dtype=float)
        bad = ~np.isfinite(data)
        names = euclid_frame_ext_names(str(hdul[idx].name))
        dq_bad = dq_bad_mask(hdul, names['dq'], data.shape)
        if dq_bad is not None:
            bad |= dq_bad
        for k in cand:
            try:
                xm, ym, flux = _centroid(
                    data, bad, x0=float(px[k]), y0=float(py[k]), r_pix=r_pix
                )
            except Exception:
                continue
            if not (np.isfinite(xm) and np.isfinite(ym)) or flux <= 0:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                ra_m, dec_m = w.wcs_pix2world([xm], [ym], 0)
            dra = float(g_ra[k] - ra_m[0])
            dra = (dra + 180.0) % 360.0 - 180.0
            out.append((dra, float(g_dec[k] - dec_m[0])))
    return out


def _robust_offset(
    rows: Sequence[tuple[float, float]],
) -> tuple[float, float, float, int]:
    """Sigma-clipped median ``(dra, ddec, sigma_deg, n_kept)``."""
    arr = np.asarray(rows, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0, 0
    keep = np.ones(len(arr), dtype=bool)
    for col in range(2):
        clipped = sigma_clip(arr[:, col], sigma=3.0, maxiters=5, masked=True)
        keep &= ~np.asarray(np.ma.getmaskarray(clipped))
    kept = arr[keep]
    if len(kept) == 0:
        return 0.0, 0.0, 0.0, 0
    sig = float(np.hypot(np.std(kept[:, 0]), np.std(kept[:, 1])))
    return float(np.median(kept[:, 0])), float(np.median(kept[:, 1])), sig, int(len(kept))


def _solve_gaia_shift(
    path: Path,
    gaia: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, Any]:
    """Two-pass Gaia sky-offset measurement for one MEF (read-only)."""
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
        coarse = _measure_offsets(
            hdul, gaia, radius_arcsec=COARSE_RADIUS_ARCSEC, shift=(0.0, 0.0)
        )
        d1, e1, _s1, n1 = _robust_offset(coarse)
        if n1 < MIN_MATCHES:
            res['reason'] = f'coarse_matches={n1}'
            return res
        fine = _measure_offsets(
            hdul, gaia, radius_arcsec=FINE_RADIUS_ARCSEC, shift=(d1, e1)
        )
    d2, e2, sig, n2 = _robust_offset(fine)
    if n2 < MIN_MATCHES:
        # Keep the coarse solution when the fine pass is too sparse.
        d2, e2, n2 = 0.0, 0.0, n1
        sig = _s1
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


def _apply_crval_shift(path: Path, dra: float, ddec: float, stats: dict) -> int:
    """Shift CRVAL1/2 on every WCS-carrying HDU of *path* (header-only edit)."""
    n = 0
    with fits.open(path, mode='update', memmap=False) as hdul:
        for hdu in hdul:
            hdr = hdu.header
            if 'CRVAL1' in hdr and 'CRVAL2' in hdr:
                hdr['CRVAL1'] = float(hdr['CRVAL1']) + dra
                hdr['CRVAL2'] = float(hdr['CRVAL2']) + ddec
                n += 1
        ph = hdul[0].header
        ph['EUCGAIA'] = (bool(stats.get('ok')), 'st123: thin Gaia CRVAL anchor')
        ph['EUCGDRA'] = (float(dra) * 3600.0, 'applied dRA (arcsec, coord)')
        ph['EUCGDDE'] = (float(ddec) * 3600.0, 'applied dDec (arcsec)')
        ph['EUCGNM'] = (int(stats.get('n_match', 0)), 'Gaia matches used')
        ph['EUCGSIG'] = (float(stats.get('sigma_mas', 0.0)), 'match scatter (mas)')
    return n


def _align_one(
    src: str,
    dst: str,
    gaia: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> dict[str, Any]:
    """Copy *src* to *dst*, solve and apply the Gaia shift. Never raises."""
    out: dict[str, Any] = {'src': src, 'dst': dst, 'ok': False, 'reason': ''}
    try:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    except Exception as exc:
        out['reason'] = f'copy_failed: {exc}'
        out['copied'] = False
        return out
    out['copied'] = True
    stats: dict[str, Any]
    if gaia is None:
        stats = {'ok': False, 'reason': 'gaia_unavailable', 'n_match': 0, 'sigma_mas': 0.0}
    else:
        try:
            stats = _solve_gaia_shift(Path(src), gaia)
        except Exception as exc:
            stats = {'ok': False, 'reason': f'solve_failed: {exc}', 'n_match': 0, 'sigma_mas': 0.0}
    stats.setdefault('dra_deg', 0.0)
    stats.setdefault('ddec_deg', 0.0)
    try:
        if stats['ok']:
            _apply_crval_shift(Path(dst), stats['dra_deg'], stats['ddec_deg'], stats)
        else:
            _apply_crval_shift(Path(dst), 0.0, 0.0, stats)
    except Exception as exc:
        stats = dict(stats, ok=False, reason=f'apply_failed: {exc}')
    out.update(stats)
    return out


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------


def run_euclid_alignment(
    base_dir: str | Path,
    *,
    ra: float | str,
    dec: float | str,
    stamp_arcmin: float = 12.0,
    ncores: int = 1,
    dry_run: bool = False,
) -> int:
    """
    Gaia-anchor Euclid MEFs that touch the stamp and write ``jhat_euclid``.

    Parameters
    ----------
    base_dir : path-like
        Project root or reduction workdir.
    ra, dec : float or str
        Stamp center (ICRS degrees or sexagesimal); also the Gaia cone center.
    stamp_arcmin : float, optional
        Stamp side; frames whose SCI extensions miss the stamp (plus a
        1 arcmin margin) are skipped.
    ncores : int, optional
        Worker processes for per-frame Gaia matching.
    dry_run : bool, optional
        Log the plan without copying, querying Gaia, or writing the graph.

    Returns
    -------
    int
        ``0`` on success (frames processed or soft-skipped), ``1`` when no
        Euclid frames could be found or copied.
    """
    from st123.stages.alignment.graph_sync import sync_euclid_alignment_graph

    ra_deg, dec_deg = parse_sky_coord(ra, dec)
    reduction = euclid_reduction_dir(base_dir)
    frames = discover_euclid_frames(reduction)
    if not frames:
        logger.error(
            'No Euclid MEFs under %s/raw_euclid or download/Euclid', reduction
        )
        return 1

    stamp = build_stamp_wcs(
        ra_deg,
        dec_deg,
        stamp_arcmin=stamp_arcmin,
        pixel_scale_arcsec=EUCLID_PIXEL_SCALE_ARCSEC['VIS'],
    )
    margin_pix = STAMP_MARGIN_ARCSEC / EUCLID_PIXEL_SCALE_ARCSEC['VIS']
    todo: list[tuple[Path, str]] = []
    for path in frames:
        filt = euclid_filter_for_file(path)
        if filt is None:
            logger.info('Skip %s (not a Euclid imaging frame)', path.name)
            continue
        if not _frame_touches_stamp(path, stamp, margin_pix):
            logger.info('Skip %s (misses %.1f arcmin stamp)', path.name, stamp_arcmin)
            continue
        todo.append((path, filt))
    logger.info('Euclid align: %d/%d frame(s) touch the stamp', len(todo), len(frames))
    if not todo:
        logger.warning('No Euclid frames intersect the stamp; nothing to align')
        return 0

    jhat_dir = euclid_jhat_dir(reduction)
    if dry_run:
        for path, filt in todo:
            logger.info('[dry-run] %s (%s) -> %s', path.name, filt, jhat_dir / path.name)
        return 0

    jhat_dir.mkdir(parents=True, exist_ok=True)
    gaia: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    try:
        gaia = _gaia_arrays(_load_gaia(reduction, ra_deg, dec_deg))
        logger.info('Euclid align: %d Gaia reference star(s)', len(gaia[0]))
    except Exception as exc:
        logger.warning('Gaia query failed (%s); keeping pipeline WCS', exc)
        gaia = None

    jobs = [(str(p), str(jhat_dir / p.name), gaia) for p, _f in todo]
    results: list[dict[str, Any]] = []
    if int(ncores) > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=int(ncores)) as pool:
            futs = [pool.submit(_align_one, *j) for j in jobs]
            results = [f.result() for f in futs]
    else:
        results = [_align_one(*j) for j in jobs]

    filt_by_src = {str(p): f for p, f in todo}
    stats: dict[str, dict[str, Any]] = {}
    n_hard = n_soft = n_fail = 0
    for r in results:
        if not r.get('copied'):
            n_fail += 1
            logger.error('Euclid align %s: %s', Path(r['src']).name, r['reason'])
            continue
        filt = filt_by_src[r['src']]
        r['filter'] = filt
        stats[r['dst']] = r
        if r['ok']:
            n_hard += 1
            logger.info(
                'Euclid align %s: dRA=%.3f dDec=%.3f arcsec n=%d sigma=%.0f mas',
                Path(r['dst']).name,
                r['dra_deg'] * 3600.0,
                r['ddec_deg'] * 3600.0,
                r['n_match'],
                r['sigma_mas'],
            )
        else:
            n_soft += 1
            logger.warning(
                'Euclid align %s: Gaia match failed (%s); kept pipeline WCS',
                Path(r['dst']).name,
                r['reason'],
            )

    sync_euclid_alignment_graph(
        reduction, jhat_paths=list(stats), stats=stats
    )
    logger.info(
        'Euclid align done: anchored=%d soft=%d copy_failed=%d',
        n_hard,
        n_soft,
        n_fail,
    )
    return 0 if stats else 1
