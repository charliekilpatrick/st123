"""
Multi-telescope footprint helpers for JWST mosaic box-splitting.

When deciding whether a mosaic box exceeds ``N_max``, count overlapping
NIRCam science frames **plus** weight footprints from MIRI and HST ACS/WFC3
chips so dual-mode fields split before DOLPHOT warmstart stacks become too
deep.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import shapely
from st123.datamodels import as_datamodel
from astropy.wcs import WCS

from st123.utils.helpers import get_instrument

logger = logging.getLogger(__name__)

PathLike = str | Path

# Instruments whose chips count toward multi-telescope N_max (not mosaicked
# as JWST science in the NIRCam mosaic step).
_HST_WEIGHT_INSTS = frozenset({'acs', 'wfc3'})


def _candidate_jhat_dirs(work: Path, *, telescope: str) -> list[Path]:
    """Prefer dedicated jhat_* trees, then legacy ``jhat/``."""
    tel = telescope.lower()
    preferred = work / ('jhat_hst' if tel == 'hst' else 'jhat_jwst')
    legacy = work / 'jhat'
    out: list[Path] = []
    for d in (preferred, legacy):
        if d.is_dir() and d not in out:
            out.append(d)
    return out


def sky_polygons_from_fits(path: PathLike) -> list[shapely.Polygon]:
    """
    Sky polygon of every readout chip in *path*.

    Same inventory as :meth:`InstrumentDataModel.readout_chips`: the
    celestial WCS of each science image (WFPC2's four chips, ACS/WFC's
    two, a WFC3/UVIS subarray window, Euclid ``DET*.SCI``). ``S_REGION``
    is used only for an extension that has no celestial WCS.
    """
    path = Path(path)
    try:
        chips = as_datamodel(path).readout_chips()
    except Exception as exc:
        logger.warning('Could not read footprints from %s: %s', path, exc)
        return []
    return [chip['polygon'] for chip in chips if chip.get('polygon') is not None]


def project_sky_polygons_to_wcs(
    sky_pgons: Sequence[shapely.Polygon],
    wcs_opt: WCS,
) -> list[shapely.Polygon]:
    """Project sky polygons into the pixel frame of *wcs_opt*."""
    out: list[shapely.Polygon] = []
    for pgon in sky_pgons:
        try:
            sky = np.asarray(list(pgon.exterior.coords)[:-1], dtype=float)
            if sky.ndim != 2 or sky.shape[0] < 3:
                continue
            x, y = wcs_opt.all_world2pix(sky[:, 0], sky[:, 1], 0)
            xy = np.column_stack((np.asarray(x, dtype=float), np.asarray(y, dtype=float)))
            if not np.all(np.isfinite(xy)):
                continue
            pix = shapely.Polygon(xy)
            if pix.is_valid and pix.area > 0:
                out.append(pix)
        except Exception as exc:
            logger.debug('Skip sky->pix projection: %s', exc)
    return out


def _is_miri_name(name: str) -> bool:
    n = name.lower()
    return 'mir' in n or 'miri' in n


def _is_jwst_name(name: str) -> bool:
    return name.lower().startswith('jw')


def collect_footprint_weight_paths(
    reduction_dir: PathLike,
    *,
    exclude: Iterable[PathLike] | None = None,
    include_miri_raw: bool = True,
    include_hst: bool = True,
    include_miri: bool = True,
) -> list[Path]:
    """
    Gather MIRI + HST ACS/WFC3 FITS whose footprints should weight JWST N_max.

    Search order for MIRI: ``jhat_jwst`` / ``jhat`` MIRI JHAT, then
    ``raw/*mir*_cal.fits`` when JHAT is not yet available (NIRCam mosaic before
    MIRI align). HST: ``jhat_hst`` / ``jhat`` ACS and WFC3 only (no WFPC2).

    Pass ``include_hst=False`` when the science set is already HST (do not
    inflate HST-only box splits with same-mission siblings). Pass
    ``include_miri=False`` to skip MIRI weight discovery.
    """
    work = Path(reduction_dir).expanduser().resolve()
    exclude_set = {Path(p).resolve() for p in (exclude or [])}
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        rp = path.resolve()
        if rp in seen or rp in exclude_set:
            return
        if not path.is_file():
            return
        seen.add(rp)
        found.append(path)

    n_miri_jhat = 0
    if include_miri:
        # MIRI JHAT (preferred) under JWST jhat tree / legacy jhat
        for jhat in _candidate_jhat_dirs(work, telescope='jwst'):
            for p in sorted(jhat.glob('*_jhat.fits')):
                if _is_jwst_name(p.name) and _is_miri_name(p.name):
                    before = len(found)
                    _add(p)
                    if len(found) > before:
                        n_miri_jhat += 1

        # MIRI raw cal only when JHAT is not ready yet (avoid double-counting)
        if include_miri_raw and n_miri_jhat == 0:
            raw = work / 'raw'
            if raw.is_dir():
                for p in sorted(raw.glob('jw*mir*_cal.fits')):
                    _add(p)

    # HST ACS/WFC3 JHAT (per-MEF; chips expanded later via S_REGION)
    if include_hst:
        for jhat in _candidate_jhat_dirs(work, telescope='hst'):
            for p in sorted(jhat.glob('*_jhat.fits')):
                if _is_jwst_name(p.name) or p.name.lower().startswith('coadd_'):
                    continue
                if 'l3_ref' in p.parts:
                    continue
                try:
                    inst = get_instrument(p).split('_')[0].lower()
                except Exception:
                    continue
                if inst in _HST_WEIGHT_INSTS:
                    _add(p)

    logger.info(
        'Footprint weights: %d file(s) (MIRI JHAT/raw + HST ACS/WFC3)',
        len(found),
    )
    return found


def build_weight_pgons(
    weight_files: Sequence[PathLike],
    wcs_opt: WCS,
) -> np.ndarray:
    """
    Build pixel-frame polygons for *weight_files* on *wcs_opt*.

    Each ACS/WFC SCI chip with ``S_REGION`` becomes one weight polygon.
    """
    pix_pgons: list[shapely.Polygon] = []
    for path in weight_files:
        sky = sky_polygons_from_fits(path)
        if not sky:
            continue
        pix_pgons.extend(project_sky_polygons_to_wcs(sky, wcs_opt))
    logger.info(
        'Footprint weights: %d chip/frame polygon(s) from %d file(s)',
        len(pix_pgons),
        len(weight_files),
    )
    return np.array(pix_pgons, dtype=object)
