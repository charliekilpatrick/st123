"""
Roman WFI native-scale coadds on stamps of at most 6 arcmin.

Each imaging filter is reprojected from the aligned FITS in
``reduction/jhat_roman`` (fallback ``reduction/raw_roman``) onto a north-up
TAN stamp at 0.11 arcsec/pix and combined with inverse-variance weights from
the ERR extension (uniform when ERR is missing). This is the Roman stand-in
for AstroDrizzle: ``reproject`` mean combination, not drizzle, because WFI
level-2 files are single detectors rather than HST MEFs.

A requested field larger than :data:`ROMAN_MAX_STAMP_ARCMIN` is tiled into
``reduction/reference/group_0/ref_N/``. Each tile is subdivided again, then
split by frame list, when the overlapping detectors would exceed the DOLPHOT
image cap. ``box.json`` records that tile's center, side, and frame names.
Coadd basenames come from
:meth:`RomanWFIDataModel.l3_coadd_basename`
(``coadd_{group}_{ref}_wfi_{filter}_i2d.fits``).
"""

from __future__ import annotations

import json
import logging
import math
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from st123.datamodels.roman.wfi import RomanWFIDataModel
from st123.stages.alignment.euclid_align import (
    build_stamp_wcs,
    euclid_reduction_dir,
    parse_sky_coord,
)
from st123.stages.alignment.roman_align import (
    ROMAN_PIXEL_SCALE_ARCSEC,
    _science_index,
    discover_roman_frames,
    roman_jhat_dir,
)

logger = logging.getLogger(__name__)

__all__ = [
    'ROMAN_MAX_STAMP_ARCMIN',
    'ROMAN_MIN_SPLIT_ARCMIN',
    'layout_roman_tiles',
    'run_roman_mosaic',
    'subdivide_roman_members',
]

# One ref_N coadd. A WFI SCA is ~7.5 arcmin, so 6 arcmin stays one detector
# scale without a 30k-pixel canvas.
ROMAN_MAX_STAMP_ARCMIN = 6.0
# Stop spatial quartering here; remaining frames are chunked by count.
ROMAN_MIN_SPLIT_ARCMIN = 1.5
_STAMP_MARGIN_PIX = 2.0


class RomanFrame(NamedTuple):
    path: Path
    filt: str
    ra: np.ndarray | None
    dec: np.ndarray | None


def _collect(reduction: Path) -> tuple[dict[str, list[Path]], str]:
    jhat = roman_jhat_dir(reduction)
    source = 'jhat_roman'
    paths = sorted(jhat.glob('*.fits')) if jhat.is_dir() else []
    paths = [p for p in paths if not p.name.lower().endswith('.sky.fits')]
    if not paths:
        source = 'raw_roman'
        logger.warning('No aligned Roman frames in %s; using raw frames', jhat)
        paths = [
            p for p in discover_roman_frames(reduction) if p.suffix.lower() == '.fits'
        ]
    groups: dict[str, list[Path]] = {f: [] for f in RomanWFIDataModel.FILTERS}
    for p in paths:
        filt = RomanWFIDataModel.filter_from_filename(p)
        if filt is None:
            try:
                filt = str(fits.getval(p, 'FILTER', 0) or '').upper() or None
            except Exception:
                filt = None
        if filt in groups:
            groups[filt].append(p)
    return groups, source


def _load_layer(path: Path) -> tuple[np.ndarray, WCS, np.ndarray] | None:
    # uint32 DQ is stored with BZERO, which astropy will not memmap.
    with fits.open(path, memmap=False) as hdul:
        idx = _science_index(hdul)
        if idx is None or hdul[idx].data is None:
            return None
        data = np.asarray(hdul[idx].data, dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            wcs = WCS(hdul[idx].header, naxis=2)
        bad = ~np.isfinite(data)
        err = None
        if 'ERR' in hdul and hdul['ERR'].data is not None:
            err_arr = np.asarray(hdul['ERR'].data)
            if err_arr.shape == data.shape:
                err = err_arr.astype(np.float32)
                bad |= ~np.isfinite(err) | (err <= 0)
        if 'DQ' in hdul and hdul['DQ'].data is not None:
            dq = np.asarray(hdul['DQ'].data)
            if dq.shape == data.shape:
                bad |= dq != 0
        if err is not None:
            wgt = np.where(bad, 0.0, 1.0 / np.maximum(err.astype(np.float64) ** 2, 1e-12))
        else:
            wgt = (~bad).astype(np.float64)
        if not np.any(wgt > 0):
            return None
        clean = np.where(bad, 0.0, data).astype(np.float32)
        return clean, wcs, wgt.astype(np.float32)


def _write_coadd(
    filt: str,
    paths: list[Path],
    stamp: WCS,
    out_path: Path,
) -> dict[str, Any] | None:
    from reproject import reproject_interp
    from reproject.mosaicking import reproject_and_coadd

    inputs: list[tuple[np.ndarray, WCS]] = []
    weights: list[np.ndarray] = []
    used: list[str] = []
    for path in paths:
        try:
            layer = _load_layer(path)
        except Exception as exc:
            logger.warning('Skip %s: %s', path.name, exc)
            layer = None
        if layer is None:
            continue
        data, wcs, wgt = layer
        inputs.append((data, wcs))
        weights.append(wgt)
        used.append(path.name)
    if not inputs:
        logger.warning('No Roman %s frames intersect the stamp', filt)
        return None
    # pixel_shape is (nx, ny); reproject wants (ny, nx).
    shape = (int(stamp.pixel_shape[1]), int(stamp.pixel_shape[0]))
    logger.info('Roman mosaic %s: %d frame(s) -> %s %s', filt, len(inputs), out_path.name, shape)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        coadd, footprint = reproject_and_coadd(
            inputs,
            stamp,
            shape_out=shape,
            input_weights=weights,
            reproject_function=reproject_interp,
            combine_function='mean',
            match_background=False,
        )
    coadd = np.where(np.asarray(footprint) > 0, np.asarray(coadd), 0.0).astype(np.float32)
    hdr = stamp.to_header()
    hdr['TELESCOP'] = 'ROMAN'
    hdr['INSTRUME'] = 'WFI'
    hdr['FILTER'] = filt
    hdr['BUNIT'] = 'ELECTRONS/S'
    hdr['COMMENT'] = 'st123 roman coadd: reproject_and_coadd inverse-variance mean'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=coadd, header=hdr).writeto(out_path, overwrite=True)
    wht_path = out_path.with_name('wht_' + out_path.name)
    fits.PrimaryHDU(data=np.asarray(footprint, dtype=np.float32), header=hdr.copy()).writeto(
        wht_path, overwrite=True
    )
    return {'filter': filt, 'path': str(out_path), 'frames': used}


def layout_roman_tiles(
    field_arcmin: float,
    *,
    max_arcmin: float = ROMAN_MAX_STAMP_ARCMIN,
) -> list[tuple[float, float, float]]:
    """Tile centers ``(dra_arcmin, ddec_arcmin, side_arcmin)`` covering *field*.

    Offsets are sky arcminutes from the field center (RA is east, before the
    ``cos(dec)`` correction). A field of at most *max_arcmin* is one tile of
    that requested side. Larger fields are an equal grid whose side is at
    most *max_arcmin* and whose union is the field square.
    """
    field = float(field_arcmin)
    cap = float(max_arcmin)
    if field <= 0 or cap <= 0:
        raise ValueError(f'field and max stamp must be > 0 (got {field}, {cap})')
    if field <= cap + 1e-9:
        return [(0.0, 0.0, field)]
    n = int(math.ceil(field / cap))
    side = field / float(n)
    coords = [(-field / 2.0) + (i + 0.5) * side for i in range(n)]
    return [(dra, ddec, side) for ddec in coords for dra in coords]


def subdivide_roman_members(
    dra: float,
    ddec: float,
    side: float,
    members: Sequence[Any],
    covers: Callable[[Any, float, float, float], bool],
    *,
    max_frames: int,
    min_arcmin: float,
) -> list[tuple[float, float, float, list[Any]]]:
    """Split one tile until each piece has at most *max_frames* members.

    Members that miss the tile are dropped. Spatial quartering stops at
    *min_arcmin*; a piece that is still over the cap is then cut into
    contiguous frame chunks that share the same center and side.
    """
    cap = int(max_frames)
    if cap < 1:
        raise ValueError(f'max_frames must be >= 1 (got {max_frames})')
    hit = [member for member in members if covers(member, dra, ddec, side)]
    if not hit:
        return []
    hit.sort(key=lambda member: str(getattr(getattr(member, 'path', member), 'name', member)))
    if len(hit) <= cap or float(side) <= float(min_arcmin) + 1e-9:
        if len(hit) <= cap:
            return [(float(dra), float(ddec), float(side), hit)]
        return [
            (float(dra), float(ddec), float(side), hit[i : i + cap])
            for i in range(0, len(hit), cap)
        ]
    half = float(side) / 2.0
    quarter = half / 2.0
    pieces: list[tuple[float, float, float, list[Any]]] = []
    for ddec_q in (-quarter, quarter):
        for dra_q in (-quarter, quarter):
            pieces.extend(
                subdivide_roman_members(
                    float(dra) + dra_q,
                    float(ddec) + ddec_q,
                    half,
                    hit,
                    covers,
                    max_frames=cap,
                    min_arcmin=min_arcmin,
                )
            )
    return pieces


def _offset_sky(
    ra_deg: float,
    dec_deg: float,
    dra_arcmin: float,
    ddec_arcmin: float,
) -> tuple[float, float]:
    cosd = max(math.cos(math.radians(dec_deg)), 1e-6)
    return (
        float(ra_deg) + (float(dra_arcmin) / 60.0) / cosd,
        float(dec_deg) + float(ddec_arcmin) / 60.0,
    )


def _corners_hit_stamp(
    ra: np.ndarray,
    dec: np.ndarray,
    stamp: WCS,
    margin_pix: float,
) -> bool:
    try:
        sx, sy = stamp.wcs_world2pix(
            np.asarray(ra, dtype=float),
            np.asarray(dec, dtype=float),
            0,
        )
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


def _footprint(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        with fits.open(path, memmap=False) as hdul:
            idx = _science_index(hdul)
            if idx is None:
                return None
            hdr = hdul[idx].header
            nx = int(hdr['NAXIS1'])
            ny = int(hdr['NAXIS2'])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                wcs = WCS(hdr, naxis=2)
            corners = np.array(
                [[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]],
                dtype=float,
            )
            ra, dec = wcs.wcs_pix2world(corners[:, 0], corners[:, 1], 0)
    except Exception as exc:
        logger.warning('Cannot read footprint of %s: %s', path.name, exc)
        return None
    return np.asarray(ra, dtype=float), np.asarray(dec, dtype=float)


def _load_frames(groups: dict[str, list[Path]]) -> list[RomanFrame]:
    frames: list[RomanFrame] = []
    for filt, paths in groups.items():
        for path in paths:
            foot = _footprint(path)
            if foot is None:
                frames.append(RomanFrame(path, filt, None, None))
            else:
                frames.append(RomanFrame(path, filt, foot[0], foot[1]))
    return frames


def _covers_factory(ra0: float, dec0: float):
    def covers(frame: RomanFrame, dra: float, ddec: float, side: float) -> bool:
        if frame.ra is None or frame.dec is None:
            return True
        cra, cdec = _offset_sky(ra0, dec0, dra, ddec)
        stamp = build_stamp_wcs(
            cra,
            cdec,
            stamp_arcmin=side,
            pixel_scale_arcsec=ROMAN_PIXEL_SCALE_ARCSEC,
        )
        return _corners_hit_stamp(frame.ra, frame.dec, stamp, _STAMP_MARGIN_PIX)

    return covers


def _plan_refs(
    ra_deg: float,
    dec_deg: float,
    field_arcmin: float,
    frames: list[RomanFrame],
    *,
    max_frames: int,
) -> list[tuple[float, float, float, list[RomanFrame]]]:
    covers = _covers_factory(ra_deg, dec_deg)
    planned: list[tuple[float, float, float, list[RomanFrame]]] = []
    for dra, ddec, side in layout_roman_tiles(field_arcmin):
        planned.extend(
            subdivide_roman_members(
                dra,
                ddec,
                side,
                frames,
                covers,
                max_frames=max_frames,
                min_arcmin=ROMAN_MIN_SPLIT_ARCMIN,
            )
        )
    planned.sort(
        key=lambda item: (
            item[1],
            item[0],
            item[3][0].path.name if item[3] else '',
        )
    )
    return planned


def _mosaic_one_ref(job: dict[str, Any]) -> dict[str, Any]:
    """Write one ``ref_N`` coadd set. Safe to run in a process pool."""
    ra = float(job['ra'])
    dec = float(job['dec'])
    side = float(job['stamp_arcmin'])
    box = int(job['box'])
    outdir = Path(job['outdir'])
    stamp = build_stamp_wcs(
        ra,
        dec,
        stamp_arcmin=side,
        pixel_scale_arcsec=ROMAN_PIXEL_SCALE_ARCSEC,
    )
    written: list[dict[str, Any]] = []
    for filt, names in job['filters']:
        info = _write_coadd(
            filt,
            [Path(name) for name in names],
            stamp,
            outdir / RomanWFIDataModel.l3_coadd_basename(0, box, filt),
        )
        if info:
            written.append(info)
    return {
        'box': box,
        'ra': ra,
        'dec': dec,
        'stamp_arcmin': side,
        'frames': list(job['frames']),
        'coadds': written,
        'outdir': str(outdir),
    }


def _write_ledger(outdir: Path, payload: dict[str, Any]) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / 'box.json').write_text(json.dumps(payload, indent=2) + '\n')


def run_roman_mosaic(
    base_dir: str | Path,
    *,
    ra: float | str,
    dec: float | str,
    stamp_arcmin: float = 6.0,
    ncores: int = 1,
    dry_run: bool = False,
    nmax: int | None = None,
) -> int:
    """Reproject Roman WFI frames into per-filter 0.11 arcsec/pix coadds.

    *stamp_arcmin* is the field to cover. Each ``ref_N`` is at most
    :data:`ROMAN_MAX_STAMP_ARCMIN`. *nmax* is the DOLPHOT image cap per ref
    (default :data:`DOLPHOT_MAX_NIMG`).
    """
    from st123.stages.photometry.dolphot_split import DOLPHOT_MAX_NIMG

    ra_deg, dec_deg = parse_sky_coord(ra, dec)
    field = float(stamp_arcmin)
    cap = int(DOLPHOT_MAX_NIMG if nmax is None else nmax)
    reduction = euclid_reduction_dir(base_dir)
    groups, source = _collect(reduction)
    if not any(groups.values()):
        logger.error('No Roman imaging frames under %s (%s)', reduction, source)
        return 1
    frames = _load_frames(groups)
    planned = _plan_refs(ra_deg, dec_deg, field, frames, max_frames=cap)
    if not planned:
        logger.error('No Roman frames intersect the %.2f arcmin field', field)
        return 1
    sides = sorted({round(side, 4) for _dra, _ddec, side, _hit in planned})
    logger.info(
        'Roman field %.2f arcmin -> %d ref(s), tile side(s) %s arcmin '
        '(max %.1f, DOLPHOT cap %d frames)',
        field,
        len(planned),
        ', '.join(f'{side:.2f}' for side in sides),
        ROMAN_MAX_STAMP_ARCMIN,
        cap,
    )
    group = reduction / 'reference' / 'group_0'
    jobs: list[dict[str, Any]] = []
    for box, (dra, ddec, side, hit) in enumerate(planned):
        cra, cdec = _offset_sky(ra_deg, dec_deg, dra, ddec)
        by_filt: dict[str, list[str]] = {}
        for frame in hit:
            by_filt.setdefault(frame.filt, []).append(str(frame.path))
        filters = [(filt, paths) for filt, paths in sorted(by_filt.items())]
        jobs.append({
            'box': box,
            'ra': cra,
            'dec': cdec,
            'stamp_arcmin': side,
            'outdir': str(group / f'ref_{box}'),
            'frames': [frame.path.name for frame in hit],
            'filters': filters,
        })
        logger.info(
            'ref_%d center %.5f, %.5f side %.2f arcmin frames=%d filters=%s',
            box,
            cra,
            cdec,
            side,
            len(hit),
            ','.join(filt for filt, _paths in filters),
        )
    if dry_run:
        return 0

    workers = max(1, min(int(ncores or 1), len(jobs)))
    results: list[dict[str, Any]] = []
    if workers == 1:
        results = [_mosaic_one_ref(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_mosaic_one_ref, job): job['box'] for job in jobs}
            for fut in as_completed(futures):
                box = futures[fut]
                try:
                    results.append(fut.result())
                except Exception as exc:
                    logger.error('Roman ref_%s failed: %s', box, exc)
    results.sort(key=lambda item: int(item['box']))
    n_ok = 0
    for item in results:
        if not item['coadds']:
            logger.error('Roman ref_%s produced no coadds', item['box'])
            continue
        _write_ledger(
            Path(item['outdir']),
            {
                'mission': 'roman',
                'center': {'ra': item['ra'], 'dec': item['dec']},
                'stamp_arcmin': item['stamp_arcmin'],
                'field_center': {'ra': ra_deg, 'dec': dec_deg},
                'field_arcmin': field,
                'max_stamp_arcmin': ROMAN_MAX_STAMP_ARCMIN,
                'pixel_scale_arcsec': ROMAN_PIXEL_SCALE_ARCSEC,
                'frames': item['frames'],
                'coadds': item['coadds'],
            },
        )
        n_ok += 1
        logger.info(
            'Wrote %s (%d coadd(s))',
            Path(item['outdir']) / 'box.json',
            len(item['coadds']),
        )
    if n_ok == 0:
        logger.error('Roman mosaic produced no coadds')
        return 1
    if n_ok != len(jobs):
        return 1
    return 0
