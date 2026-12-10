"""
Roman WFI native-scale coadds on a shared stamp.

Each imaging filter is reprojected from the aligned FITS in
``reduction/jhat_roman`` (fallback ``reduction/raw_roman``) onto a north-up
TAN stamp at 0.11 arcsec/pix and combined with inverse-variance weights from
the ERR extension (uniform when ERR is missing). This is the Roman stand-in
for AstroDrizzle: ``reproject`` mean combination, not drizzle, because WFI
level-2 files are single detectors rather than HST MEFs.

Products land in ``reduction/reference/group_0/ref_0/`` with ``box.json``.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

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

__all__ = ['run_roman_mosaic']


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


def run_roman_mosaic(
    base_dir: str | Path,
    *,
    ra: float | str,
    dec: float | str,
    stamp_arcmin: float = 6.0,
    ncores: int = 1,
    dry_run: bool = False,
) -> int:
    """Reproject Roman WFI frames into per-filter 0.11 arcsec/pix coadds."""
    del ncores
    ra_deg, dec_deg = parse_sky_coord(ra, dec)
    reduction = euclid_reduction_dir(base_dir)
    groups, source = _collect(reduction)
    if not any(groups.values()):
        logger.error('No Roman imaging frames under %s (%s)', reduction, source)
        return 1
    outdir = reduction / 'reference' / 'group_0' / 'ref_0'
    if dry_run:
        for filt, paths in groups.items():
            if paths:
                logger.info(
                    '[dry-run] %s (%d) -> %s',
                    filt,
                    len(paths),
                    outdir / f'coadd_0_0_wfi_{filt.lower()}.fits',
                )
        return 0
    stamp = build_stamp_wcs(
        ra_deg,
        dec_deg,
        stamp_arcmin=stamp_arcmin,
        pixel_scale_arcsec=ROMAN_PIXEL_SCALE_ARCSEC,
    )
    written: list[dict[str, Any]] = []
    for filt, paths in groups.items():
        if not paths:
            continue
        info = _write_coadd(
            filt,
            paths,
            stamp,
            outdir / f'coadd_0_0_wfi_{filt.lower()}.fits',
        )
        if info:
            written.append(info)
            logger.info('OK %s -> %s (%d frames)', filt, info['path'], len(info['frames']))
    if not written:
        logger.error('Roman mosaic produced no coadds')
        return 1
    ledger = {
        'mission': 'roman',
        'center': {'ra': ra_deg, 'dec': dec_deg},
        'stamp_arcmin': float(stamp_arcmin),
        'pixel_scale_arcsec': ROMAN_PIXEL_SCALE_ARCSEC,
        'coadds': written,
    }
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / 'box.json').write_text(json.dumps(ledger, indent=2) + '\n')
    logger.info('Wrote %s (%d coadd(s))', outdir / 'box.json', len(written))
    return 0
