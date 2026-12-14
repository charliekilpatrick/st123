"""
Euclid (VIS + NISP) native-scale coadds on a shared 12 arcmin stamp.

Each filter (VIS, NIR_Y, NIR_J, NIR_H) is reprojected from the aligned MEFs in
``reduction/jhat_euclid`` (fallback ``reduction/raw_euclid``) onto a north-up
TAN stamp at the instrument's native pixel scale (VIS 0.101 arcsec/pix, NISP
0.30 arcsec/pix) and combined with inverse-variance weights from the RMS
extension (uniform when absent). Products land in
``reduction/reference/group_0/ref_N/`` with a ``box.json`` ledger.

Frames are partitioned into ``ref_0``, ``ref_1``, ... so each box holds at most
:data:`EUCLID_MAX_FRAMES_PER_REF` MEFs (override with ``nmax``). That keeps
downstream DOLPHOT chip lists under the compiled ``MAXNIMG`` soft cap after
``splitgroups``.

Coadds use the shared datamodel L3 template
``coadd_{group}_{ref}_{instrument}_{filter}_{i2d}.fits`` (via
:meth:`EuclidDataModel.l3_coadd_basename_for_filter`). They are single-HDU
images (uncovered pixels are 0) so DOLPHOT's ``euclidprocmosaic`` can
post-process the VIS coadd in place. Weight maps are ``wht_<coadd name>``.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from st123.datamodels.euclid.euclid import EuclidDataModel
from st123.stages.alignment.euclid_align import (
    EUCLID_FILTERS,
    EUCLID_PIXEL_SCALE_ARCSEC,
    build_stamp_wcs,
    discover_euclid_frames,
    dq_bad_mask,
    euclid_filter_for_file,
    euclid_frame_ext_names,
    euclid_jhat_dir,
    euclid_reduction_dir,
    ext_overlaps_stamp,
    list_sci_extensions,
    parse_sky_coord,
    partner_data,
)

logger = logging.getLogger(__name__)

__all__ = [
    'EUCLID_MAX_FRAMES_PER_REF',
    'chunk_euclid_frames',
    'euclid_l3_coadd_basename',
    'run_euclid_mosaic',
]

_INSTRUMENT = {'VIS': 'vis', 'NIR_Y': 'nisp', 'NIR_J': 'nisp', 'NIR_H': 'nisp'}
_FILTER_LABEL = {'VIS': 'vis', 'NIR_Y': 'ye', 'NIR_J': 'je', 'NIR_H': 'he'}
# euclidprocmosaic <SCALE> <BG> <RN>: coadds are in electrons (gain 1).
VIS_READ_NOISE_E = 4.5
# Soft per-ref MEF cap. VIS frames commonly yield ~15-20 stamp chips each;
# keeping <=20 MEFs/ref stays under DOLPHOT_MAX_NIMG (400) after splitgroups.
EUCLID_MAX_FRAMES_PER_REF = 20


def euclid_l3_coadd_basename(
    group: int | str,
    box: int | str,
    filt: str,
) -> str:
    """
    L3 coadd basename from the Euclid datamodel (shared template).

    Example: ``coadd_0_0_vis_vis_i2d.fits``, ``coadd_0_1_nisp_ye_i2d.fits``.
    """
    return EuclidDataModel.l3_coadd_basename_for_filter(group, box, filt)


def chunk_euclid_frames(
    paths: list[Path],
    nmax: int = EUCLID_MAX_FRAMES_PER_REF,
) -> list[list[Path]]:
    """
    Partition Euclid MEFs into contiguous chunks of at most *nmax* frames.

    Empty *paths* yields no chunks. ``nmax < 1`` raises ``ValueError``.
    """
    if int(nmax) < 1:
        raise ValueError(f'nmax must be >= 1 (got {nmax})')
    cap = int(nmax)
    ordered = list(paths)
    if not ordered:
        return []
    if len(ordered) <= cap:
        return [ordered]
    return [ordered[i : i + cap] for i in range(0, len(ordered), cap)]


def _ordered_frame_pool(groups: dict[str, list[Path]]) -> list[Path]:
    """VIS first (DOLPHOT driver), then other filters; de-dupe by resolve()."""
    seen: set[Path] = set()
    out: list[Path] = []
    for filt in EUCLID_FILTERS:
        for path in groups.get(filt) or []:
            key = path.resolve()
            if key in seen:
                continue
            seen.add(key)
            out.append(path)
    return out


def _groups_for_chunk(
    groups: dict[str, list[Path]],
    chunk: list[Path],
) -> dict[str, list[Path]]:
    """Filter membership restricted to *chunk* (preserve per-filter order)."""
    allowed = {p.resolve() for p in chunk}
    return {
        filt: [p for p in (groups.get(filt) or []) if p.resolve() in allowed]
        for filt in EUCLID_FILTERS
    }


def _collect_frames(reduction: Path) -> tuple[dict[str, list[Path]], str]:
    """Group frames by filter from ``jhat_euclid`` (fallback ``raw_euclid``)."""
    jhat = euclid_jhat_dir(reduction)
    source = 'jhat_euclid'
    paths = sorted(jhat.glob('*.fits')) if jhat.is_dir() else []
    if not paths:
        source = 'raw_euclid'
        logger.warning('No aligned Euclid frames in %s; using raw frames', jhat)
        paths = discover_euclid_frames(reduction)
    groups: dict[str, list[Path]] = {f: [] for f in EUCLID_FILTERS}
    for p in paths:
        filt = euclid_filter_for_file(p)
        if filt in groups:
            groups[filt].append(p)
    return groups, source


def _input_crop_for_stamp(
    w_in: WCS,
    ny: int,
    nx: int,
    stamp: WCS,
    bbox: tuple[int, int, int, int],
    *,
    margin: int = 4,
) -> tuple[int, int, int, int] | None:
    """
    Half-open input-pixel crop ``(ix0, ix1, iy0, iy1)`` covering *bbox* on *stamp*.

    Returns ``None`` when the mapping is unusable.
    """
    x0, x1, y0, y1 = bbox
    corners = np.array(
        [[x0, y0], [x1 - 1, y0], [x0, y1 - 1], [x1 - 1, y1 - 1]],
        dtype=np.float64,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ra, dec = stamp.wcs_pix2world(corners[:, 0], corners[:, 1], 0)
            ix, iy = w_in.wcs_world2pix(ra, dec, 0)
    except Exception:
        return None
    if not (np.all(np.isfinite(ix)) and np.all(np.isfinite(iy))):
        return None
    ix0 = max(0, int(math.floor(float(np.min(ix)))) - margin)
    ix1 = min(nx, int(math.ceil(float(np.max(ix)))) + margin + 1)
    iy0 = max(0, int(math.floor(float(np.min(iy)))) - margin)
    iy1 = min(ny, int(math.ceil(float(np.max(iy)))) + margin + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    return ix0, ix1, iy0, iy1


def _reproject_ext(
    path: Path,
    idx: int,
    stamp: WCS,
    bbox: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    """
    Reproject one SCI extension into the stamp sub-grid *bbox*.

    Returns ``(bbox, data, weight)`` (float32) or ``None`` if nothing lands.
    """
    from reproject import reproject_interp

    x0, x1, y0, y1 = bbox
    # memmap=True: VIS DET MEFs are multi-GB; never load the whole file.
    with fits.open(path, memmap=True) as hdul:
        hdu = hdul[idx]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            w_full = WCS(hdu.header, naxis=2)
        sci_full = hdu.data
        if sci_full is None:
            return None
        ny, nx = int(sci_full.shape[0]), int(sci_full.shape[1])
        crop = _input_crop_for_stamp(w_full, ny, nx, stamp, bbox)
        if crop is None:
            return None
        ix0, ix1, iy0, iy1 = crop
        sci = np.asarray(sci_full[iy0:iy1, ix0:ix1], dtype=np.float32)
        w_in = w_full.slice((slice(iy0, iy1), slice(ix0, ix1)))
        names = euclid_frame_ext_names(str(hdu.name))
        rms = partner_data(hdul, names['rms'], (ny, nx))
        dq_bad = dq_bad_mask(hdul, names['dq'], (ny, nx))
        if rms is not None:
            rms = np.asarray(rms[iy0:iy1, ix0:ix1], dtype=np.float32)
        if dq_bad is not None:
            dq_bad = dq_bad[iy0:iy1, ix0:ix1]
        bad = ~np.isfinite(sci)
        if dq_bad is not None:
            bad |= dq_bad
        if rms is not None:
            bad |= ~np.isfinite(rms) | (rms <= 0)
        good = (~bad).astype(np.float32)
        clean = np.where(bad, 0.0, sci).astype(np.float32)
        if rms is not None:
            var = np.where(bad, 0.0, rms.astype(np.float64) ** 2).astype(np.float32)
        else:
            var = None

    sub = stamp[y0:y1, x0:x1]
    shape = (y1 - y0, x1 - x0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        d_out, _ = reproject_interp((clean, w_in), sub, shape_out=shape)
        g_out, _ = reproject_interp((good, w_in), sub, shape_out=shape)
        v_out = None
        if var is not None:
            v_out, _ = reproject_interp((var, w_in), sub, shape_out=shape)
    # Only trust pixels fully backed by good input (interp of the good mask).
    ok = np.isfinite(d_out) & np.isfinite(g_out) & (g_out > 0.999)
    if v_out is not None:
        ok &= np.isfinite(v_out) & (v_out > 0)
        wgt = np.where(ok, 1.0 / np.where(v_out > 0, v_out, 1.0), 0.0)
    else:
        wgt = np.where(ok, 1.0, 0.0)
    if not np.any(ok):
        return None
    d_out = np.where(ok, d_out, 0.0)
    return bbox, d_out.astype(np.float32), wgt.astype(np.float32)


def _stamp_header(stamp: WCS) -> fits.Header:
    hdr = stamp.to_header(relax=True)
    for key in list(hdr.keys()):
        if key.startswith('OBSGEO') or key in ('MJDREF', 'DATE-OBS', 'MJD-OBS'):
            del hdr[key]
    return hdr


def _cached_sci_indices(path: Path) -> list[int]:
    """SCI HDU indices for *path*, cached beside the MEF (Euclid VIS is slow)."""
    cache = path.with_name(path.name + '.sci_idx.json')
    try:
        if cache.is_file() and cache.stat().st_mtime >= path.stat().st_mtime:
            data = json.loads(cache.read_text(encoding='ascii'))
            if isinstance(data, list) and all(isinstance(x, int) for x in data):
                return data
    except Exception:
        pass
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=fits.verify.VerifyWarning)
        warnings.simplefilter('ignore')
        with fits.open(path, memmap=True) as hdul:
            idxs = list_sci_extensions(hdul)
    try:
        cache.write_text(json.dumps(idxs), encoding='ascii')
    except OSError:
        pass
    return idxs


def _open_euclid_mef(path: Path):
    """
    Open an Euclid MEF.

    NISP calibrated frames (~0.8 GB) use scaled integers (BZERO/BSCALE) that
    cannot be memmapped -- open those with ``memmap=False``. Multi-GB VIS DET
    products try memmap first and fall back if needed.
    """
    if path.stat().st_size < 2_000_000_000:
        return fits.open(path, memmap=False)
    try:
        return fits.open(path, memmap=True)
    except ValueError:
        return fits.open(path, memmap=False)


def _load_cropped_layer(
    path: Path,
    idx: int,
    stamp: WCS,
    bbox: tuple[int, int, int, int],
) -> tuple[np.ndarray, WCS, np.ndarray] | None:
    """
    Return ``(data, wcs, weight)`` for one SCI, cropped to the stamp overlap.

    Weight is inverse-variance from RMS when available, else 1 on good pixels.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=fits.verify.VerifyWarning)
        warnings.simplefilter('ignore')
        with _open_euclid_mef(path) as hdul:
            hdu = hdul[idx]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                w_full = WCS(hdu.header, naxis=2)
            try:
                sci_full = hdu.data
            except ValueError:
                # Scaled integer HDU under memmap: reopen without memmap.
                hdul.close()
                with fits.open(path, memmap=False) as hdul2:
                    return _load_cropped_layer_from_hdul(
                        hdul2, idx, stamp, bbox
                    )
            if sci_full is None:
                return None
            return _layer_from_arrays(
                hdu, sci_full, w_full, stamp, bbox, hdul
            )


def _layer_from_arrays(hdu, sci_full, w_full, stamp, bbox, hdul):
    ny, nx = int(sci_full.shape[0]), int(sci_full.shape[1])
    crop = _input_crop_for_stamp(w_full, ny, nx, stamp, bbox)
    if crop is None:
        return None
    ix0, ix1, iy0, iy1 = crop
    sci = np.asarray(sci_full[iy0:iy1, ix0:ix1], dtype=np.float32)
    w_in = w_full.slice((slice(iy0, iy1), slice(ix0, ix1)))
    names = euclid_frame_ext_names(str(hdu.name))
    rms = partner_data(hdul, names['rms'], (ny, nx))
    dq_bad = dq_bad_mask(hdul, names['dq'], (ny, nx))
    if rms is not None:
        rms = np.asarray(rms[iy0:iy1, ix0:ix1], dtype=np.float32)
    if dq_bad is not None:
        dq_bad = dq_bad[iy0:iy1, ix0:ix1]
    return _weights_from_sci(sci, rms, dq_bad, w_in)


def _load_cropped_layer_from_hdul(hdul, idx, stamp, bbox):
    hdu = hdul[idx]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        w_full = WCS(hdu.header, naxis=2)
    sci_full = hdu.data
    if sci_full is None:
        return None
    return _layer_from_arrays(hdu, sci_full, w_full, stamp, bbox, hdul)


def _weights_from_sci(sci, rms, dq_bad, w_in):
    bad = ~np.isfinite(sci)
    if dq_bad is not None:
        bad |= dq_bad
    if rms is not None:
        bad |= ~np.isfinite(rms) | (rms <= 0)
        wgt = np.where(bad, 0.0, 1.0 / np.maximum(rms.astype(np.float64) ** 2, 1e-12))
    else:
        wgt = (~bad).astype(np.float64)
    clean = np.where(bad, 0.0, sci).astype(np.float32)
    if not np.any(wgt > 0):
        return None
    return clean, w_in, wgt.astype(np.float32)


def _coadd_filter(
    filt: str,
    paths: list[Path],
    stamp: WCS,
    out_path: Path,
    *,
    ncores: int,
) -> dict[str, Any] | None:
    """Build and write the coadd for one filter. Returns ledger info or None."""
    from reproject import reproject_interp
    from reproject.mosaicking import reproject_and_coadd

    del ncores  # mosaicking is internal; keep signature for callers
    nx, ny = stamp.pixel_shape
    inputs: list[tuple[np.ndarray, WCS]] = []
    weights: list[np.ndarray] = []
    used_frames: list[dict[str, Any]] = []
    n_ext_total = 0
    for path in paths:
        try:
            sci_idxs = _cached_sci_indices(path)
            jobs: list[tuple[int, tuple[int, int, int, int]]] = []
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=fits.verify.VerifyWarning)
                warnings.simplefilter('ignore')
                with fits.open(path, memmap=True) as hdul:
                    for idx in sci_idxs:
                        bbox = ext_overlaps_stamp(hdul[idx].header, stamp)
                        if bbox is not None:
                            jobs.append((idx, bbox))
        except Exception as exc:
            logger.warning('Skip %s: %s', path.name, exc)
            continue
        if not jobs:
            continue
        logger.info('  %s: loading %d SCI ext(s) for mosaicking ...', path.name, len(jobs))
        n_used = 0
        for idx, bbox in jobs:
            try:
                layer = _load_cropped_layer(path, idx, stamp, bbox)
            except Exception as exc:
                logger.warning('Load failed for %s[%d]: %s', path.name, idx, exc)
                layer = None
            if layer is None:
                continue
            data, wcs, wgt = layer
            inputs.append((data, wcs))
            weights.append(wgt)
            n_used += 1
        if n_used:
            n_ext_total += n_used
            used_frames.append(
                {
                    'path': str(path.resolve()),
                    'name': path.name,
                    'filter': filt.lower(),
                    'instrument': _INSTRUMENT[filt],
                    'n_sci_ext': n_used,
                }
            )
            logger.info('  %s: %d SCI ext(s) %s', path.name, n_used, filt)
    if not used_frames:
        logger.warning('No Euclid %s frames intersect the stamp', filt)
        return None

    logger.info(
        '  mosaicking %d extension(s) -> %s (%dx%d)',
        len(inputs),
        out_path.name,
        nx,
        ny,
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        coadd, footprint = reproject_and_coadd(
            inputs,
            stamp,
            shape_out=(ny, nx),
            input_weights=weights,
            reproject_function=reproject_interp,
            combine_function='mean',
            match_background=False,
        )
    coadd = np.asarray(coadd, dtype=np.float32)
    sum_w = np.asarray(footprint, dtype=np.float32)
    covered = sum_w > 0
    coadd = np.where(covered, coadd, 0.0).astype(np.float32)
    hdr = _stamp_header(stamp)
    hdr['TELESCOP'] = 'Euclid'
    hdr['INSTRUME'] = 'VIS' if filt == 'VIS' else 'NISP'
    hdr['FILTER'] = filt
    hdr['BUNIT'] = 'ELECTRON'
    hdr['NFRAMES'] = (len(used_frames), 'frames in coadd')
    hdr['NSCIEXT'] = (n_ext_total, 'SCI extensions in coadd')
    hdr['PIXSCALE'] = (EUCLID_PIXEL_SCALE_ARCSEC[filt], 'arcsec/pix (native)')
    hdr['COMMENT'] = 'st123 euclid coadd: reproject_and_coadd, inverse-variance mean'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=coadd, header=hdr).writeto(out_path, overwrite=True)
    wht_path = out_path.with_name('wht_' + out_path.name)
    fits.PrimaryHDU(data=sum_w, header=hdr).writeto(wht_path, overwrite=True)
    logger.info(
        'Wrote %s (%dx%d, %d frame(s), %.1f%% covered)',
        out_path.name,
        nx,
        ny,
        len(used_frames),
        100.0 * float(np.count_nonzero(covered)) / covered.size,
    )
    return {'frames': used_frames, 'n_ext': n_ext_total, 'wht': str(wht_path)}


def _stamp_to_dict(stamp: WCS) -> dict[str, Any]:
    """Ledger stamp WCS (shared helper, minimal fallback)."""
    try:
        from st123.stages.mosaic.box_ledger import stamp_wcs_to_dict

        return stamp_wcs_to_dict(stamp)
    except Exception as exc:
        logger.debug('stamp_wcs_to_dict unavailable (%s); using minimal dict', exc)
        nx, ny = stamp.pixel_shape
        cards = {str(k): v for k, v in _stamp_header(stamp).items() if k not in ('COMMENT', 'HISTORY')}
        return {'naxis1': int(nx), 'naxis2': int(ny), 'header': cards}


def _run_euclidprocmosaic(coadd: Path) -> None:
    """Run DOLPHOT ``euclidprocmosaic`` on the VIS coadd (in place); never raises."""
    exe = shutil.which('euclidprocmosaic')
    if exe is None:
        logger.info('euclidprocmosaic not on PATH; skipping VIS post-process')
        return
    cmd = [exe, '1', '0', f'{VIS_READ_NOISE_E:g}', str(coadd)]
    logger.info('Running: %s', ' '.join(cmd))
    try:
        proc = subprocess.run(
            cmd, cwd=str(coadd.parent), capture_output=True, text=True, timeout=1800
        )
    except Exception as exc:
        logger.warning('euclidprocmosaic failed to run: %s', exc)
        return
    if proc.returncode != 0:
        logger.warning(
            'euclidprocmosaic rc=%d: %s',
            proc.returncode,
            (proc.stdout + proc.stderr).strip()[:300],
        )
    else:
        logger.info('euclidprocmosaic ok on %s', coadd.name)


def _mosaic_one_ref(
    *,
    outdir: Path,
    box: int,
    groups: dict[str, list[Path]],
    source: str,
    ra_deg: float,
    dec_deg: float,
    stamp_arcmin: float,
    ncores: int,
    nmax: int,
    n_refs: int,
) -> bool:
    """
    Build per-filter coadds for one ``ref_<box>`` directory.

    Returns True when at least one coadd was written.
    """
    from st123.stages.mosaic.box_ledger import (
        load_or_create_box_ledger,
        update_dolphot_manifest,
        write_box_ledger,
    )

    stamps: dict[str, WCS] = {}
    coadds: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    for filt in EUCLID_FILTERS:
        if not groups[filt]:
            continue
        scale = EUCLID_PIXEL_SCALE_ARCSEC[filt]
        stamp = build_stamp_wcs(
            ra_deg, dec_deg, stamp_arcmin=stamp_arcmin, pixel_scale_arcsec=scale
        )
        out_path = outdir / euclid_l3_coadd_basename(0, box, filt)
        logger.info(
            'Euclid mosaic %s -> %s/%s (%.3f arcsec/pix)',
            filt,
            outdir.name,
            out_path.name,
            scale,
        )
        info = _coadd_filter(filt, groups[filt], stamp, out_path, ncores=ncores)
        if info is None:
            continue
        stamps[filt] = stamp
        frames.extend(info['frames'])
        coadds.append(
            {
                'path': str(out_path.resolve()),
                'name': out_path.name,
                'instrument': _INSTRUMENT[filt],
                'filter': _FILTER_LABEL[filt],
                'euclid_filter': filt,
                'pixel_scale_arcsec': scale,
                'wht': info['wht'],
                'n_frames': len(info['frames']),
            }
        )

    if not coadds:
        logger.warning('No Euclid coadds written for %s', outdir)
        return False

    ledger = load_or_create_box_ledger(
        outdir, group=0, box=box, mission='euclid'
    )
    primary = 'VIS' if 'VIS' in stamps else next(iter(stamps))
    ledger['stamp_wcs'] = _stamp_to_dict(stamps[primary])
    ledger['stamp_arcmin'] = float(stamp_arcmin)
    ledger['center'] = {'ra': ra_deg, 'dec': dec_deg}
    ledger['stamp_wcs_by_filter'] = {
        f: _stamp_to_dict(w) for f, w in stamps.items()
    }
    ledger['coadds'] = coadds
    ledger['frames'] = frames
    ledger['frames_source'] = source
    ledger['nmax'] = int(nmax)
    ledger['n_refs'] = int(n_refs)
    write_box_ledger(outdir, ledger)

    vis = EuclidDataModel.find_vis_l3_coadd(outdir)
    if vis is not None and vis.is_file():
        _run_euclidprocmosaic(vis)
        ledger = load_or_create_box_ledger(outdir)
        ledger['euclidprocmosaic'] = {'vis_coadd': vis.name, 'attempted': True}
        write_box_ledger(outdir, ledger)
        update_dolphot_manifest(
            outdir,
            refimage=vis,
            frames=[f['path'] for f in frames],
            group=0,
            box=box,
            mission='euclid',
            merge=False,
        )
    else:
        # NISP-only box: still record frame list for dolphot-prep discovery.
        ref_coadd = outdir / coadds[0]['name']
        update_dolphot_manifest(
            outdir,
            refimage=ref_coadd,
            frames=[f['path'] for f in frames],
            group=0,
            box=box,
            mission='euclid',
            merge=False,
        )
    return True


def run_euclid_mosaic(
    base_dir: str | Path,
    *,
    ra: float | str,
    dec: float | str,
    stamp_arcmin: float = 12.0,
    ncores: int = 1,
    dry_run: bool = False,
    nmax: int = EUCLID_MAX_FRAMES_PER_REF,
    full_group: bool = False,
) -> int:
    """
    Reproject Euclid frames into per-filter native-scale coadds.

    Parameters
    ----------
    base_dir : path-like
        Project root or reduction workdir.
    ra, dec : float or str
        Stamp center (ICRS degrees or sexagesimal).
    stamp_arcmin : float, optional
        Square stamp side in arcminutes (default 12).
    ncores : int, optional
        Threads used to reproject SCI extensions of one frame.
    dry_run : bool, optional
        Log the plan only; write nothing.
    nmax : int, optional
        Maximum MEFs per ``ref_N`` box (default
        :data:`EUCLID_MAX_FRAMES_PER_REF`). Ignored when *full_group* is True.
    full_group : bool, optional
        Keep every frame in a single ``ref_0`` (no ``nmax`` partitioning).

    Returns
    -------
    int
        ``0`` if at least one coadd was written (or dry-run), else ``1``.
    """
    ra_deg, dec_deg = parse_sky_coord(ra, dec)
    reduction = euclid_reduction_dir(base_dir)
    groups, source = _collect_frames(reduction)
    for filt in EUCLID_FILTERS:
        logger.info(
            'Euclid %s: %d frame(s) from %s', filt, len(groups[filt]), source
        )
    if not any(groups.values()):
        logger.error('No Euclid frames found under %s', reduction)
        return 1

    pool = _ordered_frame_pool(groups)
    cap = len(pool) if full_group else int(nmax)
    if cap < 1:
        logger.error('nmax must be >= 1 (got %s)', nmax)
        return 1
    chunks = chunk_euclid_frames(pool, nmax=cap)
    logger.info(
        'Euclid mosaic: %d frame(s) -> %d ref box(es) (nmax=%d%s)',
        len(pool),
        len(chunks),
        cap,
        ', full_group' if full_group else '',
    )

    if dry_run:
        for box, chunk in enumerate(chunks):
            outdir = reduction / 'reference' / 'group_0' / f'ref_{box}'
            logger.info(
                '[dry-run] ref_%d: %d frame(s) -> %s',
                box,
                len(chunk),
                outdir,
            )
            chunk_groups = _groups_for_chunk(groups, chunk)
            for filt in EUCLID_FILTERS:
                if chunk_groups[filt]:
                    logger.info(
                        '[dry-run]   %s x%d -> %s',
                        filt,
                        len(chunk_groups[filt]),
                        outdir / euclid_l3_coadd_basename(0, box, filt),
                    )
        return 0

    wrote_any = False
    for box, chunk in enumerate(chunks):
        outdir = reduction / 'reference' / 'group_0' / f'ref_{box}'
        chunk_groups = _groups_for_chunk(groups, chunk)
        ok = _mosaic_one_ref(
            outdir=outdir,
            box=box,
            groups=chunk_groups,
            source=source,
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            stamp_arcmin=stamp_arcmin,
            ncores=ncores,
            nmax=cap,
            n_refs=len(chunks),
        )
        wrote_any = wrote_any or ok

    if not wrote_any:
        logger.error('No Euclid coadds were written')
        return 1
    return 0
