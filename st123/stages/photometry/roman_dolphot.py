"""
Prepare Roman WFI frames for DOLPHOT.

Recipe (``dolphotRoman.pdf`` Sec. 3 / 6, July 2026 ASDF notes):

1. Copy aligned FITS from ``reduction/jhat_roman`` (DATA/DQ/ERR/VAR_POISSON).
2. ``romanmaskfits`` rewrites each copy into a single-extension DOLPHOT image.
3. ``calcsky`` on every masked frame.
4. ``dolphot.param`` with :attr:`RomanDataModel.DOLPHOT_BASE_PARAMS`.

``img0`` is the masked detector whose CRVAL is closest to the stamp center.
Other detectors are science images. The custom mosaic coadd is not passed
to ``romanmaskfits`` (that tool requires a native 4088x4088 SCA).
"""

from __future__ import annotations

import logging
import math
import shutil
from pathlib import Path
from typing import Optional

from astropy.io import fits

from st123.datamodels.roman.roman import RomanDataModel
from st123.datamodels.roman.wfi import RomanWFIDataModel
from st123.stages.alignment.euclid_align import euclid_reduction_dir, parse_sky_coord
from st123.stages.alignment.roman_align import roman_jhat_dir
from st123.utils.logging import run_logged_subprocess

logger = logging.getLogger(__name__)

__all__ = ['prepare_roman_frames']

DEFAULT_DOLPHOT_BIN = Path('/data/software/dolphot/bin')


def _bin_dir(dolphot_bin) -> Path:
    from st123.stages.photometry.dolphot import dolphot_bin_dir

    if dolphot_bin is None and shutil.which('romanmaskfits') is None:
        if DEFAULT_DOLPHOT_BIN.is_dir():
            return DEFAULT_DOLPHOT_BIN
    return dolphot_bin_dir(dolphot_bin)


def _frames(jhat: Path) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    if not jhat.is_dir():
        return out
    for p in sorted(jhat.glob('*.fits')):
        low = p.name.lower()
        if low.endswith('.sky.fits') or low.startswith('coadd_') or low.startswith('wht_'):
            continue
        filt = RomanWFIDataModel.filter_from_filename(p)
        if filt is None:
            try:
                filt = str(fits.getval(p, 'FILTER', 0) or '').upper() or None
            except Exception:
                filt = None
        if not filt or filt in RomanWFIDataModel.SPECTROSCOPIC_ELEMENTS:
            continue
        if filt not in RomanWFIDataModel.FILTERS:
            continue
        out.append((p, filt))
    return out


def _crval(path: Path) -> tuple[float, float] | None:
    try:
        hdr = fits.getheader(path, 1)
        if 'CRVAL1' not in hdr:
            hdr = fits.getheader(path, 0)
        return float(hdr['CRVAL1']), float(hdr['CRVAL2'])
    except Exception:
        return None


def _closest(frames: list[tuple[Path, str]], ra: float, dec: float) -> Path:
    best = frames[0][0]
    best_sep = 1e9
    cosd = math.cos(math.radians(dec))
    for path, _filt in frames:
        cr = _crval(path)
        if cr is None:
            continue
        sep = math.hypot((cr[0] - ra) * cosd, cr[1] - dec)
        if sep < best_sep:
            best_sep = sep
            best = path
    return best


def prepare_roman_frames(
    base_dir,
    outdir,
    *,
    ncores: int = 1,
    dry_run: bool = False,
    ra=None,
    dec=None,
    stamp_arcmin: Optional[float] = None,
    dolphot_bin=None,
    skip_mask: bool = False,
    skip_sky: bool = False,
) -> int:
    """Stage Roman WFI frames and write ``dolphot.param``. Returns 0 or 1."""
    del stamp_arcmin
    reduction = euclid_reduction_dir(base_dir)
    jhat = roman_jhat_dir(reduction)
    frames = _frames(jhat)
    if not frames:
        logger.error('No aligned Roman frames in %s', jhat)
        return 1
    center = None
    if ra is not None and dec is not None:
        center = parse_sky_coord(ra, dec)
    else:
        ledger_path = reduction / 'reference' / 'group_0' / 'ref_0' / 'box.json'
        if ledger_path.is_file():
            import json

            ledger = json.loads(ledger_path.read_text())
            c = ledger.get('center') or {}
            if c.get('ra') is not None and c.get('dec') is not None:
                center = (float(c['ra']), float(c['dec']))
    if center is None:
        cr = _crval(frames[0][0])
        center = cr if cr is not None else (0.0, 0.0)
    ref_src = _closest(frames, center[0], center[1])
    logger.info(
        'Roman prep: %d frame(s), img0=%s outdir=%s',
        len(frames),
        ref_src.name,
        outdir,
    )
    if dry_run:
        for path, filt in frames:
            logger.info('[dry-run] %s %s', filt, path.name)
        return 0

    out = Path(outdir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    bin_dir = _bin_dir(dolphot_bin)
    from st123.stages.photometry.dolphot import _prepend_bin_env, calc_sky

    env = _prepend_bin_env(None, bin_dir)
    staged: list[tuple[Path, str]] = []
    for src, filt in frames:
        dst = out / src.name
        shutil.copy2(src, dst)
        if not skip_mask:
            try:
                run_logged_subprocess(
                    [str(bin_dir / 'romanmaskfits'), dst.name],
                    check=True,
                    env=env,
                    cwd=out,
                    logger=logger,
                    label=f'romanmaskfits {dst.name}',
                )
            except Exception as exc:
                logger.error('romanmaskfits failed on %s (%s); skipping', dst.name, exc)
                if dst.is_file():
                    dst.unlink()
                continue
        staged.append((dst, filt))
    if not staged:
        logger.error('No Roman frames survived romanmaskfits')
        return 1
    ref = _closest(staged, center[0], center[1])
    science = [p for p, _f in staged if p != ref]
    if not skip_sky:
        calc_sky(
            [ref, *science],
            instrument='roman',
            dolphot_bin=bin_dir,
            ncores=ncores,
        )
    from st123.stages.photometry.dolphot import write_paramfile
    from st123.stages.photometry.dolphot_split import write_split_paramfiles

    filters = [f for p, f in staged if p != ref]
    if science:
        plan = write_split_paramfiles(
            out,
            refimage=ref,
            images=science,
            phot_out=f'{out.name}.phot',
            global_params=dict(RomanDataModel.DOLPHOT_BASE_PARAMS),
            image_kinds=['wfi'] * len(science),
            group_keys=filters,
        )
        param_path = plan.param_file
    else:
        param_path = write_paramfile(
            out / 'dolphot.param',
            refimage=ref,
            images=[],
            global_params=dict(RomanDataModel.DOLPHOT_BASE_PARAMS),
            image_kinds=[],
        )
    logger.info(
        'Wrote %s (%d science frame(s) + ref %s)',
        param_path,
        len(science),
        ref.name,
    )
    return 0
