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

import json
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

__all__ = ['discover_roman_ref_dirs', 'prepare_roman_frames', 'prepare_roman_mosaic_boxes']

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


def discover_roman_ref_dirs(base_dir) -> list[Path]:
    """``group_0/ref_*`` directories that contain a Roman ``box.json``."""
    root = euclid_reduction_dir(base_dir) / 'reference' / 'group_0'
    if not root.is_dir():
        return []
    refs: list[Path] = []
    for path in sorted(root.glob('ref_*')):
        ledger_path = path / 'box.json'
        if not ledger_path.is_file():
            continue
        try:
            ledger = json.loads(ledger_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if str(ledger.get('mission') or 'roman').lower() == 'roman':
            refs.append(path)
    return refs


def _ledger_frames(ref_dir: Path) -> tuple[set[str] | None, tuple[float, float] | None]:
    ledger_path = Path(ref_dir) / 'box.json'
    if not ledger_path.is_file():
        return None, None
    ledger = json.loads(ledger_path.read_text())
    names = {str(name) for name in (ledger.get('frames') or [])}
    for coadd in ledger.get('coadds') or []:
        names.update(str(name) for name in (coadd.get('frames') or []))
    center = None
    c = ledger.get('center') or {}
    if c.get('ra') is not None and c.get('dec') is not None:
        center = (float(c['ra']), float(c['dec']))
    return (names or None), center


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
    ref_dir: Path | None = None,
) -> int:
    """Stage Roman WFI frames and write ``dolphot.param``. Returns 0 or 1.

    When *ref_dir* points at a mosaic ``ref_N``, only the frames named in
    that box are staged, and ``img0`` is chosen nearest that tile center.
    """
    del stamp_arcmin
    reduction = euclid_reduction_dir(base_dir)
    jhat = roman_jhat_dir(reduction)
    frames = _frames(jhat)
    ledger_center = None
    if ref_dir is not None:
        names, ledger_center = _ledger_frames(ref_dir)
        if names:
            frames = [item for item in frames if item[0].name in names]
    if not frames:
        logger.error('No aligned Roman frames in %s', jhat)
        return 1
    center = None
    if ra is not None and dec is not None and ref_dir is None:
        center = parse_sky_coord(ra, dec)
    elif ledger_center is not None:
        center = ledger_center
    elif ra is not None and dec is not None:
        center = parse_sky_coord(ra, dec)
    else:
        ledger_path = reduction / 'reference' / 'group_0' / 'ref_0' / 'box.json'
        if ledger_path.is_file():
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


def prepare_roman_mosaic_boxes(
    base_dir,
    *,
    phot_outdir_root=None,
    outdir_prefix: str = 'roman',
    outdir=None,
    group: int | None = None,
    box: int | str | None = None,
    ncores: int = 1,
    dry_run: bool = False,
    ra=None,
    dec=None,
    stamp_arcmin: Optional[float] = None,
    dolphot_bin=None,
    skip_mask: bool = False,
    skip_sky: bool = False,
) -> int:
    """Stage one DOLPHOT directory per Roman ``ref_N``.

    Output directories are ``<phot_outdir_root>/<outdir_prefix>_0_<N>``.
    With no mosaic boxes, every aligned frame is staged as ``roman_0_0``.
    """
    from st123.scripts.utils.options import resolve_project_root

    refs = discover_roman_ref_dirs(base_dir)
    if group is not None and int(group) != 0:
        logger.error('Roman mosaic boxes are under group_0 only (got group=%s)', group)
        return 1
    if box is not None:
        token = str(box).strip()
        refs = [
            path for path in refs
            if path.name == f'ref_{token}' or path.name.split('_', 1)[-1] == token
        ]
    project = Path(resolve_project_root(base_dir))
    root = (
        Path(phot_outdir_root).expanduser().resolve()
        if phot_outdir_root is not None
        else project / 'dolphot'
    )
    if not refs:
        logger.warning(
            'No Roman ref boxes under %s; staging every aligned frame',
            euclid_reduction_dir(base_dir) / 'reference' / 'group_0',
        )
        dest = (
            Path(outdir).expanduser().resolve()
            if outdir is not None
            else root / f'{outdir_prefix}_0_0'
        )
        return prepare_roman_frames(
            base_dir,
            dest,
            ncores=ncores,
            dry_run=dry_run,
            ra=ra,
            dec=dec,
            stamp_arcmin=stamp_arcmin,
            dolphot_bin=dolphot_bin,
            skip_mask=skip_mask,
            skip_sky=skip_sky,
        )
    if outdir is not None and len(refs) > 1:
        logger.warning(
            'Multiple Roman ref boxes (%d); --outdir stages only %s',
            len(refs),
            refs[0].name,
        )
        refs = refs[:1]
    rc_all = 0
    for ref_path in refs:
        box_id = ref_path.name.split('_', 1)[-1]
        dest = (
            Path(outdir).expanduser().resolve()
            if outdir is not None
            else root / f'{outdir_prefix}_0_{box_id}'
        )
        rc = prepare_roman_frames(
            base_dir,
            dest,
            ncores=ncores,
            dry_run=dry_run,
            ra=ra,
            dec=dec,
            stamp_arcmin=stamp_arcmin,
            dolphot_bin=dolphot_bin,
            skip_mask=skip_mask,
            skip_sky=skip_sky,
            ref_dir=ref_path,
        )
        if rc != 0:
            rc_all = rc
    return rc_all
