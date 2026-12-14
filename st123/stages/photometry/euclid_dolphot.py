"""
Prepare Euclid (VIS + NISP) frames for DOLPHOT.

Recipe (``dolphotEuclid.pdf`` Sec. 3 / 5):

1. ``euclidprocmosaic`` on the VIS coadd (``img0``); normally already done by
   the Euclid mosaic stage, otherwise applied to the staged copy.
2. ``vismask`` / ``nispmask`` on **copies** of the aligned MEFs from
   ``reduction/jhat_euclid`` (the tools rewrite files in place).
3. ``splitgroups`` -> one single-HDU ``<stem>.chipN.fits`` per detector /
   quadrant. DOLPHOT requires every image (including ``img0``) to have the
   same number of extensions, and the coadd has none, so the masked MEFs
   cannot be passed to ``dolphot`` directly. Chips that miss the stamp are
   dropped.
4. ``calcsky`` on the coadd and every chip.
5. ``dolphot.param`` from :attr:`EuclidDataModel.DOLPHOT_BASE_PARAMS`.

One staging directory is written per mosaic box
(``reduction/reference/group_0/ref_N`` -> ``dolphot/euclid_0_N``), using the
MEFs recorded in that box's ``box.json`` so each run stays under the mosaic
``nmax`` frame cap.

Helpers from :mod:`st123.stages.photometry.dolphot` are imported lazily
(``dolphot`` imports this module's public entry point).
"""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Optional

from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from st123.datamodels import EuclidDataModel
from st123.stages.alignment.euclid_align import (
    EUCLID_PIXEL_SCALE_ARCSEC,
    _frame_touches_stamp,
    build_stamp_wcs,
    euclid_filter_for_file,
    euclid_jhat_dir,
    euclid_reduction_dir,
    ext_overlaps_stamp,
    parse_sky_coord,
)
from st123.utils.logging import run_logged_subprocess

logger = logging.getLogger(__name__)

__all__ = [
    'discover_euclid_ref_dirs',
    'prepare_euclid_frames',
    'prepare_euclid_mosaic_boxes',
]

DEFAULT_DOLPHOT_BIN = Path('/data/software/dolphot/bin')
_CHIP_RE = re.compile(r'\.chip(\d+)\.fits$')
_REF_DIR_RE = re.compile(r'^ref_(\d+)$')
_MASK_TOOL = {'vis': 'vismask', 'nisp': 'nispmask'}


def discover_euclid_ref_dirs(base_dir) -> list[Path]:
    """
    Mosaic boxes under ``reduction/reference/group_0/ref_*`` with a VIS coadd.

    Sorted by numeric ``ref_N`` id. Empty when the reference tree is missing.
    VIS coadds are discovered via the datamodel L3 glob
    (``coadd_*_*_vis_vis_i2d.fits``), not a telescope-local basename.
    """
    reduction = euclid_reduction_dir(base_dir)
    root = reduction / 'reference' / 'group_0'
    if not root.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for path in root.iterdir():
        if not path.is_dir():
            continue
        m = _REF_DIR_RE.match(path.name)
        if m is None:
            continue
        if EuclidDataModel.find_vis_l3_coadd(path) is None:
            continue
        found.append((int(m.group(1)), path))
    found.sort(key=lambda row: row[0])
    return [path for _box, path in found]


def _box_id_from_ref_dir(ref_dir: Path) -> int:
    m = _REF_DIR_RE.match(ref_dir.name)
    return int(m.group(1)) if m else 0


def _frames_from_ledger(
    ledger: Optional[dict],
    jhat: Path,
    stamp: WCS,
) -> list[tuple[Path, str, str]]:
    """
    Prefer MEFs listed in ``box.json`` ``dolphot.frames`` / ``frames``.

    Falls back to every aligned MEF that touches *stamp* when the ledger has
    no usable paths (legacy single-ref trees).
    """
    paths: list[Path] = []
    if ledger:
        dolphot = ledger.get('dolphot') or {}
        for raw in dolphot.get('frames') or []:
            paths.append(Path(raw))
        if not paths:
            for row in ledger.get('frames') or []:
                if isinstance(row, dict) and row.get('path'):
                    paths.append(Path(row['path']))
                elif isinstance(row, str):
                    paths.append(Path(row))
    out: list[tuple[Path, str, str]] = []
    seen: set[Path] = set()
    for path in paths:
        if not path.is_file():
            logger.warning('Ledger frame missing on disk: %s', path)
            continue
        key = path.resolve()
        if key in seen:
            continue
        seen.add(key)
        filt = euclid_filter_for_file(path)
        if filt is None:
            continue
        kind = 'vis' if filt == 'VIS' else 'nisp'
        out.append((path, kind, filt))
    if out:
        return out
    return _discover_frames(jhat, stamp)


def _bin_dir(dolphot_bin) -> Path:
    from st123.stages.photometry.dolphot import dolphot_bin_dir

    if dolphot_bin is None and shutil.which('dolphot') is None:
        if DEFAULT_DOLPHOT_BIN.is_dir():
            return DEFAULT_DOLPHOT_BIN
    return dolphot_bin_dir(dolphot_bin)


def _stamp_for(
    coadd: Path,
    ledger: Optional[dict],
    ra,
    dec,
    stamp_arcmin: Optional[float],
) -> WCS:
    """Stamp WCS from args, then ``box.json`` center, else the coadd's own WCS."""
    side = stamp_arcmin
    if side is None and ledger:
        side = ledger.get('stamp_arcmin')
    side = float(side) if side else 12.0
    center = None
    if ra is not None and dec is not None:
        center = parse_sky_coord(ra, dec)
    elif ledger and isinstance(ledger.get('center'), dict):
        c = ledger['center']
        if c.get('ra') is not None and c.get('dec') is not None:
            center = (float(c['ra']), float(c['dec']))
    if center is not None:
        return build_stamp_wcs(
            center[0],
            center[1],
            stamp_arcmin=side,
            pixel_scale_arcsec=EUCLID_PIXEL_SCALE_ARCSEC['VIS'],
        )
    hdr = fits.getheader(coadd, 0)
    w = WCS(hdr, naxis=2)
    w.pixel_shape = (int(hdr['NAXIS1']), int(hdr['NAXIS2']))
    return w


def _discover_frames(jhat: Path, stamp: WCS) -> list[tuple[Path, str, str]]:
    """``(path, kind, filter)`` for aligned MEFs touching the stamp."""
    out: list[tuple[Path, str, str]] = []
    if not jhat.is_dir():
        return out
    for p in sorted(jhat.glob('*.fits')):
        low = p.name.lower()
        if low.endswith('.sky.fits') or '.chip' in low or low.startswith('coadd_'):
            continue
        filt = euclid_filter_for_file(p)
        if filt is None:
            continue
        kind = 'vis' if filt == 'VIS' else 'nisp'
        if not _frame_touches_stamp(p, stamp, 0.0):
            logger.info('Skip %s: outside the stamp', p.name)
            continue
        out.append((p, kind, filt))
    return out


def _chip_index(path: Path) -> int:
    m = _CHIP_RE.search(path.name)
    return int(m.group(1)) if m else 0


def flatten_wcs_to_tan_cd(path: Path) -> None:
    """
    Rewrite primary WCS to TAN + CD for DOLPHOT ``UseWCS=2``.

    ``vismask`` / ``nispmask`` / ``splitgroups`` often emit ``TAN-SIP``;
    DOLPHOT Euclid then fails with ``determinant of WCS is zero``. Sample the
    local scale at ``CRPIX`` and drop SIP/TPV distortion cards.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fits.open(path, mode='update') as hdul:
            hdu = hdul[0]
            hdr = hdu.header
            try:
                w = WCS(hdr, naxis=2)
            except Exception as exc:
                logger.warning('Cannot parse WCS on %s: %s', path.name, exc)
                return
            crpix = w.wcs.crpix.copy()
            crval = w.wcs.crval.copy()
            try:
                scales = proj_plane_pixel_scales(w)  # deg/pix
            except Exception:
                cd = w.pixel_scale_matrix
                scales = (abs(cd[0, 0]), abs(cd[1, 1]))
            # Clear distortion / alternate WCS cards.
            for key in list(hdr.keys()):
                ku = str(key).upper()
                if ku.startswith(
                    (
                        'A_',
                        'B_',
                        'AP_',
                        'BP_',
                        'PV',
                        'PROJP',
                        'WAT',
                        'LTV',
                        'LTM',
                    )
                ):
                    del hdr[key]
                elif ku in (
                    'A_ORDER',
                    'B_ORDER',
                    'AP_ORDER',
                    'BP_ORDER',
                    'LONPOLE',
                    'LATPOLE',
                ):
                    del hdr[key]
            for a in (1, 2):
                for b in (1, 2):
                    for pref in ('CD', 'PC'):
                        hdr.pop(f'{pref}{a}_{b}', None)
                hdr.pop(f'CDELT{a}', None)
                hdr.pop(f'CROTA{a}', None)
            hdr['CTYPE1'] = 'RA---TAN'
            hdr['CTYPE2'] = 'DEC--TAN'
            hdr['CRPIX1'] = float(crpix[0])
            hdr['CRPIX2'] = float(crpix[1])
            hdr['CRVAL1'] = float(crval[0])
            hdr['CRVAL2'] = float(crval[1])
            # CD: RA increases to the left (negative CD1_1).
            hdr['CD1_1'] = -float(scales[0])
            hdr['CD1_2'] = 0.0
            hdr['CD2_1'] = 0.0
            hdr['CD2_2'] = float(scales[1])
            hdr['RADESYS'] = hdr.get('RADESYS', 'ICRS')
            hdul.flush()


def _prep_one_frame(
    src: Path,
    outdir: Path,
    kind: str,
    stamp: WCS,
    bin_dir: Path,
    env: dict,
    skip_mask: bool,
) -> list[Path]:
    """Copy -> mask -> splitgroups -> keep stamp-overlapping chips."""
    dst = outdir / src.name
    shutil.copy2(src, dst)
    if not skip_mask:
        import subprocess

        tool = _MASK_TOOL[kind]
        try:
            run_logged_subprocess(
                [str(bin_dir / tool), dst.name],
                check=True,
                env=env,
                cwd=outdir,
                logger=logger,
                label=f'{tool} {dst.name}',
            )
        except subprocess.CalledProcessError as exc:
            # Official vismask can SIGSEGV on some DR1 DET MEFs; drop the frame.
            logger.error(
                '%s failed on %s (%s); skipping this frame',
                tool,
                dst.name,
                exc,
            )
            if dst.is_file():
                dst.unlink()
            return []
    stem = dst.name[:-5]
    for old in outdir.glob(f'{stem}.chip*.fits'):
        old.unlink()
    run_logged_subprocess(
        [str(bin_dir / 'splitgroups'), dst.name],
        check=True,
        env=env,
        cwd=outdir,
        logger=logger,
        label=f'splitgroups {dst.name}',
    )
    kept: list[Path] = []
    chips = sorted(outdir.glob(f'{stem}.chip*.fits'), key=_chip_index)
    for chip in chips:
        try:
            hdr = fits.getheader(chip, 0)
            ok = int(hdr.get('NAXIS', 0)) == 2 and (
                ext_overlaps_stamp(hdr, stamp) is not None
            )
        except Exception as exc:
            logger.warning('Cannot inspect %s: %s', chip.name, exc)
            ok = False
        if ok:
            try:
                flatten_wcs_to_tan_cd(chip)
            except Exception as exc:
                logger.warning('WCS flatten failed for %s: %s', chip.name, exc)
            kept.append(chip)
        else:
            chip.unlink()
    # The masked MEF (can be several GB) is only an intermediate.
    dst.unlink()
    logger.info('%s: kept %d/%d chip(s) over the stamp', src.name, len(kept), len(chips))
    return kept


def prepare_euclid_frames(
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
    ref_dir=None,
) -> int:
    """
    Stage Euclid VIS + NISP frames under *outdir* and write ``dolphot.param``.

    Parameters
    ----------
    base_dir : path-like
        Project root or reduction workdir (mosaic + align already run).
    outdir : path-like
        Staging directory (e.g. ``<project>/dolphot/euclid_0_0``). Replaced.
    ncores : int, optional
        Parallel workers (one frame per worker; each needs MEF-sized disk).
    dry_run : bool, optional
        Log the plan only; write nothing.
    ra, dec : float or str, optional
        Stamp center override; default ``box.json`` ``center``, else the
        coadd footprint.
    stamp_arcmin : float, optional
        Stamp side override (default ``box.json`` value or 12 arcmin).
    dolphot_bin : path-like, optional
        DOLPHOT ``bin`` directory (default: PATH, then /data/software/dolphot/bin).
    skip_mask, skip_sky : bool, optional
        Skip ``vismask`` / ``nispmask`` or ``calcsky``.
    ref_dir : path-like, optional
        Mosaic box directory (``.../ref_N``). Default: first discovered VIS
        coadd box under ``group_0``.

    Returns
    -------
    int
        ``0`` on success (or dry-run), ``1`` when inputs are missing.
    """
    from st123.stages.mosaic.box_ledger import read_box_ledger
    from st123.stages.photometry.dolphot import (
        _parallel_map,
        _prepend_bin_env,
        calc_sky,
    )
    from st123.stages.photometry.dolphot_split import write_split_paramfiles

    reduction = euclid_reduction_dir(base_dir)
    out = Path(outdir).expanduser().resolve()
    if ref_dir is not None:
        box_dir = Path(ref_dir).expanduser().resolve()
    else:
        discovered = discover_euclid_ref_dirs(base_dir)
        box_dir = (
            discovered[0]
            if discovered
            else reduction / 'reference' / 'group_0' / 'ref_0'
        )
    coadd = EuclidDataModel.find_vis_l3_coadd(box_dir)
    if coadd is None or not coadd.is_file():
        logger.error(
            'No VIS L3 coadd under %s; run mosaic --telescope euclid first '
            '(refusing a JHAT MEF as img0)',
            box_dir,
        )
        return 1
    ledger = read_box_ledger(box_dir)
    stamp = _stamp_for(coadd, ledger, ra, dec, stamp_arcmin)
    jhat = euclid_jhat_dir(reduction)
    frames = _frames_from_ledger(ledger, jhat, stamp)
    if not frames:
        logger.error(
            'No aligned Euclid frames for %s (ledger empty and none over stamp)',
            box_dir.name,
        )
        return 1
    nvis = sum(1 for _, k, _ in frames if k == 'vis')
    logger.info(
        'Euclid prep: box=%s ref=%s frames=%d (VIS %d, NISP %d) outdir=%s',
        box_dir.name,
        coadd.name,
        len(frames),
        nvis,
        len(frames) - nvis,
        out,
    )
    if dry_run:
        for p, kind, filt in frames:
            logger.info('[dry-run] %s %s -> %s', filt, p.name, out)
        return 0
    if out == reduction or out in reduction.parents or out in (
        jhat.resolve(),
        box_dir.resolve(),
    ):
        logger.error('Refusing to use %s as the staging directory', out)
        return 1

    bin_dir = _bin_dir(dolphot_bin)
    env = _prepend_bin_env(None, bin_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    ref = out / coadd.name
    shutil.copy2(coadd, ref)
    try:
        flatten_wcs_to_tan_cd(ref)
    except Exception as exc:
        logger.warning('WCS flatten failed for ref %s: %s', ref.name, exc)
    if not skip_mask and 'DOL_VIS' not in fits.getheader(ref, 0):
        from st123.stages.mosaic.euclid_coadd import VIS_READ_NOISE_E

        run_logged_subprocess(
            [
                str(bin_dir / 'euclidprocmosaic'),
                '1',
                '0',
                f'{VIS_READ_NOISE_E:g}',
                ref.name,
            ],
            check=True,
            env=env,
            cwd=out,
            logger=logger,
            label=f'euclidprocmosaic {ref.name}',
        )

    def _one(item: tuple[Path, str, str]) -> list[tuple[Path, str, str]]:
        src, kind, filt = item
        chips = _prep_one_frame(src, out, kind, stamp, bin_dir, env, skip_mask)
        return [(c, kind, filt) for c in chips]

    # vismask/nispmask are not safe under high concurrency on multi-GB MEFs.
    mask_workers = 1 if any(k == 'vis' for _, k, _ in frames) else min(int(ncores), 4)
    per_frame = _parallel_map(
        _one, frames, ncores=mask_workers, label='euclid mask'
    )
    rows = [row for group in per_frame for row in group]
    if not rows:
        logger.error('No detector/quadrant chips overlap the stamp')
        return 1
    chips = [r[0] for r in rows]
    if not skip_sky:
        calc_sky(
            [ref, *chips],
            instrument='euclid',
            dolphot_bin=bin_dir,
            ncores=ncores,
        )
    plan = write_split_paramfiles(
        out,
        refimage=ref,
        images=chips,
        phot_out=f'{out.name}.phot',
        global_params=dict(EuclidDataModel.DOLPHOT_BASE_PARAMS),
        image_kinds=[r[1] for r in rows],
        group_keys=[r[2] for r in rows],
    )
    logger.info('Wrote %s (%d chip(s) + ref)', plan.param_file, len(chips))
    return 0


def prepare_euclid_mosaic_boxes(
    base_dir,
    *,
    phot_outdir_root=None,
    outdir_prefix: str = 'euclid',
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
    """
    Run :func:`prepare_euclid_frames` for every ``group_0/ref_N`` VIS box.

    Staging dirs are ``<phot_outdir_root>/<outdir_prefix>_0_<N>`` (default
    ``<project>/dolphot/euclid_0_N``). When *outdir* is set and more than one
    box matches, only the first box is staged there (with a warning).
    """
    from st123.scripts.utils.options import resolve_project_root

    refs = discover_euclid_ref_dirs(base_dir)
    if group is not None and int(group) != 0:
        logger.error('Euclid mosaic boxes are under group_0 only (got group=%s)', group)
        return 1
    if box is not None:
        token = str(box).strip()
        refs = [p for p in refs if p.name == f'ref_{token}' or str(_box_id_from_ref_dir(p)) == token]
    if not refs:
        logger.error(
            'No Euclid VIS coadd boxes under %s/reference/group_0',
            euclid_reduction_dir(base_dir),
        )
        return 1

    project = Path(resolve_project_root(base_dir))
    root = (
        Path(phot_outdir_root).expanduser().resolve()
        if phot_outdir_root is not None
        else project / 'dolphot'
    )
    if outdir is not None and len(refs) > 1:
        logger.warning(
            'Multiple Euclid ref boxes (%d); --outdir stages only %s',
            len(refs),
            refs[0].name,
        )
        refs = refs[:1]

    rc_all = 0
    for ref_path in refs:
        box_id = _box_id_from_ref_dir(ref_path)
        dest = (
            Path(outdir).expanduser().resolve()
            if outdir is not None
            else root / f'{outdir_prefix}_0_{box_id}'
        )
        rc = prepare_euclid_frames(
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
