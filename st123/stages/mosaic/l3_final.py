"""
Shared final JWST Level-3 coadd builder used by align and mosaic.

Align may build an L3 as part of the lock-tree hub step; that product is the
canonical ``coadd_{group}_{ref}_{instrument}_{filter}_i2d.fits`` under
``reduction/reference/group_*/ref_*``. Mosaic skips rebuilding when the graph
marks the coadd as ``final_l3`` and inputs match.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

from astropy.table import Table

logger = logging.getLogger(__name__)

L3_MANIFEST_NAME = 'l3_inputs.json'


def reference_box_dir(
    reduction_dir: str | Path,
    group_id: int | str,
    box_id: int | str,
) -> Path:
    """Return ``<reduction>/reference/group_<G>/ref_<B>``."""
    from st123.stages.mosaic.mosaic import mosaic_box_dirname

    root = Path(reduction_dir).expanduser().resolve()
    return root / 'reference' / f'group_{group_id}' / mosaic_box_dirname(box_id)


def final_coadd_path(
    reduction_dir: str | Path,
    group_id: int | str,
    box_id: int | str,
    filter_name: str,
    instrument: str | None = None,
) -> Path:
    """Canonical final L3 path for one group/box/filter."""
    from st123.stages.mosaic.mosaic import mosaic_coadd_basename

    box = reference_box_dir(reduction_dir, group_id, box_id)
    name = mosaic_coadd_basename(group_id, box_id, filter_name, instrument=instrument)
    return box / name


def _input_fingerprint(paths: Sequence[str | Path]) -> dict[str, Any]:
    rows = []
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        st = p.stat() if p.is_file() else None
        rows.append(
            {
                'name': p.name,
                'path': str(p),
                'size': int(st.st_size) if st else None,
                'mtime_ns': int(getattr(st, 'st_mtime_ns', int(st.st_mtime * 1e9)))
                if st
                else None,
            }
        )
    rows.sort(key=lambda r: r['name'])
    blob = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode('ascii')
    return {
        'inputs': rows,
        'digest': hashlib.sha1(blob).hexdigest(),
    }


def write_l3_manifest(
    box_dir: Path,
    *,
    coadd_path: Path,
    input_files: Sequence[str | Path],
    filter_name: str,
    group_id: int | str,
    box_id: int | str,
    instrument: str | None,
    source: str,
) -> Path:
    """Write ``l3_inputs.json`` beside the final coadd."""
    fp = _input_fingerprint(input_files)
    payload = {
        'final_l3': True,
        'source': source,
        'group_id': str(group_id),
        'box_id': str(box_id),
        'filter': str(filter_name).lower(),
        'instrument': instrument,
        'coadd': str(coadd_path),
        'input_digest': fp['digest'],
        'inputs': fp['inputs'],
    }
    dest = box_dir / L3_MANIFEST_NAME
    # One manifest per box can list multiple filters.
    existing: dict[str, Any] = {}
    if dest.is_file():
        try:
            existing = json.loads(dest.read_text(encoding='ascii'))
        except Exception:
            existing = {}
    filters = dict(existing.get('filters') or {})
    filters[str(filter_name).lower()] = payload
    out = {
        'group_id': str(group_id),
        'box_id': str(box_id),
        'filters': filters,
    }
    dest.write_text(json.dumps(out, indent=2, sort_keys=True) + '\n', encoding='ascii')
    return dest


def final_l3_is_current(
    reduction_dir: str | Path,
    group_id: int | str,
    box_id: int | str,
    filter_name: str,
    input_files: Sequence[str | Path],
    *,
    instrument: str | None = None,
) -> tuple[bool, str, Path]:
    """
    Return whether a final coadd exists and matches *input_files*.

    Returns ``(ok, reason, coadd_path)``.
    """
    coadd = final_coadd_path(
        reduction_dir, group_id, box_id, filter_name, instrument=instrument
    )
    if not coadd.is_file():
        return False, 'coadd missing', coadd
    manifest = reference_box_dir(reduction_dir, group_id, box_id) / L3_MANIFEST_NAME
    if not manifest.is_file():
        return False, 'manifest missing', coadd
    try:
        data = json.loads(manifest.read_text(encoding='ascii'))
        entry = (data.get('filters') or {}).get(str(filter_name).lower())
    except Exception:
        return False, 'manifest unreadable', coadd
    if not entry or not entry.get('final_l3'):
        return False, 'not marked final', coadd
    want = _input_fingerprint(input_files)['digest']
    if str(entry.get('input_digest')) != want:
        return False, 'inputs changed', coadd
    return True, 'reuse', coadd


def build_final_jwst_coadd(
    input_files: Sequence[str | Path],
    *,
    reduction_dir: str | Path,
    group_id: int | str,
    box_id: int | str,
    filter_name: str,
    instrument: str | None = None,
    force: bool = False,
    source: str = 'align',
    pixel_scale: float | None = None,
    wcs_out=None,
    shape_out: tuple[int, int] | None = None,
    sci_header=None,
    gwcs_file: str | None = None,
) -> tuple[Path, bool]:
    """
    Build (or reuse) the canonical final L3 coadd for one filter.

    Uses :func:`st123.stages.mosaic.mosaic.create_coadd_mosaic` so align and
    mosaic share one Image3 path.

    Returns
    -------
    coadd_path, reused
    """
    from st123.stages.mosaic.mosaic import create_coadd_mosaic
    from st123.utils.helpers import input_list

    reduction_dir = Path(reduction_dir).expanduser().resolve()
    box_dir = reference_box_dir(reduction_dir, group_id, box_id)
    box_dir.mkdir(parents=True, exist_ok=True)
    coadd = final_coadd_path(
        reduction_dir, group_id, box_id, filter_name, instrument=instrument
    )

    if not force:
        ok, reason, existing = final_l3_is_current(
            reduction_dir,
            group_id,
            box_id,
            filter_name,
            input_files,
            instrument=instrument,
        )
        if ok:
            logger.info('L3 reuse %s (%s)', existing.name, reason)
            return existing, True

    paths = [str(Path(p).expanduser().resolve()) for p in input_files]
    if not paths:
        raise ValueError('build_final_jwst_coadd requires input_files')

    # Stage inputs as basenames for the ASN (create_coadd_mosaic uses basenames).
    # Work in box_dir so relative ASN names resolve; symlink inputs if needed.
    work = box_dir / f'_l3_work_{str(filter_name).lower()}'
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    staged: list[str] = []
    for src in paths:
        dest = work / Path(src).name
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        try:
            os.symlink(src, dest)
        except OSError:
            shutil.copy2(src, dest)
        staged.append(str(dest))

    table = input_list(staged)
    # Restrict to requested filter when the table carries filter metadata.
    if 'filter' in table.colnames:
        filt_l = str(filter_name).lower()
        keep = [str(r).lower() == filt_l for r in table['filter']]
        if any(keep):
            table = table[keep]

    logger.info(
        'L3 build %s from %d frame(s) (source=%s)',
        coadd.name,
        len(table),
        source,
    )
    has_stamp_wcs = (
        sci_header is not None or wcs_out is not None or gwcs_file is not None
    )
    if has_stamp_wcs:
        # Mosaic / stamp path: shared output GWCS on the box footprint.
        raw_i2d = create_coadd_mosaic(
            table,
            str(work),
            str(filter_name).lower(),
            sci_header=sci_header,
            wcs_out=wcs_out,
            shape_out=shape_out,
            gwcs_file=gwcs_file,
            pixel_scale=pixel_scale,
        )
    else:
        # Align hub path: no shared stamp yet. Use free Image3 (legacy visit
        # mosaic) then promote the i2d into the canonical coadd name so mosaic
        # can skip when inputs match.
        from st123.stages.alignment.align import generate_level3_mosaic

        logger.info(
            'L3 build without stamp WCS; using free Image3 for %s',
            coadd.name,
        )
        raw_i2d = generate_level3_mosaic(
            [str(r['image']) for r in table],
            str(work),
        )
    raw_p = Path(raw_i2d)
    if not raw_p.is_file():
        # Fallback: search work tree for an i2d.
        found = list(work.rglob('*_i2d.fits'))
        if not found:
            raise FileNotFoundError(f'Image3 produced no i2d under {work}')
        raw_p = found[0]

    if coadd.exists() or coadd.is_symlink():
        coadd.unlink()
    shutil.move(str(raw_p), str(coadd))
    write_l3_manifest(
        box_dir,
        coadd_path=coadd,
        input_files=paths,
        filter_name=filter_name,
        group_id=group_id,
        box_id=box_id,
        instrument=instrument,
        source=source,
    )
    # Drop Image3 scratch (ASN, out_*/, cris, catalogs) -- keep only final coadd.
    shutil.rmtree(work, ignore_errors=True)
    logger.info('L3 wrote %s', coadd)
    return coadd, False


def should_skip_mosaic_filter(
    reduction_dir: str | Path,
    group_id: int | str,
    box_id: int | str,
    filter_name: str,
    input_files: Sequence[str | Path],
    *,
    instrument: str | None = None,
) -> tuple[bool, str, Path | None]:
    """Mosaic gate: skip when align (or prior mosaic) already wrote final L3."""
    ok, reason, path = final_l3_is_current(
        reduction_dir,
        group_id,
        box_id,
        filter_name,
        input_files,
        instrument=instrument,
    )
    if ok:
        return True, reason, path
    return False, reason, path if path.is_file() else None
