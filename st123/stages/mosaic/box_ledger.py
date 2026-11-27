"""
Single mosaic-box ledger (``box.json``).

One machine-readable sidecar per ``reference/group_*/ref_*`` directory holds:
dolphot frame/coadd manifests, mosaic QA, and shared stamp WCS. Replaces
``dolphot_frames*.txt``, ``frame_qa.json``, ``astrometric_frame_qa.json``,
``jwst_astrometric_frame_qa.json``, and ``stamp_wcs.fits``.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

logger = logging.getLogger(__name__)

BOX_LEDGER_NAME = 'box.json'
BOX_LEDGER_SCHEMA = 'st123.box_ledger/v1'
DRIZZLE_INPUTS_DIRNAME = 'drizzle_inputs'
DRIZZLE_INPUT_SUFFIX = '.driz_in.fits'

# Legacy sidecars removed when the ledger is written.
_LEGACY_SIDECAR_NAMES = (
    'dolphot_frames.txt',
    'frame_qa.json',
    'astrometric_frame_qa.json',
    'jwst_astrometric_frame_qa.json',
    'stamp_wcs.fits',
)
_LEGACY_SIDECAR_GLOBS = (
    'dolphot_frames_*.txt',
    '*_astrodrizzle.log',
)


def utc_now_iso() -> str:
    """UTC timestamp suitable for ledger stamps (second resolution)."""
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace('+00:00', 'Z')
    )


def box_ledger_path(outdir: str | Path) -> Path:
    """Path to ``box.json`` under a mosaic box directory."""
    return Path(outdir).expanduser().resolve() / BOX_LEDGER_NAME


def drizzle_inputs_dir(outdir: str | Path) -> Path:
    """Persistent staging directory for mutated drizzle inputs."""
    return Path(outdir).expanduser().resolve() / DRIZZLE_INPUTS_DIRNAME


def drizzle_input_name(src_name: str) -> str:
    """
    Distinct staged basename for a calibrated input.

    ``iep31hj0q_flc.fits`` -> ``iep31hj0q_flc.driz_in.fits``
    """
    name = Path(src_name).name
    if name.endswith(DRIZZLE_INPUT_SUFFIX):
        return name
    if name.lower().endswith('.fits'):
        return name[: -len('.fits')] + DRIZZLE_INPUT_SUFFIX
    return name + DRIZZLE_INPUT_SUFFIX


def drizzle_scratch_name(staged_name: str) -> str:
    """
    AstroDrizzle cwd basename for a staged drizzle input.

    Persistent copies use ``*.driz_in.fits``. Scratch must use the original
    calib basename (``*_c0m.fits``, ``*_flc.fits``, ...) because drizzlepac
    WFPC2 DQ discovery takes the 4 characters before ``.fits`` (expects
    ``_c0m``) and replaces the first three with ``_c1``. A ``.driz_in.fits``
    suffix makes that window ``z_in`` and looks for ``*.dri_c1n.fits``.
    """
    name = Path(staged_name).name
    if name.endswith(DRIZZLE_INPUT_SUFFIX):
        return name[: -len(DRIZZLE_INPUT_SUFFIX)] + '.fits'
    return name


def empty_box_ledger(
    *,
    group: int | None = None,
    box: int | str | None = None,
    mission: str | None = None,
) -> dict[str, Any]:
    """Fresh ledger document."""
    now = utc_now_iso()
    return {
        'schema': BOX_LEDGER_SCHEMA,
        'created_utc': now,
        'updated_utc': now,
        'mission': mission,
        'group': group,
        'box': box,
        'stamp_wcs': None,
        'coadds': [],
        'frames': [],
        'dolphot': {
            'ref': None,
            'frames': [],
            'by_filter': {},
        },
        'qa': None,
        'staged_inputs': {
            'dir': DRIZZLE_INPUTS_DIRNAME,
            'files': [],
        },
    }


def read_box_ledger(outdir: str | Path) -> dict[str, Any] | None:
    """Load ``box.json`` or return ``None`` when missing/invalid."""
    path = box_ledger_path(outdir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning('Could not read box ledger %s: %s', path, exc)
        return None
    if not isinstance(data, dict):
        return None
    return data


def write_box_ledger(
    outdir: str | Path,
    ledger: Mapping[str, Any],
    *,
    purge_legacy: bool = True,
) -> Path:
    """
    Atomically write ``box.json`` and optionally remove legacy sidecars.

    Returns
    -------
    pathlib.Path
        Path to the written ledger.
    """
    out = Path(outdir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    path = out / BOX_LEDGER_NAME
    payload = dict(ledger)
    payload['schema'] = BOX_LEDGER_SCHEMA
    payload['updated_utc'] = utc_now_iso()
    if not payload.get('created_utc'):
        payload['created_utc'] = payload['updated_utc']
    text = json.dumps(payload, indent=2, default=str) + '\n'
    fd, tmp_name = tempfile.mkstemp(
        prefix='.box_ledger_',
        suffix='.json',
        dir=str(out),
    )
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    if purge_legacy:
        purge_legacy_box_sidecars(out)
    return path


def purge_legacy_box_sidecars(outdir: str | Path) -> list[str]:
    """Delete superseded sidecars next to ``box.json``. Returns removed names."""
    out = Path(outdir).expanduser().resolve()
    removed: list[str] = []
    for name in _LEGACY_SIDECAR_NAMES:
        p = out / name
        if p.is_file():
            try:
                p.unlink()
                removed.append(name)
            except OSError as exc:
                logger.warning('Could not remove legacy sidecar %s: %s', p, exc)
    for pattern in _LEGACY_SIDECAR_GLOBS:
        for p in out.glob(pattern):
            if not p.is_file():
                continue
            try:
                p.unlink()
                removed.append(p.name)
            except OSError as exc:
                logger.warning('Could not remove legacy sidecar %s: %s', p, exc)
    if removed:
        logger.info(
            'Removed legacy box sidecars under %s: %s',
            out.name,
            ', '.join(sorted(set(removed))),
        )
    return removed


def load_or_create_box_ledger(
    outdir: str | Path,
    *,
    group: int | None = None,
    box: int | str | None = None,
    mission: str | None = None,
) -> dict[str, Any]:
    """Return existing ledger or a new empty one."""
    existing = read_box_ledger(outdir)
    if existing is not None:
        if group is not None and existing.get('group') is None:
            existing['group'] = group
        if box is not None and existing.get('box') is None:
            existing['box'] = box
        if mission and not existing.get('mission'):
            existing['mission'] = mission
        return existing
    return empty_box_ledger(group=group, box=box, mission=mission)


def stamp_wcs_to_dict(box_wcs) -> dict[str, Any]:
    """Serialize an ``astropy.wcs.WCS`` stamp to a JSON-friendly dict."""
    from st123.stages.mosaic.mosaic import (
        _ensure_pc_cdelt_header,
        strip_header_obsgeo,
        wcs_without_observatory,
    )

    stamp = wcs_without_observatory(box_wcs)
    nx, ny = stamp.pixel_shape or (
        int(stamp._naxis[0]),
        int(stamp._naxis[1]),
    )
    hdr = _ensure_pc_cdelt_header(stamp.to_header(relax=True), stamp)
    strip_header_obsgeo(hdr)
    cards: dict[str, Any] = {}
    for key in hdr.keys():
        if key in ('COMMENT', 'HISTORY', ''):
            continue
        val = hdr.get(key)
        if hasattr(val, 'item'):
            try:
                val = val.item()
            except Exception:
                val = str(val)
        cards[str(key)] = val
    cards['MOSNX'] = int(nx)
    cards['MOSNY'] = int(ny)
    cards['STAMPWCS'] = True
    return {
        'naxis1': int(nx),
        'naxis2': int(ny),
        'header': cards,
    }


def stamp_wcs_from_dict(data: Mapping[str, Any]):
    """Rebuild an ``astropy.wcs.WCS`` from :func:`stamp_wcs_to_dict` output."""
    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning

    from st123.stages.mosaic.mosaic import strip_header_obsgeo, wcs_without_observatory

    if not data:
        return None
    hdr_map = data.get('header') or {}
    hdr = fits.Header()
    for key, val in hdr_map.items():
        try:
            hdr[key] = val
        except Exception:
            hdr[key] = str(val)
    nx = int(data.get('naxis1') or hdr.get('MOSNX') or 0)
    ny = int(data.get('naxis2') or hdr.get('MOSNY') or 0)
    strip_header_obsgeo(hdr)
    if nx > 0 and ny > 0:
        hdr['NAXIS'] = 2
        hdr['NAXIS1'] = nx
        hdr['NAXIS2'] = ny
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FITSFixedWarning)
        stamp = WCS(hdr, naxis=2)
    stamp = wcs_without_observatory(stamp)
    if nx > 0 and ny > 0:
        stamp.pixel_shape = (nx, ny)
        stamp._naxis = [nx, ny]
    return stamp


def update_stamp_wcs(
    outdir: str | Path,
    box_wcs,
    *,
    group: int | None = None,
    box: int | str | None = None,
    mission: str | None = None,
) -> Path:
    """Persist stamp WCS into ``box.json`` (no ``stamp_wcs.fits``)."""
    ledger = load_or_create_box_ledger(
        outdir, group=group, box=box, mission=mission
    )
    ledger['stamp_wcs'] = stamp_wcs_to_dict(box_wcs)
    return write_box_ledger(outdir, ledger)


def _legacy_dolphot_frames(outdir: Path) -> tuple[str | None, list[str]]:
    """Best-effort parse of a legacy ``dolphot_frames.txt`` (ref, frames)."""
    path = Path(outdir) / 'dolphot_frames.txt'
    if not path.is_file():
        return None, []
    ref: str | None = None
    frames: list[str] = []
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith('# ref '):
                ref = str(Path(s[len('# ref ') :].strip()).resolve())
                continue
            if s.startswith('#'):
                continue
            frames.append(str(Path(s).resolve()))
    except OSError:
        return None, []
    return ref, frames


def update_dolphot_manifest(
    outdir: str | Path,
    *,
    refimage: str | Path,
    frames: Sequence[str | Path],
    instrument: str | None = None,
    filt: str | None = None,
    group: int | None = None,
    box: int | str | None = None,
    mission: str | None = None,
    merge: bool = True,
) -> Path:
    """
    Upsert dolphot ref + frame paths into the box ledger.

    When *merge* is True, union with any frames already recorded (and any
    legacy ``dolphot_frames.txt`` still on disk before purge).
    """
    out = Path(outdir)
    ledger = load_or_create_box_ledger(
        out, group=group, box=box, mission=mission
    )
    dolphot = dict(ledger.get('dolphot') or {})
    by_filter = dict(dolphot.get('by_filter') or {})
    existing: list[str] = []
    if merge:
        existing = [str(Path(p).resolve()) for p in (dolphot.get('frames') or [])]
        if not existing:
            _legacy_ref, legacy_frames = _legacy_dolphot_frames(out)
            existing.extend(legacy_frames)
            if _legacy_ref and not dolphot.get('ref'):
                # Prefer an on-disk JWST i2d when present (checked below).
                dolphot['ref'] = _legacy_ref
    new_frames = sorted(
        {
            str(Path(p).resolve())
            for p in list(existing) + [str(p) for p in frames]
        }
    )
    ref_out = Path(refimage).resolve()
    # Prefer on-disk JWST i2d as shared ref when present.
    if not str(ref_out).lower().endswith('_i2d.fits') or not ref_out.is_file():
        i2ds = sorted(Path(outdir).glob('coadd_*_i2d.fits'))
        if i2ds:

            def _rank(p: Path) -> tuple[int, str]:
                name = p.name.lower()
                for i, key in enumerate(
                    ('f150w2', 'f200w', 'f150w', 'f115w', 'f090w', 'f070w')
                ):
                    if f'_{key}_' in name:
                        return (i, name)
                return (99, name)

            i2ds.sort(key=_rank)
            ref_out = i2ds[0].resolve()
    dolphot['ref'] = str(ref_out)
    dolphot['frames'] = new_frames
    if instrument and filt:
        key = f'{str(instrument).lower()}_{str(filt).lower()}'
        by_filter[key] = {
            'instrument': str(instrument).lower(),
            'filter': str(filt).lower(),
            'ref': str(Path(refimage).resolve()),
            'frames': sorted(
                {str(Path(p).resolve()) for p in frames}
            ),
        }
        dolphot['by_filter'] = by_filter
    ledger['dolphot'] = dolphot
    # Mirror a flat frames list for quick inspection.
    frame_rows = list(ledger.get('frames') or [])
    known = {str(r.get('path')) for r in frame_rows if isinstance(r, dict)}
    for p in new_frames:
        if p not in known:
            frame_rows.append(
                {
                    'path': p,
                    'instrument': (
                        str(instrument).lower() if instrument else None
                    ),
                    'filter': str(filt).lower() if filt else None,
                }
            )
            known.add(p)
    ledger['frames'] = frame_rows
    return write_box_ledger(outdir, ledger)


def update_box_qa(
    outdir: str | Path,
    qa: Mapping[str, Any],
    *,
    group: int | None = None,
    box: int | str | None = None,
    mission: str | None = None,
) -> Path:
    """Store mosaic / unify QA under ``qa`` in the box ledger."""
    ledger = load_or_create_box_ledger(
        outdir, group=group, box=box, mission=mission
    )
    ledger['qa'] = dict(qa)
    return write_box_ledger(outdir, ledger)


def record_staged_input(
    outdir: str | Path,
    staged_path: str | Path,
    *,
    source_path: str | Path | None = None,
) -> Path:
    """Append a drizzle_inputs entry to the ledger."""
    ledger = load_or_create_box_ledger(outdir)
    staged = dict(ledger.get('staged_inputs') or {})
    staged['dir'] = DRIZZLE_INPUTS_DIRNAME
    files = list(staged.get('files') or [])
    entry = {
        'path': str(Path(staged_path).resolve()),
        'name': Path(staged_path).name,
        'source': str(Path(source_path).resolve()) if source_path else None,
    }
    files = [f for f in files if f.get('name') != entry['name']]
    files.append(entry)
    staged['files'] = files
    ledger['staged_inputs'] = staged
    return write_box_ledger(outdir, ledger)


def record_coadd(
    outdir: str | Path,
    coadd_path: str | Path,
    *,
    instrument: str | None = None,
    filt: str | None = None,
    group: int | None = None,
    box: int | str | None = None,
    mission: str | None = None,
) -> Path:
    """Upsert a coadd product row in the box ledger."""
    ledger = load_or_create_box_ledger(
        outdir, group=group, box=box, mission=mission
    )
    path = str(Path(coadd_path).resolve())
    rows = list(ledger.get('coadds') or [])
    entry = {
        'path': path,
        'name': Path(coadd_path).name,
        'instrument': str(instrument).lower() if instrument else None,
        'filter': str(filt).lower() if filt else None,
    }
    rows = [r for r in rows if r.get('path') != path and r.get('name') != entry['name']]
    rows.append(entry)
    ledger['coadds'] = rows
    return write_box_ledger(outdir, ledger)


def parse_dolphot_from_ledger(
    ledger: Mapping[str, Any],
    *,
    outdir: str | Path | None = None,
) -> tuple[Path, list[Path], int, int | str]:
    """
    Extract dolphot (ref, frames, group, box) from a ledger document.

    Raises
    ------
    ValueError
        When ref or frames are missing.
    """
    dolphot = ledger.get('dolphot') or {}
    ref = dolphot.get('ref')
    frames_raw = dolphot.get('frames') or []
    if not ref:
        raise ValueError('box ledger missing dolphot.ref')
    if not frames_raw:
        raise ValueError('box ledger missing dolphot.frames')
    group = int(ledger.get('group') or 0)
    box: int | str = ledger.get('box') if ledger.get('box') is not None else 0
    if isinstance(box, str) and box.isdigit():
        box = int(box)
    return Path(ref), [Path(p) for p in frames_raw], group, box


def discover_box_ledger_paths(reference_root: str | Path) -> list[Path]:
    """All ``box.json`` files under ``reference/group_*/ref_*``."""
    root = Path(reference_root)
    return sorted(root.glob(f'group_*/ref_*/{BOX_LEDGER_NAME}'))
