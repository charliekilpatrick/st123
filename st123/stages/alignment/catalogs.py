"""
Canonical source catalogs: build once per image, reuse everywhere.

Detection uses the strongest (deepest) instrument defaults. JHAT match cuts
(Nbright, SNR_min, ...) are applied as catalog *views* without rewriting the
full on-disk catalog.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from astropy.table import Table

logger = logging.getLogger(__name__)

# Schema version bumps invalidate cached catalogs when detection defaults change.
CATALOG_SCHEMA_VERSION = 1
CATALOG_DIRNAME = 'catalogs'
CATALOG_META_SUFFIX = '.catalog.json'


def catalogs_root(reduction_dir: str | Path) -> Path:
    """Return ``<reduction>/catalogs`` (created on demand by callers)."""
    return Path(reduction_dir).expanduser().resolve() / CATALOG_DIRNAME


def catalog_stem_for_image(image: str | Path) -> str:
    """Stable stem for catalog filenames (FITS basename without suffix)."""
    name = Path(image).name
    for ext in ('.fits.gz', '.fits'):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return Path(image).stem


def canonical_catalog_path(
    image: str | Path,
    *,
    reduction_dir: str | Path | None = None,
    catalogs_dir: str | Path | None = None,
) -> Path:
    """
    Path of the canonical full photometry catalog for *image*.

    When *catalogs_dir* / *reduction_dir* is set, catalogs live under
    ``catalogs/<stem>.phot.txt``. Otherwise fall back beside the FITS file
    (legacy layout).
    """
    stem = catalog_stem_for_image(image)
    if catalogs_dir is not None:
        root = Path(catalogs_dir).expanduser().resolve()
    elif reduction_dir is not None:
        root = catalogs_root(reduction_dir)
    else:
        return Path(image).expanduser().resolve().with_name(f'{stem}.phot.txt')
    return root / f'{stem}.phot.txt'


def catalog_meta_path(catalog_path: str | Path) -> Path:
    """Sidecar JSON next to a canonical catalog."""
    path = Path(catalog_path)
    return path.with_name(path.name + CATALOG_META_SUFFIX.replace('.catalog.json', '') + '.catalog.json')


def _file_fingerprint(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {
        'path': str(path),
        'size': int(st.st_size),
        'mtime_ns': int(getattr(st, 'st_mtime_ns', int(st.st_mtime * 1e9))),
    }


def detection_settings_for_image(image: str | Path) -> dict[str, Any]:
    """
    Strongest (deepest) detection settings for *image*.

    Uses the most permissive JHAT phot keys on the instrument datamodel so a
    single deep catalog can feed strict / relaxed / crowded *match* views.
    """
    from st123.datamodels.instrument import as_datamodel

    dm = as_datamodel(image)
    # Prefer explicit detection defaults when present; else deepest of JHAT maps.
    relaxed = dict(getattr(dm, 'JHAT_RELAXED', {}) or {})
    strict = dict(getattr(dm, 'JHAT_STRICT', {}) or {})
    # Strongest detection: lowest thresholds / SNR.
    find_thr = min(
        float(relaxed.get('find_stars_threshold', 3) or 3),
        float(strict.get('find_stars_threshold', 5) or 5),
    )
    snr_min = min(
        float(relaxed.get('SNR_min', 3) or 3),
        float(strict.get('SNR_min', 5) or 5),
    )
    return {
        'schema_version': CATALOG_SCHEMA_VERSION,
        'instrument': str(getattr(dm, 'instrument', '') or ''),
        'find_stars_threshold': find_thr,
        'SNR_min': snr_min,
        'ee_radius': 70,
        'source': 'st123.stages.alignment.catalogs',
    }


def _meta_matches(
    meta: dict[str, Any],
    *,
    image: Path,
    settings: dict[str, Any],
) -> bool:
    if int(meta.get('schema_version', -1)) != CATALOG_SCHEMA_VERSION:
        return False
    fp = meta.get('image') or {}
    cur = _file_fingerprint(image)
    if int(fp.get('size', -1)) != cur['size']:
        return False
    if int(fp.get('mtime_ns', -1)) != cur['mtime_ns']:
        return False
    for key in ('find_stars_threshold', 'SNR_min', 'ee_radius'):
        if float(meta.get('settings', {}).get(key, -1)) != float(settings.get(key, -2)):
            return False
    return True


def catalog_needs_build(
    image: str | Path,
    catalog_path: str | Path | None = None,
    *,
    reduction_dir: str | Path | None = None,
    catalogs_dir: str | Path | None = None,
) -> tuple[bool, str]:
    """Return ``(needs_build, reason)`` for the canonical catalog."""
    image_p = Path(image).expanduser().resolve()
    if not image_p.is_file():
        return True, 'image missing'
    cat = Path(
        catalog_path
        if catalog_path is not None
        else canonical_catalog_path(
            image_p, reduction_dir=reduction_dir, catalogs_dir=catalogs_dir
        )
    )
    if not cat.is_file():
        return True, 'catalog missing'
    meta_p = catalog_meta_path(cat)
    if not meta_p.is_file():
        return True, 'catalog meta missing'
    try:
        meta = json.loads(meta_p.read_text(encoding='ascii'))
    except Exception:
        return True, 'catalog meta unreadable'
    settings = detection_settings_for_image(image_p)
    if not _meta_matches(meta, image=image_p, settings=settings):
        return True, 'catalog stale'
    return False, 'catalog reuse'


def _write_meta(
    catalog_path: Path,
    *,
    image: Path,
    settings: dict[str, Any],
    n_sources: int,
    reused: bool,
) -> None:
    payload = {
        'schema_version': CATALOG_SCHEMA_VERSION,
        'image': _file_fingerprint(image),
        'settings': settings,
        'n_sources': int(n_sources),
        'reused': bool(reused),
        'catalog': str(catalog_path),
    }
    meta_p = catalog_meta_path(catalog_path)
    meta_p.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='ascii')


def _is_level3_i2d(image: str | Path) -> bool:
    name = Path(image).name.lower()
    return name.endswith(('.fits', '.fits.gz')) and 'i2d' in name


def _run_jhat_phot(image: str | Path, catalog_path: Path) -> Table:
    """Detect sources with JHAT ``jwst_photclass`` into *catalog_path*."""
    import numpy as np
    from jhat import jwst_photclass

    from st123.datamodels.instrument import as_datamodel
    from st123.utils.compatibility import patch_jwst_for_photutils3

    patch_jwst_for_photutils3()
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    photometry = jwst_photclass()
    photometry.run_phot(
        imagename=str(image),
        photfilename=str(catalog_path),
        overwrite=True,
        ee_radius=70,
    )
    table = Table.read(str(catalog_path), format='ascii')
    if _is_level3_i2d(image):
        # Align FITS SCI WCS sky coords (GWCS can disagree on L3 products).
        w = as_datamodel(image).sci_wcs()
        sky_xy = w.all_pix2world(table['x'], table['y'], 0)
        table['ra'] = np.asarray(sky_xy[0])
        table['dec'] = np.asarray(sky_xy[1])
        table.write(str(catalog_path), format='ascii', overwrite=True)
    return table


def ensure_source_catalog(
    image: str | Path,
    *,
    reduction_dir: str | Path | None = None,
    catalogs_dir: str | Path | None = None,
    catalog_path: str | Path | None = None,
    force: bool = False,
) -> tuple[Table, Path, bool]:
    """
    Build or reuse the canonical full source catalog for *image*.

    Returns
    -------
    table, path, reused
        Photometry table, catalog path, and whether an existing catalog was kept.
    """
    image_p = Path(image).expanduser().resolve()
    cat = Path(
        catalog_path
        if catalog_path is not None
        else canonical_catalog_path(
            image_p, reduction_dir=reduction_dir, catalogs_dir=catalogs_dir
        )
    )
    cat.parent.mkdir(parents=True, exist_ok=True)
    settings = detection_settings_for_image(image_p)

    need, reason = catalog_needs_build(
        image_p,
        cat,
        reduction_dir=reduction_dir,
        catalogs_dir=catalogs_dir,
    )
    if force:
        need, reason = True, 'force'
    if not need:
        table = Table.read(str(cat), format='ascii')
        logger.info('CATALOG reuse %s (%s sources)', cat.name, len(table))
        return table, cat, True

    logger.info('CATALOG build %s (%s)', cat.name, reason)
    table = _run_jhat_phot(image_p, cat)
    _write_meta(cat, image=image_p, settings=settings, n_sources=len(table), reused=False)
    logger.info('CATALOG wrote %s (%s sources)', cat.name, len(table))
    return table, cat, False


def filter_catalog_view(
    table: Table,
    *,
    snr_min: float | None = None,
    objmag_lim: tuple[float, float] | None = None,
    nbright: int | None = None,
    sharpness_lim: tuple[float, float] | None = None,
) -> Table:
    """
    Return a filtered *view* of a full catalog for JHAT matching.

    Does not write to disk. Cuts are applied only when the column exists.
    """
    out = table
    if snr_min is not None and 'snr' in out.colnames:
        out = out[out['snr'] >= float(snr_min)]
    elif snr_min is not None and 'SNR' in out.colnames:
        out = out[out['SNR'] >= float(snr_min)]
    if objmag_lim is not None and 'mag' in out.colnames:
        lo, hi = float(objmag_lim[0]), float(objmag_lim[1])
        out = out[(out['mag'] >= lo) & (out['mag'] <= hi)]
    if sharpness_lim is not None and 'sharpness' in out.colnames:
        lo, hi = float(sharpness_lim[0]), float(sharpness_lim[1])
        out = out[(out['sharpness'] >= lo) & (out['sharpness'] <= hi)]
    if nbright is not None and int(nbright) > 0 and 'mag' in out.colnames:
        out = out.copy()
        out.sort('mag')
        out = out[: int(nbright)]
    return out


def write_catalog_view(
    table: Table,
    dest: str | Path,
    *,
    snr_min: float | None = None,
    objmag_lim: tuple[float, float] | None = None,
    nbright: int | None = None,
    sharpness_lim: tuple[float, float] | None = None,
) -> Path:
    """Filter *table* and write a temporary view for JHAT (optional on-disk)."""
    view = filter_catalog_view(
        table,
        snr_min=snr_min,
        objmag_lim=objmag_lim,
        nbright=nbright,
        sharpness_lim=sharpness_lim,
    )
    dest_p = Path(dest)
    dest_p.parent.mkdir(parents=True, exist_ok=True)
    view.write(str(dest_p), format='ascii', overwrite=True)
    return dest_p


def settings_digest(settings: dict[str, Any]) -> str:
    """Short stable hash of detection settings (for graph / provenance)."""
    blob = json.dumps(settings, sort_keys=True, separators=(',', ':')).encode('ascii')
    return hashlib.sha1(blob).hexdigest()[:12]
