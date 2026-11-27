"""ESA Euclid Science Archive download helpers (astroquery.esa.euclid)."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional, Sequence

from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.units import Quantity

from st123.stages.download.download import MastDownloadResult
from st123.utils.logging import capture_output

logger = logging.getLogger(__name__)

# Public DR1 calibrated imaging products used for DOLPHOT.
DEFAULT_PRODUCT_TYPES: frozenset[str] = frozenset(
    {
        'DpdVisCalibratedQuadFrame',
        'DpdNirCalibratedFrame',
    }
)

_FILTER_TO_INSTRUMENT: dict[str, str] = {
    'VIS': 'VIS',
    'NIR_Y': 'NISP',
    'NIR_J': 'NISP',
    'NIR_H': 'NISP',
    'Y': 'NISP',
    'J': 'NISP',
    'H': 'NISP',
}


def normalize_euclid_filter(name: object) -> str:
    """Map archive filter tokens onto VIS / NIR_Y / NIR_J / NIR_H."""
    key = str(name or '').strip().upper()
    if key in {'VIS', 'IE', 'I_E'}:
        return 'VIS'
    if key in {'NIR_Y', 'YE', 'Y'}:
        return 'NIR_Y'
    if key in {'NIR_J', 'JE', 'J'}:
        return 'NIR_J'
    if key in {'NIR_H', 'HE', 'H'}:
        return 'NIR_H'
    return key


def instrument_for_filter(filt: str) -> str:
    """Return VIS or NISP for a normalized Euclid filter name."""
    return _FILTER_TO_INSTRUMENT.get(normalize_euclid_filter(filt), 'NISP')


def is_imaging_calibrated_product(product_type: object) -> bool:
    """True for VIS/NISP calibrated frames used by DOLPHOT."""
    return str(product_type or '').strip() in DEFAULT_PRODUCT_TYPES


def filter_calibrated_frame_table(
    table: Table,
    *,
    instruments: Sequence[str] | None = None,
    allowed_filters: Sequence[str] | None = None,
    product_types: Sequence[str] | None = None,
) -> Table:
    """
    Keep imaging calibrated frames matching instrument / filter lists.

    Parameters
    ----------
    table
        Rows from ``dr1.calibrated_frame`` (or equivalent).
    instruments
        ``VIS`` / ``NISP`` (case-insensitive). ``None`` keeps both.
    allowed_filters
        Normalized filter whitelist. ``None`` keeps all imaging filters.
    product_types
        Product-type whitelist (default: VIS + NISP calibrated frames).
    """
    if table is None or len(table) == 0:
        return table
    wanted_types = {
        str(p).strip()
        for p in (product_types if product_types is not None else DEFAULT_PRODUCT_TYPES)
        if str(p).strip()
    }
    keep = []
    inst_set = None
    if instruments is not None:
        inst_set = {str(i).strip().upper() for i in instruments if str(i).strip()}
        # Mission aliases.
        if 'EUCLID' in inst_set:
            inst_set.update({'VIS', 'NISP'})
        inst_set.discard('EUCLID')
    filt_set = None
    if allowed_filters is not None:
        filt_set = {normalize_euclid_filter(f) for f in allowed_filters}

    for row in table:
        ptype = str(row['product_type']) if 'product_type' in table.colnames else ''
        if wanted_types and ptype not in wanted_types:
            keep.append(False)
            continue
        filt = normalize_euclid_filter(
            row['filter_name'] if 'filter_name' in table.colnames else ''
        )
        if filt_set is not None and filt not in filt_set:
            keep.append(False)
            continue
        inst = str(
            row['instrument_name'] if 'instrument_name' in table.colnames else ''
        ).strip().upper()
        if not inst:
            inst = instrument_for_filter(filt)
        if inst_set is not None and inst not in inst_set:
            keep.append(False)
            continue
        keep.append(True)
    return table[keep]


def query_euclid_calibrated_frames(
    coord: SkyCoord,
    radius: Quantity,
    *,
    table_name: str = 'dr1.calibrated_frame',
    schema: str = 'dr1',
) -> Table:
    """
    Cone-search Euclid calibrated frames around *coord*.

    Uses ``astroquery.esa.euclid.Euclid.cone_search`` on the public PDR TAP.
    """
    from astroquery.esa.euclid import Euclid

    Euclid.ROW_LIMIT = -1
    # schema kept for callers; cone_search uses fully-qualified table_name.
    del schema
    logger.info(
        'Euclid TAP cone %s radius=%s table=%s',
        coord.to_string('decimal'),
        radius,
        table_name,
    )
    with capture_output():
        job = Euclid.cone_search(
            coord,
            radius,
            table_name=table_name,
            ra_column_name='ra',
            dec_column_name='dec',
        )
    tab = job.get_results() if hasattr(job, 'get_results') else job
    if tab is None:
        return Table()
    return tab


def observation_subdir(
    outdir: str | Path,
    *,
    instrument: str,
    filt: str,
    observation_id: object,
) -> Path:
    """Return ``download/Euclid/{VIS|NISP}/{filter}/{obsid}/``."""
    root = Path(outdir)
    inst = 'VIS' if str(instrument).upper() == 'VIS' else 'NISP'
    filt_n = normalize_euclid_filter(filt)
    return root / 'Euclid' / inst / filt_n / str(observation_id)


def download_euclid_products(
    table: Table,
    outdir: str | Path,
    *,
    dry_run: bool = False,
    schema: str = 'dr1',
    skip_existing: bool = True,
) -> MastDownloadResult:
    """
    Download calibrated-frame rows via ``Euclid.get_product(file_name=...)``.

    Skips files that already exist with non-zero size when *skip_existing*.
    """
    from astroquery.esa.euclid import Euclid

    if table is None or len(table) == 0:
        return MastDownloadResult(0)

    n_ok = 0
    n_fail = 0
    n_skip = 0
    for row in table:
        file_name = str(row['file_name'])
        filt = normalize_euclid_filter(
            row['filter_name'] if 'filter_name' in table.colnames else ''
        )
        inst = str(
            row['instrument_name'] if 'instrument_name' in table.colnames else ''
        ).strip().upper() or instrument_for_filter(filt)
        obsid = row['observation_id'] if 'observation_id' in table.colnames else 'unknown'
        dest_dir = observation_subdir(
            outdir, instrument=inst, filt=filt, observation_id=obsid
        )
        dest = dest_dir / file_name
        if skip_existing and dest.is_file() and dest.stat().st_size > 0:
            logger.info('Skip existing %s (%d bytes)', dest, dest.stat().st_size)
            n_skip += 1
            n_ok += 1
            continue
        if dry_run:
            logger.info('DRY-RUN would download %s -> %s', file_name, dest)
            n_ok += 1
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + '.part')
        try:
            logger.info('Downloading %s -> %s', file_name, dest)
            with capture_output():
                path = Euclid.get_product(
                    file_name=file_name,
                    schema=schema,
                    output_file=str(tmp),
                    verbose=False,
                )
            # Client may return a list or alternate path.
            if isinstance(path, (list, tuple)) and path:
                src = Path(str(path[0]))
            elif path:
                src = Path(str(path))
            else:
                src = tmp
            if src.resolve() != dest.resolve():
                if src.is_file():
                    shutil.move(str(src), str(dest))
                elif tmp.is_file():
                    shutil.move(str(tmp), str(dest))
            elif tmp.is_file() and not dest.is_file():
                shutil.move(str(tmp), str(dest))
            if not dest.is_file() or dest.stat().st_size <= 0:
                raise RuntimeError(f'download produced empty file: {dest}')
            n_ok += 1
            logger.info('Wrote %s (%.1f MB)', dest, dest.stat().st_size / 1e6)
        except Exception as exc:
            n_fail += 1
            logger.error('Failed %s: %s', file_name, exc)
            if tmp.is_file():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    logger.info(
        'Euclid download done: ok=%d skip=%d failed=%d',
        n_ok,
        n_skip,
        n_fail,
    )
    # Count unique observation_ids as "observations" for MastDownloadResult.
    obs_ids = set()
    if 'observation_id' in table.colnames:
        obs_ids = {str(x) for x in table['observation_id']}
    return MastDownloadResult(
        n_observations=len(obs_ids) if obs_ids else n_ok,
        n_failed=n_fail,
    )


def query_esa_euclid(
    coord: SkyCoord,
    outdir: str | Path,
    radius: Quantity,
    *,
    instruments: Sequence[str] | None = None,
    allowed_filters: Optional[Sequence[str]] = None,
    dry_run: bool = False,
    table_name: str = 'dr1.calibrated_frame',
    schema: str = 'dr1',
) -> MastDownloadResult:
    """
    Query ESA Euclid TAP and download calibrated VIS/NISP imaging.

    Parameters
    ----------
    coord
        Target ICRS coordinates.
    outdir
        Download tree root (typically ``<base-dir>/download``).
    radius
        Cone radius (Quantity).
    instruments
        ``VIS`` / ``NISP`` / ``EUCLID``. ``None`` downloads both.
    allowed_filters
        Optional filter whitelist.
    dry_run
        List matching products without downloading.
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    tab = query_euclid_calibrated_frames(
        coord, radius, table_name=table_name, schema=schema
    )
    logger.info('Euclid cone returned %d calibrated_frame row(s)', len(tab))
    tab = filter_calibrated_frame_table(
        tab,
        instruments=instruments,
        allowed_filters=allowed_filters,
    )
    logger.info('After product/filter gate: %d row(s)', len(tab))
    if len(tab) == 0:
        return MastDownloadResult(0)
    meta = out / 'Euclid' / 'inventory_calibrated_frame.csv'
    meta.parent.mkdir(parents=True, exist_ok=True)
    try:
        tab.write(meta, format='ascii.csv', overwrite=True)
        logger.info('Wrote inventory %s', meta)
    except Exception as exc:
        logger.warning('Could not write inventory CSV: %s', exc)
    return download_euclid_products(
        tab, out, dry_run=dry_run, schema=schema
    )
