"""MAST download of Roman WFI calibrated imaging."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.units import Quantity

from st123.datamodels.roman.wfi import RomanWFIDataModel
from st123.stages.download.download import MastDownloadResult
from st123.stages.download.mast import (
    _combine_masks,
    _mast_call_with_retries,
    normalize_filter_name,
    observation_download_subdir,
    prepare_mast_auth,
    query_region,
)
from st123.utils.logging import capture_output

logger = logging.getLogger(__name__)

__all__ = [
    'filter_roman_observations',
    'filter_roman_products',
    'is_roman_cal_filename',
    'query_mast_roman',
]

_SPEC = frozenset(RomanWFIDataModel.SPECTROSCOPIC_ELEMENTS)


def is_roman_cal_filename(name: object) -> bool:
    """True for a WFI level-2 calibrated image (``*_cal.asdf`` / ``*_cal.fits``)."""
    low = Path(str(name or '')).name.lower()
    if low.endswith('.fits.gz'):
        low = low[: -len('.gz')]
    if not (low.endswith('_cal.asdf') or low.endswith('_cal.fits')):
        return False
    if any(tok in low for tok in ('_g150', '_p127', 'grism', 'prism', '_i2d')):
        return False
    token = RomanWFIDataModel.filter_from_filename(low)
    if token and token.upper() in _SPEC:
        return False
    if token and token.upper() not in RomanWFIDataModel.FILTERS:
        return False
    return True


def _imaging_filter(value: object) -> bool:
    text = str(value or '').split(';')[0].strip().upper()
    if not text or text in {'DETECTION', 'UNKNOWN'}:
        return True
    if text in _SPEC or text.startswith(('G150', 'P127', 'GRISM', 'PRISM')):
        return False
    token = RomanWFIDataModel.filter_from_filename(f'_{text.lower()}_')
    if token and token.upper() not in RomanWFIDataModel.FILTERS:
        return False
    return True


def filter_roman_observations(
    obs_table: Table,
    *,
    allowed_filters: list[str] | None = None,
    public_only: bool = True,
) -> Table:
    """Keep public Roman WFI imaging rows from a MAST observation table."""
    if obs_table is None or len(obs_table) == 0:
        return obs_table
    masks: list[list[bool]] = []
    if 'obs_collection' in obs_table.colnames or 'instrument_name' in obs_table.colnames:
        keep_mission = []
        for row in obs_table:
            coll = str(row['obs_collection'] if 'obs_collection' in obs_table.colnames else '')
            inst = str(row['instrument_name'] if 'instrument_name' in obs_table.colnames else '')
            blob = f'{coll} {inst}'.upper()
            keep_mission.append('ROMAN' in blob or 'WFI' in blob or blob.strip() == 'RST')
        masks.append(keep_mission)
    if 'dataproduct_type' in obs_table.colnames:
        masks.append(
            [str(t).upper() in {'IMAGE', 'CUBE'} for t in obs_table['dataproduct_type']]
        )
    if 'intentType' in obs_table.colnames:
        masks.append(
            [str(i).upper() != 'CALIBRATION' for i in obs_table['intentType']]
        )
    if 'filters' in obs_table.colnames:
        masks.append([_imaging_filter(f) for f in obs_table['filters']])
        if allowed_filters:
            wanted = {normalize_filter_name(f) for f in allowed_filters}
            masks.append(
                [normalize_filter_name(f) in wanted for f in obs_table['filters']]
            )
    if public_only and 'dataRights' in obs_table.colnames:
        masks.append(
            [str(r).upper() == 'PUBLIC' for r in obs_table['dataRights']]
        )
    if not masks:
        return obs_table
    out = obs_table[_combine_masks(masks)]
    if 't_min' in out.colnames:
        out.sort('t_min')
    return out


def filter_roman_products(
    product_list: Table,
    *,
    allowed_filters: list[str] | None = None,
) -> Table:
    """Keep calibrated WFI science files from a MAST product list."""
    if product_list is None or len(product_list) == 0:
        return product_list
    names = product_list['productFilename']
    keep = []
    wanted = None
    if allowed_filters:
        wanted = {normalize_filter_name(f) for f in allowed_filters}
    science = None
    if 'productType' in product_list.colnames:
        science = [str(p).upper() == 'SCIENCE' for p in product_list['productType']]
    for i, name in enumerate(names):
        if science is not None and not science[i]:
            keep.append(False)
            continue
        if not is_roman_cal_filename(name):
            keep.append(False)
            continue
        if wanted is not None:
            token = RomanWFIDataModel.filter_from_filename(str(name)) or ''
            if normalize_filter_name(token) not in wanted:
                keep.append(False)
                continue
        keep.append(True)
    return product_list[keep]


def _flatten_roman_dir(download_dir: str) -> None:
    """Move nested ``*.fits`` / ``*.asdf`` up, then drop the MAST staging tree."""
    root = os.path.abspath(download_dir)
    if not os.path.isdir(root):
        return
    for dirpath, _dirs, filenames in os.walk(root):
        for name in filenames:
            low = name.lower()
            if not (low.endswith('.fits') or low.endswith('.asdf') or low.endswith('.fits.gz')):
                continue
            src = os.path.join(dirpath, name)
            if os.path.dirname(src) == root:
                continue
            dest = os.path.join(root, name)
            if os.path.exists(dest):
                try:
                    os.remove(src)
                except OSError:
                    pass
                continue
            os.rename(src, dest)
    mast_tree = os.path.join(root, 'mastDownload')
    if os.path.isdir(mast_tree):
        shutil.rmtree(mast_tree, ignore_errors=True)


def query_mast_roman(
    coord: SkyCoord,
    outdir: str | os.PathLike,
    radius: Quantity,
    token: str | None = None,
    instruments: list[str] | None = None,
    *,
    layout: str = 'telescope/instrument/filter/obsid',
    dry_run: bool = False,
    allowed_filters: list[str] | None = None,
) -> MastDownloadResult:
    """
    Cone-search MAST and download Roman WFI ``*_cal`` imaging.

    ``radius`` is an angular quantity (the download CLI passes arcminutes).
    Products land under ``<outdir>/Roman/WFI/<filter>/<obsid>/``.
    """
    del instruments  # WFI is the only Roman imager
    outdir_s = str(outdir)
    os.makedirs(outdir_s, exist_ok=True)
    if prepare_mast_auth(token):
        public_only = False
    else:
        public_only = True
    logger.info(
        'Querying MAST Roman imaging within %s of %s',
        radius,
        coord.to_string('decimal'),
    )
    with capture_output():
        obs_table = query_region(coord, radius)
    obs_table = filter_roman_observations(
        obs_table,
        allowed_filters=allowed_filters,
        public_only=public_only,
    )
    n_obs = 0 if obs_table is None else len(obs_table)
    if n_obs == 0:
        logger.error(
            'No public Roman WFI imaging within %s of %s',
            radius,
            coord.to_string('decimal'),
        )
        return MastDownloadResult(n_observations=0)

    from astroquery.mast import Observations

    n_downloaded = 0
    n_failed = 0
    for i, obs in enumerate(obs_table, start=1):
        filt = obs['filters'] if 'filters' in obs_table.colnames else 'UNKNOWN'
        obsid = obs['obsid'] if 'obsid' in obs_table.colnames else i
        subdir = observation_download_subdir(
            str(filt),
            obsid,
            layout=layout,
            telescope='Roman',
            instrument='WFI',
        )
        download_dir = os.path.join(outdir_s, subdir)

        def _get_products(row=obs):
            with capture_output():
                return Observations.get_product_list(row)

        raw_products, exc = _mast_call_with_retries(
            f'roman get_product_list(obsid={obsid})',
            _get_products,
        )
        if exc is not None or raw_products is None:
            logger.warning('No product list for obsid=%s: %s', obsid, exc)
            n_failed += 1
            continue
        product_list = filter_roman_products(
            raw_products, allowed_filters=allowed_filters
        )
        if product_list is None or len(product_list) == 0:
            logger.info('[%d/%d] %s: no _cal imaging products', i, n_obs, subdir)
            continue
        os.makedirs(download_dir, exist_ok=True)
        logger.info(
            '[%d/%d] %s: %s %d product(s)',
            i,
            n_obs,
            subdir,
            'listing' if dry_run else 'downloading',
            len(product_list),
        )
        for row in product_list:
            logger.info('    %s', row['productFilename'])
        if dry_run:
            n_downloaded += 1
            continue

        def _download(products=product_list, dest=download_dir):
            with capture_output():
                return Observations.download_products(products, download_dir=dest)

        _result, dl_exc = _mast_call_with_retries(
            f'roman download_products(obsid={obsid})',
            _download,
        )
        if dl_exc is not None:
            logger.warning('Download failed for obsid=%s: %s', obsid, dl_exc)
            n_failed += 1
            continue
        _flatten_roman_dir(download_dir)
        n_downloaded += 1
    logger.info(
        'Roman download finished: %d/%d observation(s), %d failed',
        n_downloaded,
        n_obs,
        n_failed,
    )
    return MastDownloadResult(
        n_observations=n_downloaded,
        n_failed=n_failed,
    )
