"""Sanity checks on a DOLPHOT catalog's point-source magnitudes."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ['check_dolphot_point_sources']

_MAG_LINE = re.compile(
    r'^\s*(\d+)\.\s+.*[Mm]agnitude',
)
_SNR_LINE = re.compile(r'^\s*(\d+)\.\s+Signal-to-noise\s*$', re.IGNORECASE)
_TYPE_LINE = re.compile(r'^\s*(\d+)\.\s+Object type\b', re.IGNORECASE)


def _column_indexes(columns_path: Path) -> tuple[int, int, list[int]]:
    """Return 0-based ``(snr, objtype, magnitude_columns)`` from a ``.columns`` file."""
    snr = 5
    objtype = 10
    seen_type = False
    mags: list[int] = []
    for line in columns_path.read_text(errors='replace').splitlines():
        m_snr = _SNR_LINE.match(line.strip())
        if m_snr and line.strip().lower().endswith('signal-to-noise'):
            snr = int(m_snr.group(1)) - 1
        m_type = _TYPE_LINE.match(line)
        if m_type and not seen_type:
            objtype = int(m_type.group(1)) - 1
            seen_type = True
        m_mag = _MAG_LINE.match(line)
        if not m_mag:
            continue
        low = line.lower()
        if 'uncertainty' in low or 'transformed' in low:
            continue
        mags.append(int(m_mag.group(1)) - 1)
    return snr, objtype, mags


def check_dolphot_point_sources(
    phot: str | Path,
    *,
    min_stars: int = 10,
    snr_min: float = 5.0,
    mag_range: tuple[float, float] = (12.0, 30.0),
) -> dict[str, Any]:
    """
    Decide whether point-source magnitudes in a DOLPHOT catalog look physical.

    Stars are ``object type`` 1 or 2 with global signal-to-noise at least
    ``snr_min``. Magnitudes come from the ``.columns`` file (instrumental
    or VEGAMAG columns, not uncertainties and not the unsupported transformed
    magnitude, which DOLPHOT leaves at 99.999).

    A catalog passes when at least ``min_stars`` such measurements fall
    inside ``mag_range`` and their median is inside that range. Values
    ``>= 90`` (DOLPHOT's missing-photometry sentinel) are ignored.
    """
    path = Path(phot)
    report: dict[str, Any] = {
        'phot': str(path),
        'ok': False,
        'n_star': 0,
        'n_mag': 0,
        'median_mag': None,
        'mag_min': None,
        'mag_max': None,
        'reason': '',
    }
    if not path.is_file():
        report['reason'] = 'phot file missing'
        return report
    columns = path.with_suffix(path.suffix + '.columns')
    if not columns.is_file():
        # dolphot writes <stem>.columns next to <stem> when the product is
        # named hst_0_0.phot -> hst_0_0.phot.columns. with_suffix replaces
        # only the last suffix, so .phot becomes .columns. Handle both.
        alt = Path(str(path) + '.columns')
        columns = alt if alt.is_file() else path.with_suffix('.columns')
    if not columns.is_file():
        report['reason'] = f'columns file missing ({columns.name})'
        return report
    snr_i, type_i, mag_cols = _column_indexes(columns)
    if not mag_cols:
        report['reason'] = 'no magnitude columns in columns file'
        return report
    try:
        data = np.loadtxt(path)
    except Exception as exc:
        report['reason'] = f'cannot read phot: {exc}'
        return report
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] <= max([snr_i, type_i, *mag_cols]):
        report['reason'] = f'phot has {data.shape[1]} columns, expected more'
        return report
    star = np.isin(data[:, type_i], (1, 2)) & (data[:, snr_i] >= snr_min)
    report['n_star'] = int(np.count_nonzero(star))
    if report['n_star'] == 0:
        report['reason'] = f'no type 1/2 sources with SNR>={snr_min:g}'
        return report
    mags = data[np.ix_(star, mag_cols)].ravel()
    mags = mags[np.isfinite(mags) & (mags < 90)]
    report['n_mag'] = int(mags.size)
    if mags.size == 0:
        report['reason'] = 'all point-source magnitudes are the 99.999 sentinel'
        return report
    med = float(np.median(mags))
    report['median_mag'] = med
    report['mag_min'] = float(np.min(mags))
    report['mag_max'] = float(np.max(mags))
    lo, hi = mag_range
    if mags.size < min_stars:
        report['reason'] = (
            f'only {mags.size} finite magnitudes (need {min_stars})'
        )
        return report
    if not (lo <= med <= hi):
        report['reason'] = (
            f'median magnitude {med:.2f} is outside {lo:.1f}..{hi:.1f}'
        )
        return report
    report['ok'] = True
    report['reason'] = (
        f'{mags.size} point-source magnitudes, median {med:.2f}'
    )
    logger.info('Catalog %s: %s', path.name, report['reason'])
    return report
