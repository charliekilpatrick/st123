"""Shared helpers: coordinates, FITS bookkeeping, visits, and cross-matching."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shapely
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Column, Table

from st123.datamodels import HSTDataModel, InstrumentDataModel

logger = logging.getLogger(__name__)


def is_number(num: Any) -> bool:
    """
    Return whether ``num`` can be converted to a float.

    Parameters
    ----------
    num : object
        Value to test.

    Returns
    -------
    bool
        True when ``float(num)`` succeeds.
    """
    try:
        float(num)
    except (TypeError, ValueError):
        return False
    return True


# Quotes that bash does not strip (Unicode curly/smart quotes) and ASCII
# quotes sometimes left inside exported shell values (issue #3).
_COORD_QUOTE_CHARS = (
    '"',
    "'",
    '\u201c',  # "
    '\u201d',  # "
    '\u2018',  # '
    '\u2019',  # '
    '\u00ab',  # <<
    '\u00bb',  # >>
)


def _normalize_coord_token(value: str | float) -> str | float:
    """Strip surrounding whitespace/quotes from a coordinate token."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    # Peel matching or mixed quote wrappers; also drop stray leading/trailing
    # curly quotes that shell exports leave inside the value.
    while text and text[0] in _COORD_QUOTE_CHARS:
        text = text[1:].lstrip()
    while text and text[-1] in _COORD_QUOTE_CHARS:
        text = text[:-1].rstrip()
    return text.strip()


def parse_coord(ra: str | float, dec: str | float) -> SkyCoord | None:
    """
    Parse RA/Dec into an ICRS :class:`~astropy.coordinates.SkyCoord`.

    Accepts decimal degrees or sexagesimal strings (``':'`` in both values).
    Surrounding ASCII or curly/smart quotes are stripped so shell exports like
    ``export RA="09:53:42.00"`` (Unicode quotes) still parse.

    Parameters
    ----------
    ra : str or float
        Right ascension.
    dec : str or float
        Declination.

    Returns
    -------
    SkyCoord or None
        Parsed coordinate, or ``None`` when parsing fails.
    """
    ra = _normalize_coord_token(ra)
    dec = _normalize_coord_token(dec)

    if (not (is_number(ra) and is_number(dec)) and
            (':' not in str(ra) and ':' not in str(dec))):
        logger.error('cannot interpret: %s %s', ra, dec)
        return None

    if ':' in str(ra) and ':' in str(dec):
        unit = (u.hourangle, u.deg)
    else:
        unit = (u.deg, u.deg)

    try:
        return SkyCoord(ra, dec, frame='icrs', unit=unit)
    except ValueError:
        logger.error('Cannot parse coordinates: %s %s', ra, dec)
        return None


def get_filter(image) -> str:
    """
    Read the filter name from a science datamodel.

    Parameters
    ----------
    image
        :class:`~st123.datamodels.instrument.InstrumentDataModel` or FITS path.

    Returns
    -------
    str
        Lowercase science bandpass. NIRCam dual-filter visits use the
        pupil-wheel filter (``F405N``, ``F164N``, ...) rather than the
        blocking ``FILTER`` keyword (``F444W``, ``F150W2``). Otherwise
        ``FILTNAM1`` / ``FILTER`` / ``FILTER1``+``FILTER2``, with
        ``PHOTMODE`` as a last resort for stripped JHAT products.
    """
    from st123.datamodels.instrument import as_datamodel

    return as_datamodel(image).filter_name


def get_module(image) -> str:
    """
    Read the JWST module identifier from a science datamodel.

    NIRCam exposures use ``MODULE`` (``A`` / ``B``) or the letter embedded in
    ``DETECTOR`` (``NRCB1`` -> ``b``). MIRI has no module keyword and is
    returned as ``miri``.

    Parameters
    ----------
    image
        Datamodel or FITS path.

    Returns
    -------
    str
        Lowercase module identifier (``a``, ``b``, ``miri``, ...).
    """
    from st123.datamodels.instrument import as_datamodel

    return as_datamodel(image).module_name


def get_instrument(image) -> str:
    """
    Read the instrument name from a science datamodel.

    Parameters
    ----------
    image
        Datamodel or FITS path.

    Returns
    -------
    str
        Lowercase ``INSTRUME`` value (or ``PHOTMODE`` / ``APERTURE`` fallback).
    """
    from st123.datamodels.instrument import as_datamodel

    return as_datamodel(image).instrument_name


def get_chip(image) -> int | str:
    """
    Return the detector chip identifier from a science datamodel.

    For multi-extension HST images, ambiguous cases default to chip ``1``.
    JWST products typically expose ``DETECTOR`` instead of ``CCDCHIP``.

    Parameters
    ----------
    image
        Datamodel or FITS path.

    Returns
    -------
    int or str
        Chip number or detector name; ``1`` when no chip keyword is found.
    """
    from st123.datamodels.instrument import as_datamodel

    return as_datamodel(image).chip


def get_detector_chip(filename) -> str | None:
    """
    Get the detector chip token from a file name.

    Parameters
    ----------
    filename
        Datamodel, file name, or path.

    Returns
    -------
    str or None
        Detector chip (e.g. ``nrcb1``, ``nrcblong``, ``mirimage``), or ``None``.
    """
    from st123.datamodels.instrument import InstrumentDataModel, _filename_chip

    if isinstance(filename, InstrumentDataModel):
        return filename.filename_chip
    return _filename_chip(filename)


# Full-frame MIRI imager SCI size (ny, nx). Subarrays / cutouts are unsupported
# by ``mirimask`` and by the alignment->DOLPHOT path.
MIRI_FULL_FRAME_SCI_SHAPE = (1024, 1032)


def is_full_frame_miri(image) -> bool:
    """
    Return whether a science datamodel is a full-frame MIRI imager product.

    Accepts SCI arrays of shape ``(1024, 1032)`` or ``(1, 1024, 1032)``.
    Explicit non-``FULL`` ``SUBARRAY`` header values are rejected even when
    dimensions are ambiguous. Non-MIRI files return ``False``.

    Parameters
    ----------
    image
        Datamodel or FITS path.

    Returns
    -------
    bool
        ``True`` when the file is usable as a full-frame MIRI imager frame.
    """
    from st123.datamodels.instrument import as_datamodel
    from st123.datamodels.jwst.miri import MIRIDataModel

    try:
        model = as_datamodel(image)
    except Exception:
        return False
    if not isinstance(model, MIRIDataModel):
        return False
    try:
        return bool(model.is_full_frame())
    except Exception:
        return False


def is_mirimask_compatible(image) -> bool:
    """Alias for :func:`is_full_frame_miri` (DOLPHOT ``mirimask`` requirement)."""
    return is_full_frame_miri(image)


# m_AB = -2.5 log10(F_nu / Jy) + AB_ZEROPOINT_JY
AB_ZEROPOINT_JY = 8.90


def ab_zeropoint_from_photflam(photflam: float, photplam: float) -> float:
    """
    AB magnitude zeropoint from ``PHOTFLAM`` and ``PHOTPLAM``.

    STScI imaging convention:
    ``ZP_AB = -2.5 log10(PHOTFLAM) - 5 log10(PHOTPLAM) - 2.408``, so
    ``m_AB = -2.5 log10(count_rate) + ZP_AB`` with ``count_rate`` in the
    same DN/s or e-/s units as ``PHOTFLAM``.
    """
    import numpy as np

    pf = float(photflam)
    pp = float(photplam)
    if not np.isfinite(pf) or not np.isfinite(pp) or pf <= 0.0 or pp <= 0.0:
        raise ValueError('PHOTFLAM and PHOTPLAM must be finite and positive')
    return float(-2.5 * np.log10(pf) - 5.0 * np.log10(pp) - 2.408)


def ab_zeropoint_from_photmjsr(photmjsr: float, pixarea: float) -> float:
    """
    AB magnitude zeropoint from Roman ``PHOTMJSR`` and ``PIXAREA``.

    ``PHOTMJSR`` is MJy/sr per DN/s and ``PIXAREA`` is sr/pixel, so
    ``DN/s * PHOTMJSR * PIXAREA * 1e6`` is Jy. Then
    ``ZP_AB = -2.5 log10(PHOTMJSR * PIXAREA * 1e6) + 8.90`` and
    ``m_AB = -2.5 log10(DN/s) + ZP_AB``. This is the Roman counterpart of
    :func:`ab_zeropoint_from_photflam`. DOLPHOT stores the magnitude form
    of the same product as ``DOL_C2JY``, and ``ZP_AB = DOL_C2JY + 8.90``.
    """
    import numpy as np

    pm = float(photmjsr)
    pa = float(pixarea)
    if not np.isfinite(pm) or not np.isfinite(pa) or pm <= 0.0 or pa <= 0.0:
        raise ValueError('PHOTMJSR and PIXAREA must be finite and positive')
    cps_to_jy = pm * pa * 1.0e6
    if not np.isfinite(cps_to_jy) or cps_to_jy <= 0.0:
        raise ValueError('PHOTMJSR * PIXAREA is not a positive Jy per DN/s')
    return float(-2.5 * np.log10(cps_to_jy) + AB_ZEROPOINT_JY)


def ab_zeropoint_from_dol_c2jy(dol_c2jy: float) -> float:
    """
    AB magnitude zeropoint from DOLPHOT ``DOL_C2JY``.

    ``DOL_C2JY = -2.5 log10(PHOTMJSR * PIXAREA * 1e6)``, so
    ``ZP_AB = DOL_C2JY + 8.90``.
    """
    import numpy as np

    val = float(dol_c2jy)
    if not np.isfinite(val):
        raise ValueError('DOL_C2JY must be finite')
    return float(val + AB_ZEROPOINT_JY)


def get_zpt(
    image,
    ccdchip: int | str = 1,
    zptype: str = 'abmag',
) -> float | None:
    """
    Photometric zero point from the science-frame header.

    HST and JWST use ``PHOTFLAM`` / ``PHOTPLAM``. Roman uses ``PHOTMJSR`` /
    ``PIXAREA`` (or ``DOL_C2JY`` when that product is already stored).

    Parameters
    ----------
    image
        Datamodel or FITS path.
    ccdchip : int or str, optional
        CCD chip or detector name when multiple science HDUs are present.
    zptype : str, optional
        ``'abmag'`` for AB magnitude or ``'st'`` for ST magnitude.
        Roman frames only define an AB zeropoint.

    Returns
    -------
    float or None
        Zero point in magnitudes, or ``None`` when header keywords are missing.
    """
    from st123.datamodels.instrument import as_datamodel

    return as_datamodel(image).zeropoint(chip=ccdchip, zptype=zptype)


def organize_visit_tables(obstable: Table, byvisit: bool = False) -> list[Table]:
    """
    Split an observation table into per-visit subtables.

    Parameters
    ----------
    obstable : astropy.table.Table
        Table with a ``visit`` column.
    byvisit : bool, optional
        If True, return one table per unique visit; otherwise return a
        single-element list containing ``obstable``.

    Returns
    -------
    list of astropy.table.Table
        Visit-grouped subtables.
    """
    if not byvisit:
        return [obstable]
    return [
        obstable[obstable['visit'] == visit]
        for visit in sorted(set(obstable['visit'].data))
    ]


def organize_reduction_tables(
    obstable: Table,
    byvisit: bool = False,
    bymodule: bool = False,
) -> list[list[Table]]:
    """
    Group an observation table by module and optionally by visit.

    Parameters
    ----------
    obstable : astropy.table.Table
        Table with ``module`` and ``visit`` columns.
    byvisit : bool, optional
        Split each module group by visit (passed to
        :func:`organize_visit_tables`).
    bymodule : bool, optional
        If True, split by unique ``module`` values before visit grouping.

    Returns
    -------
    list of list of astropy.table.Table
        Nested lists of subtables (one outer entry per module when
        ``bymodule`` is True, otherwise a single outer entry).
    """
    if not bymodule:
        return [organize_visit_tables(obstable, byvisit=byvisit)]
    return [
        organize_visit_tables(obstable[obstable['module'] == mod], byvisit=byvisit)
        for mod in sorted(set(obstable['module'].data))
    ]


def pick_deepest_images(
    images: list[str | Path],
    reffilter: str | None = None,
    avoid_wfpc2: bool = False,
    refinst: str | None = None,
) -> list[str]:
    """
    Select reference images with the deepest total exposure.

    Chooses instrument/filter combinations preferring common wide filters,
    then suffix types (``lp``, ``w``, ``x``, ``m``, ``n``).

    Parameters
    ----------
    images : list of datamodel or path-like
        Science products to consider.
    reffilter : str or None, optional
        Force a specific filter (must appear in
        :meth:`InstrumentDataModel.all_filters`).
    avoid_wfpc2 : bool, optional
        Exclude WFPC2 instrument/filter pairs when alternatives exist.
    refinst : str or None, optional
        Restrict candidates to this instrument substring.

    Returns
    -------
    list of str
        Paths of images in the best instrument/filter group.
    """
    from st123.datamodels.instrument import as_datamodel, path_of

    known = InstrumentDataModel.all_filters()
    best_filters = list(HSTDataModel.BEST_REFERENCE_FILTERS)
    if reffilter and reffilter.upper() in known:
        best_filters = [reffilter.lower()]
    best_types = list(InstrumentDataModel.BEST_FILTER_TYPES)

    models = [as_datamodel(im) for im in images]
    filts = [m.filter_name for m in models]
    insts = [
        m.instrument_name.replace('_full', '').replace('_sub', '')
        for m in models
    ]

    if refinst:
        mask = [refinst.lower() in i for i in insts]
        if any(mask):
            filts = list(np.array(filts)[mask])
            insts = list(np.array(insts)[mask])

    unique_filter_inst = list({
        f'{filt}_{inst}' for filt, inst in zip(filts, insts)
    })

    # Prefer not to build a reference from ACS/HRC when other options exist.
    if any('hrc' not in val for val in unique_filter_inst):
        unique_filter_inst = [val for val in unique_filter_inst if 'hrc' not in val]

    if avoid_wfpc2 and any('wfpc2' not in val for val in unique_filter_inst):
        unique_filter_inst = [
            val for val in unique_filter_inst if 'wfpc2' not in val
        ]

    total_exposure = []
    for val in unique_filter_inst:
        exposure = 0.0
        for model in models:
            filt = model.filter_name
            inst = model.instrument_name.split('_')[0]
            if filt in val and inst in val:
                exp = model.exptime
                if exp is None:
                    raise KeyError(f'No exposure time in {path_of(model)}')
                exposure += float(exp)
        total_exposure.append(exposure)

    best_filt_inst = ''
    best_exposure = 0.0

    for filt in best_filters:
        for v in (s for s in unique_filter_inst if filt in s):
            exposure = total_exposure[unique_filter_inst.index(v)]
            if exposure > best_exposure:
                best_filt_inst = v
                best_exposure = exposure

    if not best_filt_inst:
        for filt_type in best_types:
            for v in (s for s in unique_filter_inst if filt_type in s):
                exposure = total_exposure[unique_filter_inst.index(v)]
                if exposure > best_exposure:
                    best_filt_inst = v
                    best_exposure = exposure

    reference_images = []
    for im, model in zip(images, models):
        filt = model.filter_name
        inst = model.instrument_name.replace('_full', '').replace('_sub', '')
        if f'{filt}_{inst}' == best_filt_inst:
            reference_images.append(im)
    return reference_images


def get_sky_pgons(table: Table) -> np.ndarray:
    """
    Sky footprint of every image in a table.

    Each polygon is the union of that file's readout chips
    (:meth:`InstrumentDataModel.readout_chips`): all WFPC2 or ACS/WFC
    chips, a WFC3/UVIS subarray window, or each Euclid detector. The
    overlap used to assign groups comes from these footprints.

    Parameters
    ----------
    table : astropy.table.Table
        Table with an ``image`` column of datamodels or FITS paths.

    Returns
    -------
    numpy.ndarray
        Object-dtype array of Shapely polygons (one per row).
    """
    from st123.datamodels.instrument import as_datamodel

    pgons = []
    for im in table['image']:
        pgons.append(as_datamodel(im).sky_polygon())
    return np.array(pgons, dtype=object)


# An image joins a group only when the shared area is at least this
# fraction of BOTH footprints. A hairline touch (the old
# ``intersection > 0`` rule) is not enough. sn2017bzb ACS and the
# off-galaxy WFC3 visit share ~1% and stay apart. Dividing by the
# smaller area alone would join WFPC2 to ACS: the corner is 16% of the
# WFPC2 frame and only 7% of the ACS frame.
GROUP_MIN_OVERLAP = 0.10
# Nested / nearly-nested footprints merge even when mutual overlap is low
# (small pointing fully inside a large mosaic). Glancing corners stay split.
GROUP_CONTAINMENT_OVERLAP = 0.50


def _footprint_areas(poly_a, poly_b) -> tuple[float, float, float] | None:
    if poly_a is None or poly_b is None:
        return None
    try:
        if poly_a.is_empty or poly_b.is_empty:
            return None
        area_a = float(poly_a.area)
        area_b = float(poly_b.area)
        inter = float(poly_a.intersection(poly_b).area)
    except Exception:
        return None
    if area_a <= 0.0 or area_b <= 0.0:
        return None
    return area_a, area_b, inter


def footprint_overlap_fraction(poly_a, poly_b) -> float:
    """Overlap area divided by the smaller polygon area (0 when either is empty)."""
    areas = _footprint_areas(poly_a, poly_b)
    if areas is None:
        return 0.0
    area_a, area_b, inter = areas
    return inter / min(area_a, area_b)


def footprint_mutual_overlap_fraction(poly_a, poly_b) -> float:
    """Smaller of the two directed overlap fractions (0 when either is empty)."""
    areas = _footprint_areas(poly_a, poly_b)
    if areas is None:
        return 0.0
    area_a, area_b, inter = areas
    return min(inter / area_a, inter / area_b)


def footprints_should_merge(
    poly_a,
    poly_b,
    *,
    min_overlap: float = GROUP_MIN_OVERLAP,
    containment: float = GROUP_CONTAINMENT_OVERLAP,
) -> float:
    """
    Score for merging two footprints, or ``-1`` when they should stay split.

    Merge when mutual overlap is at least *min_overlap* (both unions share
    that fraction), or when the smaller footprint is at least *containment*
    covered by the larger (nested pointings inside a wide mosaic).
    """
    areas = _footprint_areas(poly_a, poly_b)
    if areas is None:
        return -1.0
    area_a, area_b, inter = areas
    mutual = min(inter / area_a, inter / area_b)
    if mutual + 1.0e-12 >= float(min_overlap):
        return float(mutual)
    contained = inter / min(area_a, area_b)
    if contained + 1.0e-12 >= float(containment):
        return float(contained)
    return -1.0


def assign_footprint_groups(
    pgons,
    min_overlap: float = GROUP_MIN_OVERLAP,
    containment: float = GROUP_CONTAINMENT_OVERLAP,
) -> list[int]:
    """
    Connected groups from sky polygons.

    Two clusters merge when the shared area is at least *min_overlap* of
    each footprint union, or when the smaller union is at least
    *containment* inside the larger (nested fields). A frame that misses
    the seed still joins when an intermediate frame clears the cut with both.
    """
    n = len(pgons)
    if n == 0:
        return []
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    while True:
        roots = sorted({find(i) for i in range(n)})
        if len(roots) < 2:
            break
        unions = {}
        for root in roots:
            members = [pgons[i] for i in range(n) if find(i) == root]
            unions[root] = shapely.unary_union(members)
        best_frac = -1.0
        best_pair: tuple[int, int] | None = None
        for ia, root_a in enumerate(roots):
            for root_b in roots[ia + 1 :]:
                frac = footprints_should_merge(
                    unions[root_a],
                    unions[root_b],
                    min_overlap=min_overlap,
                    containment=containment,
                )
                if frac < 0.0:
                    continue
                if frac > best_frac:
                    best_frac = frac
                    best_pair = (root_a, root_b)
        if best_pair is None:
            break
        parent[find(best_pair[1])] = find(best_pair[0])

    mapping: dict[int, int] = {}
    groups: list[int] = []
    for i in range(n):
        root = find(i)
        if root not in mapping:
            mapping[root] = len(mapping)
        groups.append(mapping[root])
    return groups


def edit_visits_groups(table: Table) -> Table:
    """
    Renumber visits and assign spatial ``group`` IDs from footprint overlap.

    Groups merge when mutual overlap clears :data:`GROUP_MIN_OVERLAP`, or
    when a smaller footprint is nested
    (:data:`GROUP_CONTAINMENT_OVERLAP`). Visits whose frames
    land in more than one group are collapsed to the minimum group index.

    Parameters
    ----------
    table : astropy.table.Table
        Observation table with ``visit`` and ``image`` columns.

    Returns
    -------
    astropy.table.Table
        Copy of ``table`` with reindexed ``visit`` and new ``group`` column.
    """
    unique_visits = np.unique(table['visit'])
    visit_mapping = {old: new for new, old in enumerate(unique_visits)}
    table['visit'] = [visit_mapping[v] for v in table['visit']]

    table.add_column(Column(name='group', data=[None] * len(table)))
    pgons = get_sky_pgons(table)
    table['group'] = assign_footprint_groups(pgons, min_overlap=GROUP_MIN_OVERLAP)

    for visit in np.unique(table['visit']):
        groups = np.unique(table[table['visit'] == visit]['group'])
        if len(groups) > 1:
            table['group'][table['visit'] == visit] = min(groups)

    unique_groups = np.unique(table['group'])
    group_mapping = {old: new for new, old in enumerate(unique_groups)}
    table['group'] = [group_mapping[g] for g in table['group']]
    table.sort(['visit'])
    return table


def input_list(input_images: list) -> Table:
    """
    Build an observation metadata table from existing science datamodels.

    Reads exposure time, datetime, filter, instrument, module, chip, zero
    point, visit, and pupil from each datamodel, then assigns visits/groups
    via :func:`edit_visits_groups`.

    Parameters
    ----------
    input_images : list of datamodel or path-like
        Science products; missing files are skipped.

    Returns
    -------
    astropy.table.Table
        Sorted observation table with columns ``image``, ``exptime``,
        ``datetime``, ``filter``, ``instrument``, ``module``, ``zeropoint``,
        ``chip``, ``imagenumber``, ``visit``, and ``pupil``.

    Raises
    ------
    ValueError
        When no input paths exist on disk.
    """
    from st123.datamodels.instrument import as_datamodel, path_of

    models = []
    for image in input_images:
        model = as_datamodel(image)
        if model.path.exists():
            models.append(model)
    if not models:
        raise ValueError(
            'No existing input images found. Check --base-dir points at the '
            'dataset root (.../<object>) or reduction workdir containing jhat/.'
        )

    img = [str(path_of(m)) for m in models]
    exp = [m.exptime if m.exptime is not None else 0.0 for m in models]
    dat = [m.obs_datetime for m in models]
    fil = [m.filter_name for m in models]
    ins = [m.instrument_name for m in models]
    module = [m.module_name for m in models]
    chip = [m.chip for m in models]
    zpt = [m.zeropoint(chip=c, zptype='abmag') for m, c in zip(models, chip)]
    visit = [m.visit_id for m in models]
    pupil = [m.pupil for m in models]
    image_number = [0] * len(models)

    obstable = Table(
        [img, exp, dat, fil, ins, module, zpt, chip, image_number, visit, pupil],
        names=[
            'image', 'exptime', 'datetime', 'filter', 'instrument', 'module',
            'zeropoint', 'chip', 'imagenumber', 'visit', 'pupil',
        ],
    )
    obstable.sort('datetime')
    return edit_visits_groups(obstable)


def create_filter_table(tables: Table, filters: list[str]) -> dict[str, Table]:
    """
    Create a dictionary of (filter, table) pairs for the full observation set.

    Parameters
    ----------
    tables : astropy.table.Table
        Observation table with a ``filter`` column.
    filters : list of str
        Filter names to extract.

    Returns
    -------
    dict
        Mapping of filter name to subtable.
    """
    return {flt: tables[tables['filter'] == flt] for flt in filters}


def xmatch_common(
    skycrd_1: SkyCoord,
    skycrd_2: SkyCoord,
    dist_limit: float = 5.0,
) -> pd.DataFrame:
    """
    Cross-match sources between two SkyCoord objects.

    Parameters
    ----------
    skycrd_1 : SkyCoord
        Positions of sources in catalog 1.
    skycrd_2 : SkyCoord
        Positions of sources in catalog 2.
    dist_limit : float, optional
        Maximum distance for a match, in arcsec.

    Returns
    -------
    pandas.DataFrame
        Columns ``idx_1``, ``idx_2``, and ``d2d`` (arcsec).
    """
    idx, d2d, _d3d = skycrd_1.match_to_catalog_sky(skycrd_2)
    xmatch_df = pd.DataFrame(
        {
            'idx_1': np.arange(len(skycrd_1)),
            'idx_2': idx,
            'd2d': d2d.to(u.arcsec).value,
        }
    )
    matched_df = xmatch_df.loc[xmatch_df.groupby('idx_2').d2d.idxmin()]
    return matched_df[matched_df['d2d'] < dist_limit]
