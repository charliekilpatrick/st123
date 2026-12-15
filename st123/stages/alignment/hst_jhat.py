"""
HST JHAT alignment helpers (Gaia by default) with a WFPC2 ``*_c0m.fits`` patch.

Upstream ``jhat.simple_jwst_phot.hst_photclass`` assumes ACS/WFC3-style headers
(``FILTER1`` is a string; filenames are flt/flc/drz/drc only). WFPC2 calibrated
products use ``FILTNAM1``/``FILTNAM2`` and ``*_c0m.fits``, and often store a
numeric ``FILTER1`` that crashes ``'CLEAR' not in FILTER1``.

Also patches JHAT's encircled-energy helper: SciPy >=1.14 removed ``interp2d``,
which upstream ``hst_get_ee_corr`` still calls.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from st123.utils.logging import capture_output, configure_worker_logging
from st123.datamodels import as_datamodel
from st123.stages.alignment.frame_qa import (
    FRAME_ABS_RETIE_MAX_APPLY_ARCSEC,
    FRAME_ABS_RETIE_MIN_PEAK,
    FRAME_ABS_RETIE_TOL_ARCSEC,
    FRAME_ABS_TOL_ARCSEC,
    FRAME_CATASTROPHIC_RECOVER_MAX_ARCSEC,
    FRAME_CATASTROPHIC_TOL_ARCSEC,
    FRAME_INTERNAL_TOL_ARCSEC,
    FRAME_L3_IMAGE_OFFSET_TOL_ARCSEC,
    FRAME_VISIT_SHIFT_AGREE_ARCSEC,
    FRAME_L3_NO_MATCH_MAX,
    FRAME_IMAGE_XCORR_MIN_INNER,
    FRAME_IMAGE_XCORR_PEAK_DISAGREE_MIN_INNER,
    FRAME_L3_SOFT_TOL_ARCSEC,
    FRAME_MIN_MATCH_HEALTHY,
    FRAME_SPARSE_TOL_ARCSEC,
    L3_PAIRWISE_SOFT_LIMIT,
    build_frame_qa,
    coherent_tol_arcsec,
    is_catastrophic_alignment,
    median_healthy_n_calibrators,
    stamp_quality_headers,
    trusted_abs_residual_arcsec,
    warn_if_frame_qa_soft,
    write_alignment_summary_table,
    write_frame_qa,
)

log = logging.getLogger(__name__)

_PATCH_MARKER = 'load_image_st123_wfpc2'
_EE_PATCH_MARKER = '_hst_get_ee_corr_st123'

# JHAT defaults for Gaia-anchoring a deep level-3 coadd (multi-star fit).
HST_JHAT_GAIA_L3_PARAMS: dict[str, Any] = {
    'overwrite': True,
    'find_stars_threshold': 2.5,
    'SNR_min': 3.0,
    'd2d_max': 1.0,
    'dmag_max': 1.5,
    'objmag_lim': (14, 24),
    'refmag_lim': (14, 21),
    'sharpness_lim': (0.2, 1.0),
    'roundness1_lim': (-1.0, 1.0),
    'Nbright4match': 2000,
    'Nbright': 1500,
    'Nfwhm': 3.5,
    'histocut_order': 'dxdy',
    'iterate_with_xyshifts': True,
    # Allow larger initial offsets than JHAT's 0.8 px default cap.
    'rough_cut_px_min': 0.5,
    'rough_cut_px_max': 8.0,
    'd_rotated_Nsigma': 3.0,
}

# JHAT defaults when aligning science frames to the L3 phot catalog.
# Explicit ra/dec/mag columns are required: JHAT's run_all default
# refcat_racol='auto' is a literal column name for file-based refcats.
HST_JHAT_L3REF_PARAMS: dict[str, Any] = {
    'overwrite': True,
    'find_stars_threshold': 2.5,
    'SNR_min': 3.0,
    'd2d_max': 2.0,
    'dmag_max': 2.0,
    'objmag_lim': (12, 26),
    'sharpness_lim': (0.2, 1.0),
    'roundness1_lim': (-1.0, 1.0),
    'Nbright4match': 3000,
    'Nbright': 2000,
    'Nfwhm': 4.0,
    'histocut_order': 'dxdy',
    'iterate_with_xyshifts': True,
    'rough_cut_px_min': 0.5,
    'rough_cut_px_max': 15.0,
    'd_rotated_Nsigma': 3.0,
    'refcat_racol': 'ra',
    'refcat_deccol': 'dec',
    'refcat_magcol': 'mag',
}

# Narrowband JHAT retry: continuum-poor frames often fail broadband Deltamag /
# tight d2d cuts against F814W/F606W L3 catalogs. Loosen matching only for
# filters classified by :func:`is_hst_narrowband_filter`.
HST_JHAT_NARROWBAND_PARAMS: dict[str, Any] = {
    **HST_JHAT_L3REF_PARAMS,
    'find_stars_threshold': 2.0,
    'SNR_min': 2.5,
    'd2d_max': 5.0,
    'dmag_max': 5.0,
    'objmag_lim': (10, 28),
    'sharpness_lim': (0.15, 1.2),
    'Nbright4match': 4000,
    'Nbright': 2500,
    'rough_cut_px_max': 25.0,
    'd_rotated_Nsigma': 4.0,
}

# JHAT d2d when prelim L3 has Gaia in FOV but zero detections (WCS too far
# off for the default 2" match; SN 2014cx F606W was 2.5-3.5" from Gaia).
HST_JHAT_UNANCHORED_D2D_MAX = 5.0

# Preferred broadband parents when tying narrowband frames (HST_REL).
HST_NARROWBAND_PARENT_FILTERS: tuple[str, ...] = (
    'f814w',
    'f606w',
    'f625w',
    'f555w',
    'f775w',
    'f850lp',
    'f475w',
    'f438w',
    'f336w',
    'f110w',
    'f160w',
)

# Relative-match knobs for sparse narrowband -> broadband ties.
HST_NARROWBAND_REL_MIN_MATCHES: int = 5
HST_NARROWBAND_REL_MAX_MATCH_PIX: float = 25.0
HST_NARROWBAND_REL_NBRIGHT: int = 400

# Post-UV_GAIA refine onto Gaia-aligned optical L3 (catalog 2dhist only).
# Caps keep this a small polish of the Gaia lock -- never a morphology recovery.
# sn2020mmz F275W vs F555W true lock is ~0.6-0.9"; a 0.5" apply cap
# refused the real peak even when found. Search must exceed that.
HST_UV_L3_REFINE_MAX_APPLY_ARCSEC = 1.5
HST_UV_L3_REFINE_SEARCH_ARCSEC = 2.0
HST_UV_L3_REFINE_MIN_PEAK = 8


def is_hst_narrowband_filter(filter_name: str | None) -> bool:
    """
    Return whether an HST filter should use the narrowband mitigation path.

    Matches ``F###N`` / ``F####N`` style names and ``FQ*`` quad filters. Medium
    (``M``) and wide (``W`` / ``LP`` / ``X``) bands are excluded.

    Parameters
    ----------
    filter_name : str or None
        Filter string from :func:`st123.utils.helpers.get_filter`.

    Returns
    -------
    bool
        True for narrow / quad narrowband-like filters.
    """
    key = str(filter_name or '').strip().upper().split('_', 1)[0]
    if not key:
        return False
    if key.startswith('FQ'):
        return True
    return bool(re.fullmatch(r'F\d{3,4}N', key))


def is_hst_uv_sparse_filter(filter_name: str | None) -> bool:
    """
    Return whether an HST filter should use the sparse UV Gaia path.

    UV-wide bands (F275W / F336W class and clinic UV tokens) must not JHAT or
    morphologically polish onto a redder optical L3. They tie to field Gaia
    with a rigid shift (header PA retained) instead.

    Parameters
    ----------
    filter_name : str or None
        Filter string from :func:`st123.utils.helpers.get_filter`.

    Returns
    -------
    bool
        True for UV / sparse-blue filters listed in clinic UV tokens.
    """
    from st123.stages.alignment.clinic import is_uv_filter_token

    key = str(filter_name or '').strip().upper().split('_', 1)[0]
    if not key:
        return False
    return bool(is_uv_filter_token(key))


def _jhat_is_uv_sparse(path: str | Path) -> bool:
    """True when a JHAT / raw path is a sparse UV filter product."""
    try:
        from st123.utils.helpers import get_filter

        if is_hst_uv_sparse_filter(get_filter(path)):
            return True
    except Exception:
        pass
    try:
        with as_datamodel(path).open(memmap=True) as hdul:
            hdr = hdul[0].header
            mode = str(hdr.get('ALGNMODE') or '').upper()
            if mode == 'UV_GAIA' or bool(hdr.get('ST123UVG')):
                return True
            filt = str(
                hdr.get('FILTER')
                or hdr.get('FILTER2')
                or hdr.get('FILTNAM1')
                or ''
            )
            return is_hst_uv_sparse_filter(filt)
    except Exception:
        return False


def write_hst_uv_gaia_provenance(
    jhat_path: str | Path,
    *,
    align_mode: str = 'UV_GAIA',
    n_match: int | None = None,
    dx_px: float | None = None,
    dy_px: float | None = None,
) -> None:
    """Stamp UV Gaia-path provenance on a JHAT primary header."""
    mode = str(align_mode).upper()
    with as_datamodel(jhat_path).open(mode='update', memmap=False) as hdul:
        hdr = hdul[0].header
        hdr['ALGNMODE'] = (mode, 'UV_GAIA, PIPELINE, or JHAT')
        hdr['ST123UVG'] = (True, 'st123: sparse UV Gaia / pipeline path')
        if n_match is not None:
            hdr['ST123UGN'] = (int(n_match), 'st123: UV Gaia fine matches')
        if dx_px is not None:
            hdr['ST123UGX'] = (float(dx_px), '[px] UV Gaia total dx')
        if dy_px is not None:
            hdr['ST123UGY'] = (float(dy_px), '[px] UV Gaia total dy')
        hdul.flush()


def align_hst_uv_to_gaia(
    raw_path: str | Path,
    outdir: str | Path,
    *,
    telescope: str = 'hst',
) -> dict[str, Any]:
    """
    Align a sparse UV HST frame via Gaia CRPIX shift (no optical L3 JHAT).

    Copies the calibrated frame to the JHAT product path, applies
    :func:`align_image_to_gaia_simple` (rigid shift; header PA kept), and
    stamps ``ALGNMODE=UV_GAIA``. When Gaia is empty or the solve fails, writes
    a pipeline-WCS copy with ``ALGNMODE=PIPELINE`` instead of morphological
    polish against a redder hub.

    Parameters
    ----------
    raw_path : str or pathlib.Path
        Calibrated ``flc`` / ``flt`` frame.
    outdir : str or pathlib.Path
        JHAT output directory.
    telescope : str, optional
        Passed to Gaia query / gaia_simple (default ``hst``).

    Returns
    -------
    dict
        ``ok``, ``outpath``, ``align_mode``, and optional Gaia stats.
    """
    from st123.stages.alignment.gaia_simple import align_image_to_gaia_simple

    raw = Path(raw_path).expanduser().resolve()
    out = Path(outdir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    dest = _jhat_hst_output_path(raw, out)
    t0 = time.perf_counter()
    log.info(
        'HST UV Gaia path starting %s -> %s (skip optical L3 JHAT/polish)',
        raw.name,
        dest.name,
    )
    try:
        stats = align_image_to_gaia_simple(
            raw, dest, telescope=str(telescope or 'hst')
        )
        try:
            from st123.datamodels.hst import (
                restore_hst_identity_cards,
                restore_hst_lookup_tables,
            )

            restore_hst_identity_cards(dest, source=raw)
            restore_hst_lookup_tables(dest, source=raw)
        except Exception as exc:
            log.warning(
                'HST identity/lookup restore failed for UV %s: %s',
                dest.name,
                exc,
            )
        write_hst_uv_gaia_provenance(
            dest,
            align_mode='UV_GAIA',
            n_match=int(stats.get('n_match') or 0),
            dx_px=float(stats.get('dx_total') or 0.0),
            dy_px=float(stats.get('dy_total') or 0.0),
        )
        log.info(
            'HST UV Gaia ok %s: n_match=%s dx=%.3f dy=%.3f px (%.1fs)',
            dest.name,
            stats.get('n_match'),
            float(stats.get('dx_total') or 0.0),
            float(stats.get('dy_total') or 0.0),
            time.perf_counter() - t0,
        )
        return {
            'ok': True,
            'outpath': str(dest),
            'align_mode': 'UV_GAIA',
            'n_match': int(stats.get('n_match') or 0),
            'dx_total': float(stats.get('dx_total') or 0.0),
            'dy_total': float(stats.get('dy_total') or 0.0),
            'stats': stats,
        }
    except Exception as exc:
        log.warning(
            'HST UV Gaia failed for %s (%s); writing PIPELINE WCS copy',
            raw.name,
            exc,
        )
        dest = write_hst_jhat_from_raw(raw, out)
        try:
            from st123.datamodels.hst import (
                restore_hst_identity_cards,
                restore_hst_lookup_tables,
            )

            restore_hst_identity_cards(dest, source=raw)
            restore_hst_lookup_tables(dest, source=raw)
        except Exception:
            pass
        write_hst_uv_gaia_provenance(dest, align_mode='PIPELINE', n_match=0)
        return {
            'ok': True,
            'outpath': str(dest),
            'align_mode': 'PIPELINE',
            'n_match': 0,
            'error': f'{type(exc).__name__}: {exc}',
            'pipeline_fallback': True,
        }


def refine_hst_uv_gaia_to_abs_l3(
    frames: Sequence[str | Path],
    abs_ref: str | Path | None,
    *,
    max_apply_arcsec: float = HST_UV_L3_REFINE_MAX_APPLY_ARCSEC,
    search_arcsec: float = HST_UV_L3_REFINE_SEARCH_ARCSEC,
    min_peak: int = HST_UV_L3_REFINE_MIN_PEAK,
    min_apply_arcsec: float = 0.005,
) -> dict[str, Any]:
    """
    After UV_GAIA, apply one common catalog shift onto a Gaia-aligned optical L3.

    Does **not** restore pipeline WCS and never uses galaxy-peak / image-xcorr.
    Measures a 2-D histogram of the optical hub vs the deepest UV frame
    (optical as *img*, UV as *ref*), then shifts every UV JHAT by that
    ``hub - UV`` sky offset. Measuring UV->optical first prefers a false
    near-zero core peak on sparse UV lists (sn2020mmz: applied 0.13" while
    true F555W-F275W was ~0.85"); optical->UV recovers the outer peak that
    matches matched stars.

    Parameters
    ----------
    frames
        UV JHAT products sharing one visit / absolute component.
    abs_ref
        Gaia-aligned optical L3 (or its JHAT copy under ``l3_ref/``).
    max_apply_arcsec
        Refuse applies larger than this (default 1.5").
    search_arcsec
        2-D hist search radius (default 2.0").
    min_peak
        Minimum histogram peak counts to trust the lock.
    min_apply_arcsec
        Ignore sub-threshold residuals.

    Returns
    -------
    dict
        ``ok``, ``applied``, ``abs_arcsec``, ``method``, etc.
    """
    paths = [
        Path(p).expanduser().resolve()
        for p in frames
        if Path(p).is_file() and _jhat_is_uv_sparse(p)
    ]
    report: dict[str, Any] = {
        'ok': False,
        'applied': False,
        'n_frames': len(paths),
        'method': 'uv_gaia_l3_refine',
        'abs_ref': str(abs_ref) if abs_ref else None,
        'abs_arcsec': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
    }
    hub = Path(abs_ref).expanduser().resolve() if abs_ref else None
    if not paths or hub is None or not hub.is_file():
        report['error'] = 'missing uv frames or abs_ref'
        return report
    # Optical hub must not itself be UV.
    if _jhat_is_uv_sparse(hub):
        report['error'] = 'abs_ref is UV; need optical Gaia L3'
        return report

    live = [p for p in paths if _frame_exptime(p) > 0]
    if not live:
        report['error'] = 'no live UV frames'
        return report
    anchor = max(live, key=_frame_exptime)
    report['anchor'] = str(anchor)

    # Optical hub as img, UV as ref: same order as L3 QA hub-vs-each.
    # Shifting UV by +(hub - UV) puts UV onto the hub.
    off = measure_hst_sky_offset_2dhist(
        hub,
        anchor,
        max_offset_arcsec=float(search_arcsec),
    )
    report['probe'] = {
        'ok': bool(off.get('ok')),
        'abs_arcsec': off.get('abs_arcsec'),
        'dra_arcsec': off.get('dra_arcsec'),
        'ddec_arcsec': off.get('ddec_arcsec'),
        'peak_count': off.get('peak_count'),
        'n_pairs': off.get('n_pairs'),
        'peak_mode': off.get('peak_mode'),
        'measure_order': 'optical_vs_uv',
    }
    if not off.get('ok'):
        report['error'] = off.get('error') or '2dhist_failed'
        log.info(
            'UV->L3 refine: no catalog lock for %s vs %s; keeping UV_GAIA',
            hub.name,
            anchor.name,
        )
        report['ok'] = True
        return report

    abs_as = float(off['abs_arcsec'] or 0.0)
    peak = int(off.get('peak_count') or 0)
    report['ok'] = True
    report['abs_arcsec'] = abs_as
    report['dra_arcsec'] = float(off.get('dra_arcsec') or 0.0)
    report['ddec_arcsec'] = float(off.get('ddec_arcsec') or 0.0)
    report['peak_count'] = peak
    report['peak_mode'] = off.get('peak_mode')

    if peak < int(min_peak):
        report['skipped_weak_peak'] = True
        log.warning(
            'UV->L3 refine skip %s: weak peak=%d < %d; keep UV_GAIA',
            anchor.name,
            peak,
            int(min_peak),
        )
        return report
    if abs_as < float(min_apply_arcsec):
        log.info(
            'UV->L3 refine %s: residual %.1f mas already under floor; no apply',
            anchor.name,
            1000.0 * abs_as,
        )
        return report
    if abs_as > float(max_apply_arcsec):
        report['skipped_large'] = True
        log.warning(
            'UV->L3 refine skip %s: |Delta|=%.3f" > max apply %.3f"; keep UV_GAIA',
            anchor.name,
            abs_as,
            float(max_apply_arcsec),
        )
        return report

    # off = hub - UV; apply that to UV (not the opposite).
    dra_deg = float(off['dra_deg'])
    ddec_deg = float(off['ddec_deg'])
    for path in live:
        with as_datamodel(path).open(mode='update', memmap=False) as hdul:
            apply_sky_translation_to_sci(
                hdul,
                dra_deg,
                ddec_deg,
                comment='st123: UV_GAIA refine vs optical L3',
            )
            hdr = hdul[0].header
            hdr['ST123UVR'] = (True, 'st123: UV Gaia refined to optical L3')
            hdr['ST123UVA'] = (
                float(abs_as),
                '[arcsec] pre-refine |Delta| vs optical L3',
            )
            # Keep UV_GAIA mode; refine is a polish of that lock.
            if str(hdr.get('ALGNMODE') or '').upper() not in ('UV_GAIA', 'PIPELINE'):
                hdr['ALGNMODE'] = ('UV_GAIA', 'UV Gaia + L3 catalog refine')
            hdul.flush()
    report['applied'] = True
    log.info(
        'UV->L3 refine %s <- %s: applied hub-UV dRA=%+.3f" dDec=%+.3f" '
        '(|Delta|=%.3f", peak=%d, mode=%s) on %d UV frame(s)',
        anchor.name,
        hub.name,
        float(off['dra_arcsec']),
        float(off['ddec_arcsec']),
        abs_as,
        peak,
        off.get('peak_mode'),
        len(live),
    )
    return report


def write_hst_jhat_from_raw(
    raw_path: str | Path,
    outdir: str | Path,
) -> Path:
    """
    Copy a calibrated HST frame to the expected ``*_jhat.fits`` product path.

    Parameters
    ----------
    raw_path : str or pathlib.Path
        Calibrated ``flc`` / ``flt`` / ``c0m`` frame.
    outdir : str or pathlib.Path
        JHAT output directory.

    Returns
    -------
    pathlib.Path
        Destination JHAT path.
    """
    import shutil

    raw = Path(raw_path).expanduser().resolve()
    out = Path(outdir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    dest = _jhat_hst_output_path(raw, out)
    shutil.copy2(raw, dest)
    return dest


def write_hst_narrowband_provenance(
    jhat_path: str | Path,
    *,
    align_mode: str,
    aligned_to: str = 'NA',
    n_match: int | None = None,
    abs_arcsec: float | None = None,
    dra_arcsec: float | None = None,
    ddec_arcsec: float | None = None,
) -> None:
    """
    Record narrowband mitigation provenance on the JHAT primary header.

    Parameters
    ----------
    jhat_path : str or pathlib.Path
        JHAT product to update.
    align_mode : str
        ``HST_REL`` (relative to broadband) or ``PIPELINE`` (uncorrected copy).
    aligned_to : str, optional
        Parent JHAT / catalog path for ``HST_REL``.
    n_match, abs_arcsec, dra_arcsec, ddec_arcsec
        Optional relative-match metrics.
    """

    mode = str(align_mode).upper()
    with as_datamodel(jhat_path).open(mode='update', memmap=False) as hdul:
        hdr = hdul[0].header
        hdr['ALGNMODE'] = (mode, 'JHAT, HST_REL, or PIPELINE')
        hdr['ALGNTO'] = (str(aligned_to), 'Narrowband aligned-to parent')
        hdr['ST123NAR'] = (True, 'st123: HST narrowband mitigation product')
        if n_match is not None:
            hdr['ST123NM'] = (int(n_match), 'st123: narrowband relative n_match')
        if abs_arcsec is not None:
            hdr['ST123NAS'] = (
                float(abs_arcsec),
                '[arcsec] narrowband abs offset vs parent',
            )
        if dra_arcsec is not None:
            hdr['ST123NRA'] = (
                float(dra_arcsec),
                '[arcsec] applied dRA cos(Dec)',
            )
        if ddec_arcsec is not None:
            hdr['ST123NDE'] = (float(ddec_arcsec), '[arcsec] applied dDec')
        hdul.flush()


def _hst_parent_filter_rank(filter_name: str) -> int:
    """Lower is better; unknown broadband filters rank after the preferred list."""
    key = str(filter_name or '').strip().lower()
    try:
        return HST_NARROWBAND_PARENT_FILTERS.index(key)
    except ValueError:
        if is_hst_narrowband_filter(key):
            return 10_000
        return 100 + len(HST_NARROWBAND_PARENT_FILTERS)


def rank_hst_narrowband_parents(
    raw_path: str | Path,
    ok_results: list[dict],
    *,
    max_parents: int = 5,
) -> list[Path]:
    """
    Rank aligned broadband JHAT parents for a narrowband frame.

    Prefers same visit key and instrument, then preferred broadband filters
    (F814W, F606W, ...). Narrowband SUCCESS products are never used as parents.

    Parameters
    ----------
    raw_path : str or pathlib.Path
        Failed / pending narrowband calibrated frame.
    ok_results : list of dict
        Batch rows with ``status='ok'`` and ``outpath`` set.
    max_parents : int, optional
        Maximum parents to return.

    Returns
    -------
    list of pathlib.Path
        Ranked parent JHAT paths (best first).
    """
    from st123.utils.helpers import get_filter, get_instrument

    raw = Path(raw_path)
    try:
        child_inst = get_instrument(raw).split('_')[0].lower()
    except Exception:
        child_inst = ''
    child_visit = _hst_visit_key(raw)

    candidates: list[tuple[int, int, int, Path]] = []
    for row in ok_results:
        outpath = row.get('outpath')
        if not outpath:
            continue
        parent = Path(outpath)
        if not parent.is_file():
            continue
        try:
            pfilt = get_filter(parent)
        except Exception:
            continue
        if is_hst_narrowband_filter(pfilt):
            continue
        try:
            pinst = get_instrument(parent).split('_')[0].lower()
        except Exception:
            try:
                pinst = get_instrument(row.get('path') or parent).split('_')[0].lower()
            except Exception:
                pinst = ''
        same_visit = int(_hst_visit_key(parent) != child_visit)
        same_inst = int(pinst != child_inst)
        filt_rank = _hst_parent_filter_rank(pfilt)
        candidates.append((same_visit, same_inst, filt_rank, parent))

    if not candidates:
        return []
    candidates.sort(key=lambda t: (t[0], t[1], t[2], str(t[3])))
    return [c[3] for c in candidates[: max(1, int(max_parents))]]


def select_hst_narrowband_parent(
    raw_path: str | Path,
    ok_results: list[dict],
    *,
    jhat_outdir: str | Path | None = None,
) -> Path | None:
    """
    Choose the best aligned broadband JHAT parent for a narrowband frame.

    Parameters
    ----------
    raw_path : str or pathlib.Path
        Failed / pending narrowband calibrated frame.
    ok_results : list of dict
        Batch rows with ``status='ok'`` and ``outpath`` set.
    jhat_outdir : str or pathlib.Path, optional
        Unused; kept for API symmetry with callers.

    Returns
    -------
    pathlib.Path or None
        Parent JHAT path, or ``None`` when no usable parent exists.
    """
    del jhat_outdir
    ranked = rank_hst_narrowband_parents(raw_path, ok_results, max_parents=1)
    return ranked[0] if ranked else None


def measure_hst_relative_offset_from_phot(
    path_img: str | Path,
    path_ref: str | Path,
    *,
    jhat_outdir: str | Path | None = None,
    match_radius_arcsec: float = 2.0,
    min_matches: int = HST_NARROWBAND_REL_MIN_MATCHES,
    nbright: int = HST_NARROWBAND_REL_NBRIGHT,
) -> dict[str, Any]:
    """
    Relative sky offset using JHAT ``*.phot.txt`` catalogs (fast path).

    Prefers existing photometry next to the frames (or under *jhat_outdir*).
    Falls back to an empty failed stats dict when catalogs are missing.

    Parameters
    ----------
    path_img, path_ref : str or pathlib.Path
        Image and reference FITS (raw or JHAT).
    jhat_outdir : str or pathlib.Path, optional
        Extra directory to search for phot catalogs.
    match_radius_arcsec : float, optional
        Sky match radius.
    min_matches, nbright
        Match / bright-source controls.

    Returns
    -------
    dict
        Same offset fields as :func:`measure_hst_frame_relative_offset_pixel`.
    """
    import numpy as np
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    import astropy.units as u

    stats: dict[str, Any] = {
        'path_img': str(Path(path_img)),
        'path_ref': str(Path(path_ref)),
        'method': 'phot_sky_match',
        'n_match': 0,
        'ok': False,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
        'med_sep_arcsec': 0.0,
        'med_dpix': 0.0,
    }

    def _load_radec(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
        search_dirs = []
        if jhat_outdir is not None:
            search_dirs.append(Path(jhat_outdir))
        search_dirs.append(path.parent)
        phot = find_jhat_phot(path, path.parent, search_dirs=search_dirs)
        if phot is None and jhat_outdir is not None:
            phot = find_jhat_phot(path, Path(jhat_outdir))
        if phot is None:
            # Also try stem without product suffix.
            stem = path.name
            for suf in ('_jhat.fits', '_flc.fits', '_flt.fits', '_c0m.fits', '.fits'):
                if stem.lower().endswith(suf):
                    stem = stem[: -len(suf)]
                    break
            for directory in search_dirs:
                cand = Path(directory) / f'{stem}.phot.txt'
                if cand.is_file() and cand.stat().st_size > 0:
                    phot = cand
                    break
        if phot is None:
            return None
        try:
            tbl = Table.read(phot, format='ascii')
        except Exception:
            return None
        if 'ra' not in tbl.colnames or 'dec' not in tbl.colnames:
            return None
        if 'mag' in tbl.colnames:
            tbl.sort('mag')
        elif 'flux' in tbl.colnames:
            tbl.sort('flux')
            tbl.reverse()
        tbl = tbl[: int(nbright)]
        ra = np.asarray(tbl['ra'], dtype=float)
        dec = np.asarray(tbl['dec'], dtype=float)
        good = np.isfinite(ra) & np.isfinite(dec)
        if int(np.count_nonzero(good)) < 3:
            return None
        return ra[good], dec[good]

    img = Path(path_img)
    ref = Path(path_ref)
    coords_i = _load_radec(img)
    coords_r = _load_radec(ref)
    if coords_i is None or coords_r is None:
        return stats
    ra_i, dec_i = coords_i
    ra_r, dec_r = coords_r
    # Narrowband pipeline WCS can be arcminutes off. Bootstrap a coarse
    # centroid shift, then refine with a tight match radius.
    dra0 = float(np.median(ra_i) - np.median(ra_r))
    dra0 = (dra0 + 180.0) % 360.0 - 180.0
    ddec0 = float(np.median(dec_i) - np.median(dec_r))
    ra_shift = ra_i - dra0
    dec_shift = dec_i - ddec0
    c_i = SkyCoord(ra_shift * u.deg, dec_shift * u.deg)
    c_r = SkyCoord(ra_r * u.deg, dec_r * u.deg)
    idx, sep, _ = c_i.match_to_catalog_sky(c_r)
    good = sep.arcsec <= float(match_radius_arcsec)
    n = int(np.count_nonzero(good))
    stats['n_match'] = n
    if n < int(min_matches):
        # One more try with a wider fine radius after the same bootstrap.
        wide = max(float(match_radius_arcsec), 5.0)
        good = sep.arcsec <= wide
        n = int(np.count_nonzero(good))
        stats['n_match'] = n
        if n < int(min_matches):
            return stats
    # Total img-ref offset = bootstrap + residual of shifted coords.
    c_im = SkyCoord(ra_i[good] * u.deg, dec_i[good] * u.deg)
    c_rm = c_r[idx[good]]
    dra = (c_im.ra - c_rm.ra).to(u.deg).value
    dra = (dra + 180.0) % 360.0 - 180.0
    ddec = (c_im.dec - c_rm.dec).to(u.deg).value
    dra_m = float(np.median(dra))
    ddec_m = float(np.median(ddec))
    dec0 = float(np.median(c_im.dec.degree))
    dra_as = dra_m * 3600.0 * float(np.cos(np.radians(dec0)))
    ddec_as = ddec_m * 3600.0
    stats.update(
        {
            'ok': True,
            'dra_deg': dra_m,
            'ddec_deg': ddec_m,
            'dra_arcsec': dra_as,
            'ddec_arcsec': ddec_as,
            'abs_arcsec': float(np.hypot(dra_as, ddec_as)),
            'med_sep_arcsec': float(np.median(sep.arcsec[good])),
            'bootstrap_dra_arcsec': dra0
            * 3600.0
            * float(np.cos(np.radians(dec0))),
            'bootstrap_ddec_arcsec': ddec0 * 3600.0,
        }
    )
    return stats


def align_hst_narrowband_relative(
    raw_path: str | Path,
    parent_jhat: str | Path,
    outdir: str | Path,
    *,
    min_matches: int = HST_NARROWBAND_REL_MIN_MATCHES,
    max_match_pix: float = HST_NARROWBAND_REL_MAX_MATCH_PIX,
    nbright: int = HST_NARROWBAND_REL_NBRIGHT,
    match_radius_arcsec: float = 2.0,
) -> dict[str, Any]:
    """
    Tie a narrowband frame to an aligned broadband JHAT via catalog / pixel match.

    Copies the calibrated raw to ``*_jhat.fits``, measures the sky offset to
    *parent_jhat* (phot-catalog match first, then pixel detection fallback),
    and applies the inverse CRVAL shift (same convention as sibling harmonize).

    Parameters
    ----------
    raw_path : str or pathlib.Path
        Narrowband calibrated frame.
    parent_jhat : str or pathlib.Path
        Aligned broadband JHAT parent.
    outdir : str or pathlib.Path
        JHAT output directory.
    min_matches, max_match_pix, nbright, match_radius_arcsec
        Relative-match controls (looser than broadband harmonize defaults).

    Returns
    -------
    dict
        Result with ``ok``, ``outpath``, ``n_match``, offset fields, and
        ``error`` when the relative match fails (no product kept on failure).
    """

    raw = Path(raw_path).expanduser().resolve()
    parent = Path(parent_jhat).expanduser().resolve()
    out = Path(outdir).expanduser().resolve()
    result: dict[str, Any] = {
        'ok': False,
        'outpath': None,
        'align_mode': 'HST_REL',
        'aligned_to': str(parent),
        'n_match': 0,
        'abs_arcsec': None,
        'error': None,
    }
    if not parent.is_file():
        result['error'] = f'parent missing: {parent}'
        return result

    jhat = write_hst_jhat_from_raw(raw, out)
    result['outpath'] = str(jhat)
    # Fast path: reuse JHAT phot catalogs when present (avoids full-frame DAO).
    off = measure_hst_relative_offset_from_phot(
        jhat,
        parent,
        jhat_outdir=out,
        match_radius_arcsec=float(match_radius_arcsec),
        min_matches=int(min_matches),
        nbright=int(nbright),
    )
    if not off.get('ok'):
        # Also try matching raw-stem phot (written before JHAT failed) to parent.
        off = measure_hst_relative_offset_from_phot(
            raw,
            parent,
            jhat_outdir=out,
            match_radius_arcsec=float(match_radius_arcsec),
            min_matches=int(min_matches),
            nbright=int(nbright),
        )
    # Pixel DAO fallback only when phot catalogs are unavailable. Full-frame
    # detection on ACS/WFC is too slow for the narrowband recovery path.
    if not off.get('ok') and off.get('n_match', 0) == 0:
        child_phot = find_jhat_phot(raw, out) or find_jhat_phot(jhat, out)
        parent_phot = find_jhat_phot(parent, out)
        if child_phot is None or parent_phot is None:
            off = measure_hst_frame_relative_offset_pixel(
                jhat,
                parent,
                min_matches=int(min_matches),
                max_match_pix=float(max_match_pix),
                nbright=int(nbright),
            )
    result['n_match'] = int(off.get('n_match') or 0)
    if not off.get('ok'):
        try:
            jhat.unlink(missing_ok=True)
        except Exception:
            pass
        result['outpath'] = None
        result['error'] = (
            f'relative match failed vs {parent.name} '
            f'(n_match={result["n_match"]}, min={min_matches}, '
            f'method={off.get("method")})'
        )
        return result

    dra_deg = -float(off['dra_deg'])
    ddec_deg = -float(off['ddec_deg'])
    with as_datamodel(jhat).open(mode='update', memmap=False) as hdul:
        apply_sky_translation_to_sci(
            hdul,
            dra_deg,
            ddec_deg,
            comment='st123: narrowband HST_REL vs broadband',
        )
        hdul.flush()
    # Applied shift is the inverse of the measured img-ref offset.
    write_hst_narrowband_provenance(
        jhat,
        align_mode='HST_REL',
        aligned_to=str(parent),
        n_match=int(off['n_match']),
        abs_arcsec=float(off['abs_arcsec']),
        dra_arcsec=-float(off['dra_arcsec']),
        ddec_arcsec=-float(off['ddec_arcsec']),
    )
    try:
        propagate_jhat_wcs_to_all_sci(jhat, raw)
    except Exception as exc:
        log.warning(
            'narrowband multi-SCI WCS propagation failed for %s: %s',
            jhat.name,
            exc,
        )
    result.update(
        {
            'ok': True,
            'abs_arcsec': float(off['abs_arcsec']),
            'dra_arcsec': -float(off['dra_arcsec']),
            'ddec_arcsec': -float(off['ddec_arcsec']),
            'error': None,
        }
    )
    return result


def align_hst_narrowband_pipeline_fallback(
    raw_path: str | Path,
    outdir: str | Path,
) -> dict[str, Any]:
    """
    Last-resort narrowband product: calibrated WCS copied to ``*_jhat.fits``.

    Parameters
    ----------
    raw_path : str or pathlib.Path
        Narrowband calibrated frame.
    outdir : str or pathlib.Path
        JHAT output directory.

    Returns
    -------
    dict
        Result with ``ok``, ``outpath``, and ``align_mode='PIPELINE'``.
    """
    jhat = write_hst_jhat_from_raw(raw_path, outdir)
    write_hst_narrowband_provenance(
        jhat,
        align_mode='PIPELINE',
        aligned_to='NA',
    )
    return {
        'ok': True,
        'outpath': str(jhat),
        'align_mode': 'PIPELINE',
        'aligned_to': 'NA',
        'n_match': 0,
        'abs_arcsec': None,
        'residual_arcsec': None,
        'error': None,
    }


def measure_hst_narrowband_residual_vs_refcat(
    jhat_path: str | Path,
    refcat: str | Path,
    *,
    match_radius_arcsec: float = 0.5,
    nbright: int = 500,
) -> dict[str, Any]:
    """
    Post-alignment residual of a JHAT product vs an L3 / broadband refcat.

    Projects the frame's ``*.phot.txt`` x/y through the current SCI WCS and
    matches to *refcat* ra/dec. Reports median separation of good matches -
    this is the quality metric (dispersion), not the bootstrap offset.

    Parameters
    ----------
    jhat_path : str or pathlib.Path
        Narrowband JHAT product.
    refcat : str or pathlib.Path
        Reference catalog with ``ra`` / ``dec`` columns.
    match_radius_arcsec : float, optional
        Match radius for residual measurement.
    nbright : int, optional
        Brightest sources to keep from the science phot table.

    Returns
    -------
    dict
        ``ok``, ``n_match``, ``residual_arcsec`` (median sep), offset fields.
    """
    import numpy as np
    import pandas as pd
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    import astropy.units as u

    stats: dict[str, Any] = {
        'ok': False,
        'n_match': 0,
        'residual_arcsec': None,
        'residual_mean_arcsec': None,
        'residual_std_arcsec': None,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
    }
    jhat = Path(jhat_path).expanduser().resolve()
    ref_path = Path(refcat).expanduser().resolve()
    if not jhat.is_file() or not ref_path.is_file():
        return stats
    stem = jhat.name.replace('_jhat.fits', '').replace('.fits', '')
    phot_path = jhat.parent / f'{stem}.phot.txt'
    if not phot_path.is_file():
        return stats
    try:
        phot = pd.read_csv(phot_path, sep=r'\s+', engine='python')
        ref = pd.read_csv(ref_path, sep=r'\s+', engine='python')
    except Exception:
        return stats
    if 'x' not in phot.columns or 'y' not in phot.columns:
        return stats
    if 'ra' not in ref.columns or 'dec' not in ref.columns:
        return stats
    if 'mag' in phot.columns:
        phot = phot.sort_values('mag').head(int(nbright))
    else:
        phot = phot.head(int(nbright))

    with as_datamodel(jhat).open(memmap=True) as hdul:
        idxs = _sci_hdu_indices(hdul)
        if not idxs:
            return stats
        w = WCS(hdul[idxs[0]].header, hdul, naxis=2)
        ny, nx = np.asarray(hdul[idxs[0]].data).shape[-2:]
    x = np.asarray(phot['x'], dtype=float)
    y = np.asarray(phot['y'], dtype=float)
    on = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & np.isfinite(x) & np.isfinite(y)
    if int(np.count_nonzero(on)) < 3:
        return stats
    ra_img, dec_img = w.pixel_to_world_values(x[on], y[on])
    c_img = SkyCoord(
        np.asarray(ra_img, dtype=float) * u.deg,
        np.asarray(dec_img, dtype=float) * u.deg,
    )
    c_ref = SkyCoord(
        np.asarray(ref['ra'], dtype=float) * u.deg,
        np.asarray(ref['dec'], dtype=float) * u.deg,
    )
    idx, sep, _ = c_img.match_to_catalog_sky(c_ref)
    good = sep.arcsec < float(match_radius_arcsec)
    n = int(np.count_nonzero(good))
    stats['n_match'] = n
    if n < 3:
        return stats
    # ref - img (apply to CRVAL to move image onto ref)
    dra = (c_ref.ra[idx] - c_img.ra).to(u.deg).value
    ddec = (c_ref.dec[idx] - c_img.dec).to(u.deg).value
    dra_m = float(np.median(dra[good]))
    ddec_m = float(np.median(ddec[good]))
    dec0 = float(np.median(np.asarray(dec_img, dtype=float)[good]))
    sep_good = np.asarray(sep.arcsec[good], dtype=float)
    stats.update(
        {
            'ok': True,
            'residual_arcsec': float(np.median(sep_good)),
            'residual_mean_arcsec': float(np.mean(sep_good)),
            'residual_std_arcsec': float(np.std(sep_good)),
            'dra_deg': dra_m,
            'ddec_deg': ddec_m,
            'dra_arcsec': dra_m * 3600.0 * float(np.cos(np.radians(dec0))),
            'ddec_arcsec': ddec_m * 3600.0,
            'abs_arcsec': float(
                np.hypot(
                    dra_m * 3600.0 * float(np.cos(np.radians(dec0))),
                    ddec_m * 3600.0,
                )
            ),
        }
    )
    return stats


def refine_hst_narrowband_to_refcat(
    jhat_path: str | Path,
    refcat: str | Path,
    *,
    stages: tuple[tuple[float, float], ...] = (
        (2.0, 5.0),
        (1.0, 1.5),
        (0.5, 0.6),
        (0.25, 0.35),
        (0.15, 0.25),
    ),
    min_matches: int = 8,
    per_chip: bool = True,
) -> dict[str, Any]:
    """
    Multi-pass refine of a narrowband JHAT onto an L3 / broadband refcat.

    Sequence:
    1. Iterative CRVAL stages ``(match_radius_arcsec, max_apply_arcsec)``
       using phot x/y projected through the current SCI WCS (not stale phot
       ra/dec, which still reflect the pipeline WCS after HST_REL).
    2. Per-SCI CRPIX centroid refine vs the same refcat (chip-2 / ACS-WFC).
    3. A final tight CRVAL polish, then residual measurement at 0.15-0.25".

    Parameters
    ----------
    jhat_path : str or pathlib.Path
        Narrowband JHAT product (updated in place).
    refcat : str or pathlib.Path
        Gaia-anchored L3 or broadband science catalog.
    stages : tuple of (float, float)
        Match radius and max residual to apply per pass.
    min_matches : int, optional
        Minimum matches required for a pass to apply.
    per_chip : bool, optional
        Run :func:`refine_hst_wcs_per_chip_from_refcat` after CRVAL passes.

    Returns
    -------
    dict
        ``ok``, ``n_passes``, final residual / n_match, per-pass log.
    """

    jhat = Path(jhat_path).expanduser().resolve()
    ref_path = Path(refcat).expanduser().resolve()
    report: dict[str, Any] = {
        'ok': False,
        'path': str(jhat),
        'refcat': str(ref_path),
        'n_passes': 0,
        'passes': [],
        'per_chip': None,
        'n_match': 0,
        'residual_arcsec': None,
    }
    if not jhat.is_file() or not ref_path.is_file():
        report['error'] = 'jhat or refcat missing'
        return report

    def _crval_stages(stage_list: tuple[tuple[float, float], ...]) -> None:
        for match_rad, max_apply in stage_list:
            meas = measure_hst_narrowband_residual_vs_refcat(
                jhat,
                ref_path,
                match_radius_arcsec=float(match_rad),
            )
            pass_row = {
                'match_radius_arcsec': float(match_rad),
                'max_apply_arcsec': float(max_apply),
                'n_match': meas.get('n_match'),
                'residual_arcsec': meas.get('residual_arcsec'),
                'abs_arcsec': meas.get('abs_arcsec'),
                'applied': False,
            }
            if not meas.get('ok') or meas.get('abs_arcsec') is None:
                report['passes'].append(pass_row)
                continue
            shift = float(meas['abs_arcsec'])
            # Prefer denser matches at tight radii, but still allow a small
            # coherent polish when n is modest (narrowband cores are sparse).
            need = int(min_matches)
            if float(match_rad) <= 0.15:
                need = 4 if shift <= 0.10 else max(need, 10)
            elif float(match_rad) <= 0.25:
                need = max(need, 8)
            if int(meas.get('n_match') or 0) < need:
                pass_row['skipped_sparse'] = True
                report['passes'].append(pass_row)
                continue
            if shift < 0.005 or shift > float(max_apply):
                report['passes'].append(pass_row)
                report['n_match'] = int(meas['n_match'])
                report['residual_arcsec'] = float(meas['residual_arcsec'])
                continue
            # Guard: only apply if a tight (0.15") residual does not get worse.
            pre_tight = measure_hst_narrowband_residual_vs_refcat(
                jhat, ref_path, match_radius_arcsec=0.15
            )
            with as_datamodel(jhat).open(mode='update', memmap=False) as hdul:
                apply_sky_translation_to_sci(
                    hdul,
                    float(meas['dra_deg']),
                    float(meas['ddec_deg']),
                    comment='st123: narrowband L3 refine',
                )
                hdul[0].header['ST123NRF'] = (
                    True,
                    'st123: narrowband iterative refine vs L3/refcat',
                )
                hdul.flush()
            post_tight = measure_hst_narrowband_residual_vs_refcat(
                jhat, ref_path, match_radius_arcsec=0.15
            )
            pre_r = pre_tight.get('residual_arcsec')
            post_r = post_tight.get('residual_arcsec')
            # Revert if we lose the tight core or inflate its residual.
            revert = False
            if pre_tight.get('ok') and pre_r is not None:
                if not post_tight.get('ok'):
                    revert = True
                elif post_r is not None and post_r > pre_r + 0.015:
                    revert = True
                elif int(post_tight.get('n_match') or 0) + 2 < int(
                    pre_tight.get('n_match') or 0
                ):
                    revert = True
            if revert:
                with as_datamodel(jhat).open(mode='update', memmap=False) as hdul:
                    apply_sky_translation_to_sci(
                        hdul,
                        -float(meas['dra_deg']),
                        -float(meas['ddec_deg']),
                        comment='st123: revert narrowband refine',
                    )
                    hdul.flush()
                pass_row['reverted'] = True
                report['passes'].append(pass_row)
                continue
            pass_row['applied'] = True
            report['n_passes'] += 1
            report['passes'].append(pass_row)
            report['n_match'] = int(
                (post_tight if post_tight.get('ok') else meas).get('n_match') or 0
            )
            report['residual_arcsec'] = float(
                (post_tight if post_tight.get('ok') else meas)['residual_arcsec']
            )
            log.info(
                'Narrowband refine %s: apply |Delta|=%.3f" (n=%d, rad=%.2f")',
                jhat.name,
                shift,
                meas['n_match'],
                match_rad,
            )

    # Choose stage ladder from the current residual - avoid re-opening a
    # wide match radius once the solution is already near-broadband.
    probe = measure_hst_narrowband_residual_vs_refcat(
        jhat, ref_path, match_radius_arcsec=0.5
    )
    probe_abs = float(probe.get('abs_arcsec') or 99.0)
    probe_res = float(probe.get('residual_arcsec') or 99.0)
    if probe.get('ok') and probe_abs < 0.04 and probe_res < 0.08:
        active_stages: tuple[tuple[float, float], ...] = (
            (0.15, 0.12),
            (0.10, 0.08),
        )
    elif probe.get('ok') and probe_abs < 0.25 and probe_res < 0.35:
        active_stages = (
            (0.5, 0.35),
            (0.25, 0.25),
            (0.15, 0.15),
            (0.10, 0.10),
        )
    else:
        active_stages = stages
    _crval_stages(active_stages)

    if per_chip:
        # Wider search than broadband: narrowband continuum is sparse and the
        # sibling bootstrap can leave ~0.1-0.5" chip residuals.
        chip = refine_hst_wcs_per_chip_from_refcat(
            jhat,
            ref_path,
            search_radius_arcsec=1.5,
            min_matches=5,
            max_shift_arcsec=2.0,
        )
        report['per_chip'] = {
            'n_updated': chip.get('n_updated'),
            'n_sci': chip.get('n_sci'),
            'chips': chip.get('chips'),
        }
        # Only re-polish CRVAL when CRPIX actually moved - otherwise the
        # extra medium-radius stages can walk a good solution off L3.
        if int(chip.get('n_updated') or 0) > 0:
            _crval_stages(((0.25, 0.20), (0.15, 0.12), (0.10, 0.08)))

    final = measure_hst_narrowband_residual_vs_refcat(
        jhat, ref_path, match_radius_arcsec=0.15
    )
    if not final.get('ok'):
        final = measure_hst_narrowband_residual_vs_refcat(
            jhat, ref_path, match_radius_arcsec=0.25
        )
    if not final.get('ok'):
        final = measure_hst_narrowband_residual_vs_refcat(
            jhat, ref_path, match_radius_arcsec=0.5
        )
    if final.get('ok'):
        # Treat residual quality as "ok" when median sep is at most moderately
        # worse than typical broadband (~0.05"); allow up to ~0.12" (~3 UVIS px).
        report['ok'] = float(final['residual_arcsec']) <= 0.12
        report['n_match'] = int(final['n_match'])
        report['residual_arcsec'] = float(final['residual_arcsec'])
        report['dra_arcsec'] = float(final['dra_arcsec'])
        report['ddec_arcsec'] = float(final['ddec_arcsec'])
        with as_datamodel(jhat).open(mode='update', memmap=False) as hdul:
            hdul[0].header['ST123NRM'] = (
                float(final['residual_arcsec']),
                '[arcsec] narrowband residual vs refcat',
            )
            hdul[0].header['ST123NNM'] = (
                int(final['n_match']),
                'n_match for ST123NRM residual',
            )
            hdul[0].header['ALGNTO'] = (
                str(ref_path),
                'Narrowband aligned-to parent',
            )
            hdul.flush()
    return report


def finalize_hst_narrowband_group(
    jhat_paths: list[Path],
    *,
    abs_ref: str | Path | None = None,
    refcat: str | Path | None = None,
    max_internal_arcsec: float = 0.20,
) -> dict[str, Any]:
    """
    L3-first finalize for a narrowband visit/filter group.

    Order matters for sparse narrowbands:
    1. Per-frame iterative refine onto *refcat* (primary absolute tie).
    2. Optional small internal relative CRVAL tweaks (pixel match only;
       capped - never use stale pipeline phot ra/dec).
    3. Optional common abs retie vs *abs_ref* image only (no Gaia fallback;
       Gaia is too easy to mismatch on emission-line frames).
    4. Final per-frame L3 polish + residual measurement.

    Parameters
    ----------
    jhat_paths : list of pathlib.Path
        Narrowband JHAT products (same filter / visit).
    abs_ref : str or pathlib.Path, optional
        Deep L3 / broadband image for 2-D-hist absolute retie.
    refcat : str or pathlib.Path, optional
        L3 / broadband phot catalog (required for science-grade residuals).
    max_internal_arcsec : float, optional
        Reject sibling relative corrections larger than this (bad matches).

    Returns
    -------
    dict
        Harmonize / abs-retie / residual summary.
    """

    paths = [Path(p).resolve() for p in jhat_paths if Path(p).is_file()]
    report: dict[str, Any] = {
        'ok': False,
        'n_frames': len(paths),
        'internal': None,
        'abs_retie': None,
        'residuals': [],
    }
    if len(paths) < 1:
        return report

    refcat_path = Path(refcat).resolve() if refcat else None
    if refcat_path is not None and not refcat_path.is_file():
        refcat_path = None

    # 1) Primary absolute: per-frame L3 refine (before any group shifts).
    if refcat_path is not None:
        for path in paths:
            polish = refine_hst_narrowband_to_refcat(path, refcat_path)
            report['residuals'].append(
                {
                    'path': str(path),
                    'stage': 'pre_group',
                    'ok': polish.get('ok'),
                    'n_match': polish.get('n_match'),
                    'residual_arcsec': polish.get('residual_arcsec'),
                    'n_passes': polish.get('n_passes'),
                }
            )

    # 2) Small internal relative (pixel match only; reject large jumps).
    if len(paths) >= 2:
        anchor = max(paths, key=_frame_exptime)
        corrections = []
        rejected = []
        for path in paths:
            if path == anchor:
                continue
            off = measure_hst_frame_relative_offset_pixel(
                path, anchor, min_matches=8, max_match_pix=8.0
            )
            if not off.get('ok'):
                rejected.append(
                    {
                        'path': str(path),
                        'reason': 'pixel_match_failed',
                        'n_match': off.get('n_match'),
                    }
                )
                continue
            shift = float(off.get('abs_arcsec') or 0.0)
            if shift > float(max_internal_arcsec):
                rejected.append(
                    {
                        'path': str(path),
                        'reason': 'shift_too_large',
                        'abs_arcsec': shift,
                        'n_match': off.get('n_match'),
                    }
                )
                continue
            with as_datamodel(path).open(mode='update', memmap=False) as hdul:
                apply_sky_translation_to_sci(
                    hdul,
                    -float(off['dra_deg']),
                    -float(off['ddec_deg']),
                    comment='st123: narrowband internal relative',
                )
                hdul.flush()
            corrections.append(
                {
                    'path': str(path),
                    'dra_arcsec': -float(off['dra_arcsec']),
                    'ddec_arcsec': -float(off['ddec_arcsec']),
                    'n_match': off.get('n_match'),
                }
            )
        report['internal'] = {
            'anchor': str(anchor),
            'corrections': corrections,
            'rejected': rejected,
            'post': validate_hst_group_internal_alignment(
                paths,
                min_matches=5,
                max_coherent_arcsec=max(HST_INTERNAL_ALIGN_MAX_ARCSEC, 0.15),
            ),
        }

    # 3) Common abs vs deep image only - never Gaia on narrowbands.
    abs_path = Path(abs_ref).resolve() if abs_ref else None
    if abs_path is not None and abs_path.is_file():
        report['abs_retie'] = apply_common_abs_shift_vs_ref(
            paths,
            abs_path,
            max_abs_offset_arcsec=1.0,
            allow_gaia_fallback=False,
        )

    # 4) Final L3 polish only if group-level shifts actually moved anything.
    n_group_moves = 0
    if report.get('internal'):
        n_group_moves += len(report['internal'].get('corrections') or [])
    if (report.get('abs_retie') or {}).get('applied'):
        n_group_moves += 1
    final_residuals = []
    if refcat_path is not None:
        if n_group_moves:
            for path in paths:
                polish = refine_hst_narrowband_to_refcat(path, refcat_path)
                final_residuals.append(
                    {
                        'path': str(path),
                        'stage': 'final',
                        'ok': polish.get('ok'),
                        'n_match': polish.get('n_match'),
                        'residual_arcsec': polish.get('residual_arcsec'),
                        'n_passes': polish.get('n_passes'),
                    }
                )
        else:
            # Re-measure only; do not re-run wide-stage refine.
            for path in paths:
                meas = measure_hst_narrowband_residual_vs_refcat(
                    path, refcat_path, match_radius_arcsec=0.15
                )
                if not meas.get('ok'):
                    meas = measure_hst_narrowband_residual_vs_refcat(
                        path, refcat_path, match_radius_arcsec=0.25
                    )
                final_residuals.append(
                    {
                        'path': str(path),
                        'stage': 'final',
                        'ok': bool(
                            meas.get('ok')
                            and meas.get('residual_arcsec') is not None
                            and float(meas['residual_arcsec']) <= 0.12
                        ),
                        'n_match': meas.get('n_match'),
                        'residual_arcsec': meas.get('residual_arcsec'),
                        'n_passes': 0,
                    }
                )
        report['residuals'] = final_residuals

    res_ok = [
        float(r['residual_arcsec'])
        for r in report['residuals']
        if r.get('residual_arcsec') is not None and r.get('stage', 'final') == 'final'
    ]
    if not res_ok:
        res_ok = [
            float(r['residual_arcsec'])
            for r in report['residuals']
            if r.get('residual_arcsec') is not None
        ]
    # ~3 UVIS pixels; broadband is typically tighter (~0.05").
    report['ok'] = bool(res_ok) and max(res_ok) <= 0.12
    report['max_residual_arcsec'] = max(res_ok) if res_ok else None
    report['med_residual_arcsec'] = (
        float(sorted(res_ok)[len(res_ok) // 2]) if res_ok else None
    )
    return report


def polish_hst_narrowband_products(
    jhat_dir: str | Path,
    *,
    refcat: str | Path | None = None,
    abs_ref: str | Path | None = None,
    paths: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """
    Re-refine existing narrowband JHAT products onto L3 (post-hoc polish).

    Use after an earlier HST_REL bootstrap left ~arcsecond match residuals vs
    the sibling parent: this runs internal relative + abs retie + iterative
    L3 refine so residuals approach broadband quality.

    Parameters
    ----------
    jhat_dir : str or pathlib.Path
        JHAT product directory (also searched for ``l3_ref`` / abs ref).
    refcat, abs_ref : str or pathlib.Path, optional
        Override L3 phot catalog / deep abs image.
    paths : sequence of paths, optional
        Explicit JHAT products; default = all ``*_jhat.fits`` with
        ``ST123NAR`` / narrowband filter.

    Returns
    -------
    dict
        Per-visit/filter finalize reports under ``groups``.
    """
    from st123.utils.helpers import get_filter

    out = Path(jhat_dir).expanduser().resolve()
    refcat_path = Path(refcat).resolve() if refcat else find_hst_l3_refcat(out)
    abs_ref_path = Path(abs_ref).resolve() if abs_ref else find_hst_abs_ref_image(out)
    if refcat_path is not None and not Path(refcat_path).is_file():
        refcat_path = None
    if abs_ref_path is not None and not Path(abs_ref_path).is_file():
        abs_ref_path = None

    candidates: list[Path] = []
    if paths is not None:
        candidates = [Path(p).resolve() for p in paths if Path(p).is_file()]
    else:
        for path in sorted(out.glob('*_jhat.fits')):
            try:
                with as_datamodel(path).open(memmap=True) as hdul:
                    if hdul[0].header.get('ST123NAR'):
                        candidates.append(path.resolve())
                        continue
                if is_hst_narrowband_filter(get_filter(path)):
                    candidates.append(path.resolve())
            except Exception:
                continue

    by_key: dict[tuple[str, str], list[Path]] = {}
    for path in candidates:
        try:
            filt = str(get_filter(path)).lower()
        except Exception:
            continue
        if not is_hst_narrowband_filter(filt):
            continue
        by_key.setdefault((_hst_visit_key(path), filt), []).append(path)

    report: dict[str, Any] = {
        'ok': True,
        'refcat': str(refcat_path) if refcat_path else None,
        'abs_ref': str(abs_ref_path) if abs_ref_path else None,
        'n_frames': len(candidates),
        'groups': [],
    }
    if not by_key:
        report['ok'] = False
        report['error'] = 'no narrowband JHAT products found'
        return report

    for (visit, filt), group_paths in sorted(by_key.items()):
        uniq = sorted({p.resolve() for p in group_paths})
        log.info(
            'Polish HST narrowband visit=%s filter=%s n=%d refcat=%s',
            visit,
            filt,
            len(uniq),
            Path(refcat_path).name if refcat_path else 'none',
        )
        grp = finalize_hst_narrowband_group(
            uniq, abs_ref=abs_ref_path, refcat=refcat_path
        )
        grp['visit'] = visit
        grp['filter'] = filt
        report['groups'].append(grp)
        if not grp.get('ok'):
            report['ok'] = False
    return report


def recover_failed_hst_narrowbands(
    results: list[dict],
    outdir: str | Path,
    *,
    pipeline_fallback: bool = True,
    refcat: str | Path | None = None,
    abs_ref: str | Path | None = None,
) -> list[dict]:
    """
    Recover failed narrowband frames via HST_REL + L3 refine, else PIPELINE.

    Workflow per failed narrowband:
    1. Bootstrap HST_REL onto a broadband JHAT parent (large CRVAL shift).
    2. Iterative refine onto *refcat* (Gaia-anchored L3 phot) when provided.
    3. After all recoveries, visit/filter groups get internal relative
       harmonize + common absolute retie to *abs_ref* / *refcat*.
    4. PIPELINE copy only if relative+refine both fail.

    Mutates *results* in place for recovered rows and returns the same list.

    Parameters
    ----------
    results : list of dict
        Per-frame batch results from :func:`align_hst_raw_dir`.
    outdir : str or pathlib.Path
        JHAT output directory.
    pipeline_fallback : bool, optional
        When relative matching fails, write a pipeline-WCS JHAT so DOLPHOT
        still has a product.
    refcat : str or pathlib.Path, optional
        L3 / broadband phot catalog for iterative refine.
    abs_ref : str or pathlib.Path, optional
        Deep L3 image for group absolute retie (2-D hist).

    Returns
    -------
    list of dict
        The updated *results* list.
    """
    from st123.utils.helpers import get_filter

    out = Path(outdir).expanduser().resolve()
    refcat_path = Path(refcat).resolve() if refcat else None
    if refcat_path is not None and not refcat_path.is_file():
        refcat_path = None
    abs_ref_path = Path(abs_ref).resolve() if abs_ref else None
    if abs_ref_path is not None and not abs_ref_path.is_file():
        abs_ref_path = None

    ok_rows = [
        r
        for r in results
        if r.get('status') == 'ok' and r.get('outpath')
    ]
    recovered_nb: list[Path] = []
    for entry in results:
        if entry.get('status') == 'ok' and entry.get('outpath'):
            continue
        raw = Path(entry.get('path') or '')
        if not raw.is_file():
            continue
        try:
            filt = get_filter(raw)
        except Exception:
            continue
        if not is_hst_narrowband_filter(filt):
            continue

        parents = rank_hst_narrowband_parents(raw, ok_rows, max_parents=5)
        recovered: dict[str, Any] | None = None
        rel_errors: list[str] = []
        for parent in parents:
            log.info(
                'HST narrowband HST_REL: %s (%s) -> parent %s',
                raw.name,
                filt,
                parent.name,
            )
            recovered = align_hst_narrowband_relative(raw, parent, out)
            if recovered.get('ok'):
                break
            if recovered.get('error'):
                rel_errors.append(str(recovered['error']))
            log.warning(
                'HST narrowband HST_REL failed for %s: %s',
                raw.name,
                recovered.get('error'),
            )
        else:
            recovered = None

        if recovered is not None and recovered.get('ok'):
            jhat_path = Path(recovered['outpath'])
            residual = None
            n_match = recovered.get('n_match')
            if refcat_path is not None:
                polish = refine_hst_narrowband_to_refcat(jhat_path, refcat_path)
                if polish.get('ok'):
                    residual = polish.get('residual_arcsec')
                    n_match = polish.get('n_match')
                    # Keep ST123NAS as the large bootstrap offset; residual
                    # quality lives in ST123NRM (set by refine).
                    log.info(
                        'HST narrowband L3 refine ok %s residual=%.3f" (n=%s)',
                        raw.name,
                        float(residual or 0.0),
                        n_match,
                    )
                else:
                    log.warning(
                        'HST narrowband L3 refine weak for %s (n=%s residual=%s)',
                        raw.name,
                        polish.get('n_match'),
                        polish.get('residual_arcsec'),
                    )
                    residual = polish.get('residual_arcsec')
            entry['status'] = 'ok'
            entry['outpath'] = str(jhat_path)
            entry['error'] = None
            entry['align_mode'] = 'HST_REL'
            entry['aligned_to'] = (
                str(refcat_path)
                if refcat_path is not None
                else recovered.get('aligned_to')
            )
            entry['n_match'] = n_match
            # Quality metric: post-refine residual when available; else bootstrap.
            entry['residual_arcsec'] = residual
            entry['abs_arcsec'] = (
                residual
                if residual is not None
                else recovered.get('abs_arcsec')
            )
            ok_rows.append(entry)
            recovered_nb.append(jhat_path)
            continue

        if not pipeline_fallback:
            if rel_errors:
                entry['error'] = (
                    f'{entry.get("error") or "JHAT failed"}; '
                    + '; '.join(rel_errors[:3])
                )
            continue

        log.info(
            'HST narrowband PIPELINE fallback: %s (%s)',
            raw.name,
            filt,
        )
        pipe = align_hst_narrowband_pipeline_fallback(raw, out)
        entry['status'] = 'ok'
        entry['outpath'] = pipe['outpath']
        entry['align_mode'] = 'PIPELINE'
        entry['aligned_to'] = 'NA'
        entry['n_match'] = 0
        entry['abs_arcsec'] = None
        entry['residual_arcsec'] = None
        prior = entry.get('error')
        entry['error'] = None
        entry['warning'] = (
            f'PIPELINE WCS kept after JHAT/HST_REL failure'
            + (f' ({prior})' if prior else '')
        )
        ok_rows.append(entry)
        log.warning(
            'HST narrowband PIPELINE product written for %s (not science-grade abs)',
            raw.name,
        )

    # Visit/filter group finalize for all HST_REL narrowband products in this batch.
    nb_by_key: dict[tuple[str, str], list[Path]] = {}
    for entry in results:
        if entry.get('align_mode') != 'HST_REL' or not entry.get('outpath'):
            continue
        path = Path(entry['outpath'])
        if not path.is_file():
            continue
        try:
            filt = get_filter(path)
        except Exception:
            try:
                filt = get_filter(entry['path'])
            except Exception:
                filt = 'unknown'
        key = (_hst_visit_key(path), str(filt).lower())
        nb_by_key.setdefault(key, []).append(path)

    for (visit, filt), paths in nb_by_key.items():
        # Include any already-ok narrowbands of the same visit/filter.
        for entry in results:
            if entry.get('status') != 'ok' or not entry.get('outpath'):
                continue
            p = Path(entry['outpath'])
            if p in paths or not p.is_file():
                continue
            try:
                if str(get_filter(p)).lower() != filt:
                    continue
            except Exception:
                continue
            if _hst_visit_key(p) != visit:
                continue
            if not is_hst_narrowband_filter(filt):
                continue
            paths.append(p)
        uniq = sorted({p.resolve() for p in paths})
        if not uniq:
            continue
        log.info(
            'HST narrowband group finalize visit=%s filter=%s n=%d',
            visit,
            filt,
            len(uniq),
        )
        grp = finalize_hst_narrowband_group(
            uniq, abs_ref=abs_ref_path, refcat=refcat_path
        )
        if grp.get('med_residual_arcsec') is not None:
            log.info(
                'HST narrowband group %s/%s residual med=%.3f" max=%.3f" (ok=%s)',
                visit,
                filt,
                grp['med_residual_arcsec'],
                grp.get('max_residual_arcsec') or -1.0,
                grp.get('ok'),
            )
        # Refresh per-row residual metrics from headers / group report.
        res_by = {
            Path(r['path']).resolve(): r
            for r in grp.get('residuals') or []
            if r.get('path')
        }
        for entry in results:
            if not entry.get('outpath'):
                continue
            rp = Path(entry['outpath']).resolve()
            if rp in res_by and res_by[rp].get('residual_arcsec') is not None:
                entry['residual_arcsec'] = res_by[rp]['residual_arcsec']
                entry['n_match'] = res_by[rp].get('n_match')
                entry['abs_arcsec'] = res_by[rp]['residual_arcsec']
                entry['aligned_to'] = (
                    str(refcat_path) if refcat_path is not None else entry.get('aligned_to')
                )
    return results


def recover_failed_hst_visit_relative(
    results: list[dict],
    outdir: str | Path,
    *,
    pipeline_fallback: bool = True,
) -> list[dict]:
    """
    Recover remaining JHAT failures via sibling / pipeline WCS.

    Used for ``Only 0 objects pass the initial cut`` and other soft JHAT
    failures after narrowband recovery (clinic visit_relative path). Picks a
    same-visit OK JHAT donor when available, else any OK donor, else a pure
    pipeline-WCS copy when *pipeline_fallback* is True.
    """
    out = Path(outdir).expanduser().resolve()
    ok_jhats: list[Path] = []
    for entry in results:
        if entry.get('status') != 'ok' or not entry.get('outpath'):
            continue
        p = Path(entry['outpath'])
        if p.is_file():
            ok_jhats.append(p.resolve())

    for entry in results:
        if entry.get('status') == 'ok' and entry.get('outpath'):
            continue
        raw = Path(entry.get('path') or '')
        if not raw.is_file():
            continue
        # Bad EXPFLAG frames must never enter recovery.
        from st123.datamodels.hst import is_good_hst_expflag

        if not is_good_hst_expflag(raw, missing_ok=True):
            entry['status'] = 'skipped'
            entry['error'] = (
                f'EXPFLAG={read_expflag_safe(raw)}; excluded from align'
            )
            entry['outpath'] = None
            entry['align_mode'] = 'REJECTED_EXPFLAG'
            continue

        donor = _pick_healthy_sibling_donor(raw, ok_jhats)

        dra_deg = 0.0
        ddec_deg = 0.0
        method = 'pipeline_wcs'
        if donor is not None:
            donor_raw = _raw_sibling_for_jhat(donor)
            if donor_raw is not None:
                try:
                    dra_deg, ddec_deg = _jhat_minus_raw_sky_shift(donor, donor_raw)
                    method = 'copy_sibling_wcs'
                except Exception as exc:
                    log.warning(
                        'visit_relative: donor shift failed for %s (%s); '
                        'pipeline WCS',
                        donor.name,
                        exc,
                    )
                    method = 'pipeline_wcs'
                    dra_deg = 0.0
                    ddec_deg = 0.0
            else:
                method = 'pipeline_wcs'

        if method == 'pipeline_wcs' and not pipeline_fallback and donor is None:
            continue

        try:
            dest = write_hst_jhat_from_raw(raw, out)
        except Exception as exc:
            entry['error'] = (
                f'{entry.get("error") or "JHAT failed"}; '
                f'visit_relative write failed: {exc}'
            )
            continue

        restore_pipeline_relative_wcs_with_common_shift(
            [dest], dra_deg=float(dra_deg), ddec_deg=float(ddec_deg)
        )
        align_mode = 'HST_REL' if method == 'copy_sibling_wcs' else 'PIPELINE'
        try:
            write_hst_narrowband_provenance(
                dest,
                align_mode=align_mode,
                aligned_to=str(donor) if donor is not None else 'NA',
            )
            stamp_quality_headers(
                dest,
                align_mode=align_mode,
                catastrophic=False,
                quality_flag='JHAT_NO_SOURCES',
            )
        except Exception as exc:
            log.warning(
                'visit_relative: could not stamp %s: %s', dest.name, exc
            )

        prior = entry.get('error')
        entry['status'] = 'ok'
        entry['outpath'] = str(dest)
        entry['error'] = None
        entry['align_mode'] = align_mode
        entry['aligned_to'] = str(donor) if donor is not None else 'NA'
        entry['recover'] = {
            'method': method,
            'donor': None if donor is None else str(donor),
            'prior_error': prior,
        }
        ok_jhats.append(dest.resolve())
        log.info(
            'HST visit_relative recovered %s method=%s donor=%s',
            raw.name,
            method,
            None if donor is None else donor.name,
        )
    return results


def read_expflag_safe(path: str | Path) -> str:
    """Return EXPFLAG text for logging, or ``UNKNOWN``."""
    try:
        from st123.datamodels.hst import read_expflag

        flag = read_expflag(path)
        return str(flag or 'UNKNOWN')
    except Exception:
        return 'UNKNOWN'


def install_jhat_pandas_read_table_compat() -> None:
    """
    JHAT calls ``pandas.read_table(..., delim_whitespace=...)`` via pdastro.

    pandas 2.2+ removed ``delim_whitespace``; patch ``pd.read_table`` once per process.
    """
    try:
        import inspect

        import pandas as pd  # type: ignore

        sig = inspect.signature(pd.read_table)
        if 'delim_whitespace' not in sig.parameters and not hasattr(
            pd, '_st123_read_table_compat'
        ):
            _orig_read_table = pd.read_table

            def _read_table_compat(*args, delim_whitespace=None, **kwargs):
                kwargs.pop('delim_whitespace', None)
                if delim_whitespace:
                    kwargs.setdefault('sep', r'\s+')
                    return pd.read_csv(*args, **kwargs)
                return _orig_read_table(*args, **kwargs)

            pd.read_table = _read_table_compat  # type: ignore[assignment]
            pd._st123_read_table_compat = True  # type: ignore[attr-defined]
    except Exception:
        pass


def install_scipy_interp2d_compat() -> None:
    """
    Provide a minimal ``scipy.interpolate.interp2d`` shim via RectBivariateSpline.

    SciPy 1.14+ keeps an ``interp2d`` stub that raises ``NotImplementedError``;
    vendored JHAT still calls it in ``hst_get_ee_corr``. Idempotent.
    """
    try:
        import numpy as np
        import scipy.interpolate as si
    except Exception:
        return
    if getattr(si, '_st123_interp2d_shim', False):
        return

    # Detect a working legacy interp2d (pre-1.14). If construction succeeds,
    # leave SciPy alone.
    try:
        probe = si.interp2d([0.0, 1.0], [0.0, 1.0], [[0.0, 1.0], [1.0, 2.0]])
        _ = probe(0.5, 0.5)
        return
    except Exception:
        pass

    class _Interp2dCompat:
        def __init__(self, x, y, z, *args, **kwargs):
            x = np.asarray(x, dtype=float).ravel()
            y = np.asarray(y, dtype=float).ravel()
            z = np.asarray(z, dtype=float)
            # Match legacy interp2d: z shaped (len(y), len(x)).
            if z.ndim == 2 and z.shape == (len(x), len(y)):
                z = z.T
            xidx = np.argsort(x)
            yidx = np.argsort(y)
            xs = x[xidx]
            ys = y[yidx]
            zs = z[yidx][:, xidx]
            kx = int(min(3, max(1, len(xs) - 1)))
            ky = int(min(3, max(1, len(ys) - 1)))
            self._spline = si.RectBivariateSpline(xs, ys, zs, kx=kx, ky=ky)

        def __call__(self, x, y, *args, **kwargs):
            return np.asarray(self._spline(x, y), dtype=float)

    si.interp2d = _Interp2dCompat  # type: ignore[attr-defined]
    si._st123_interp2d_shim = True  # type: ignore[attr-defined]


def _jhat_ee_calibration_dir() -> str:
    base = os.environ.get('XDG_CACHE_HOME') or os.path.join(
        os.path.expanduser('~'), '.cache'
    )
    d = os.path.join(base, 'st123', 'jhat_ee')
    os.makedirs(d, exist_ok=True)
    return d


def _install_hst_get_ee_corr_patch(sjp: Any) -> None:
    """Replace ``hst_get_ee_corr`` with a SciPy-1.14-safe, cache-dir version."""
    if getattr(getattr(sjp, 'hst_get_ee_corr', None), '__name__', '') == _EE_PATCH_MARKER:
        return
    _orig = getattr(sjp, 'hst_get_ee_corr', None)

    def _hst_get_ee_corr_st123(ap, pxscale, filt, inst):
        try:
            import urllib.request

            import numpy as np
            import scipy
            from astropy.table import Table

            ee_base = _jhat_ee_calibration_dir()
            if str(inst).lower() == 'ir':
                ir_path = os.path.join(ee_base, 'ir_ee_corrections.csv')
                if not os.path.exists(ir_path):
                    urllib.request.urlretrieve(
                        'https://www.stsci.edu/files/live/sites/www/files/home/hst/'
                        'instrumentation/wfc3/data-analysis/photometric-calibration/'
                        'ir-encircled-energy/_documents/ir_ee_corrections.csv',
                        ir_path,
                    )
                ee = Table.read(ir_path, format='ascii')
                ee.rename_column('PIVOT', 'WAVELENGTH')
            else:
                uvis_path = os.path.join(ee_base, 'wfc3uvis2_aper_007_syn.csv')
                if not os.path.exists(uvis_path):
                    urllib.request.urlretrieve(
                        'https://www.stsci.edu/files/live/sites/www/files/home/hst/'
                        'instrumentation/wfc3/data-analysis/photometric-calibration/'
                        'uvis-encircled-energy/_documents/wfc3uvis2_aper_007_syn.csv',
                        uvis_path,
                    )
                ee = Table.read(uvis_path, format='ascii')
                if str(filt).upper() not in [str(x).upper() for x in ee['FILTER']]:
                    bohlin_path = os.path.join(ee_base, 'bohlin2016_wfc_ee-1.txt')
                    if not os.path.exists(bohlin_path):
                        urllib.request.urlretrieve(
                            'https://www.stsci.edu/files/live/sites/www/files/home/hst/'
                            'instrumentation/acs/data-analysis/aperture-corrections/'
                            '_documents/bohlin2016_wfc_ee-1.txt',
                            bohlin_path,
                        )
                    ee = Table.read(bohlin_path, format='ascii', data_start=1)
                    ee.rename_column('col1', 'FILTER')
                    ee['WAVELENGTH'] = [
                        float(x[1:-1]) * 10 if len(x) == 5 else float(x[1:-2]) * 10
                        for x in ee['FILTER']
                    ]
                    px_cols = [
                        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 20.0, 40.0
                    ]
                    n = 0
                    for col in list(ee.colnames):
                        if col in ('FILTER', 'WAVELENGTH'):
                            continue
                        ee.rename_column(col, '#' + str(pxscale * px_cols[n]))
                        n += 1

            filts = np.asarray(ee['FILTER'])
            ee.remove_column('FILTER')
            waves = np.asarray(ee['WAVELENGTH'], dtype=float)
            ee.remove_column('WAVELENGTH')
            colnames = list(ee.colnames)
            apps = np.asarray([float(x.split('#')[1]) for x in colnames], dtype=float)
            ee_arr = np.asarray(
                [np.asarray(ee[col], dtype=float) for col in colnames], dtype=float
            )
            aidx = np.argsort(apps)
            widx = np.argsort(waves)
            apps_s = apps[aidx]
            waves_s = waves[widx]
            ee_arr_s = ee_arr[aidx][:, widx]
            filts_s = filts[widx]
            if np.any(np.diff(waves_s) <= 0) or np.any(np.diff(apps_s) <= 0):
                return np.asarray([1.0], dtype=float)
            interp = scipy.interpolate.RectBivariateSpline(
                waves_s, apps_s, ee_arr_s.T
            )
            m = np.where(np.char.upper(filts_s.astype(str)) == str(filt).upper())[0]
            if m.size == 0:
                return np.asarray([1.0], dtype=float)
            filt_wave = float(waves_s[m[0]])
            return interp(filt_wave, float(ap) * float(pxscale)).flatten()
        except Exception:
            try:
                if _orig is not None:
                    return _orig(ap, pxscale, filt, inst)
            except Exception:
                pass
            import numpy as np

            return np.asarray([1.0], dtype=float)

    _hst_get_ee_corr_st123.__name__ = _EE_PATCH_MARKER
    try:
        sjp.hst_get_ee_corr = _hst_get_ee_corr_st123  # type: ignore[attr-defined]
    except Exception:
        pass


def _mjd_avg_from_primary(primaryhdr: Any) -> float | None:
    """Representative MJD: PRIMARY ``MJD-AVG``, else mid-exposure from EXPSTART/EXPTIME."""
    try:
        if 'MJD-AVG' in primaryhdr:
            return float(primaryhdr['MJD-AVG'])
    except Exception:
        pass
    try:
        if 'EXPSTART' in primaryhdr:
            start = float(primaryhdr['EXPSTART'])
            if 'EXPTIME' in primaryhdr:
                try:
                    return start + 0.5 * float(primaryhdr['EXPTIME']) / 86400.0
                except Exception:
                    pass
            if 'EXPEND' in primaryhdr:
                try:
                    return 0.5 * (start + float(primaryhdr['EXPEND']))
                except Exception:
                    pass
            return start
    except Exception:
        pass
    return None


def _ensure_jhat_scihdr_mjd_avg(primaryhdr: Any, scihdr: Any) -> None:
    """Inject ``MJD-AVG`` into the SCI header when missing (Gaia proper motion)."""
    try:
        if scihdr is None or 'MJD-AVG' in scihdr:
            return
    except Exception:
        return
    mjd = _mjd_avg_from_primary(primaryhdr)
    if mjd is None:
        return
    try:
        scihdr['MJD-AVG'] = (float(mjd), 'Representative MJD (mid-exposure, st123)')
    except Exception:
        return


def wfpc2_filter_key_and_name(primaryhdr: Any) -> tuple[str, str]:
    """
    Return ``(header_key, filter_string)`` for WFPC2 primary headers.

    Avoids ``'CLEAR' in FILTER1`` when ``FILTER1`` is not a string (JHAT bug).
    """
    for key in ('FILTNAM1', 'FILTNAM2', 'FILTER'):
        if key not in primaryhdr:
            continue
        raw = primaryhdr[key]
        if raw is None:
            continue
        s = str(raw).strip()
        if not s or s.upper() in ('N/A', 'NONE', ''):
            continue
        if s.upper() == 'CLEAR' and key.startswith('FILTNAM'):
            continue
        return key, s
    return 'FILTNAM1', 'CLEAR'


def _wfpc2_hst_photclass_load_image(
    self,
    imagename: str,
    imagetype: str | None = None,
    DNunits: bool = False,
    use_dq: bool = False,
    skip_preparing: bool = False,
) -> None:
    """Replacement for ``hst_photclass.load_image`` when ``INSTRUME`` is WFPC2."""
    from astropy.io import fits as fits_mod
    from astropy import wcs as wcs_mod

    self.imagename = imagename
    self.im = fits_mod.open(imagename)
    self.primaryhdr = self.im['PRIMARY'].header
    try:
        self.scihdr = self.im['SCI'].header
    except KeyError as exc:
        self.im.close()
        raise RuntimeError(
            f'JHAT WFPC2 patch: no SCI extension in {imagename!r} '
            '(expected MEF with at least one SCI HDU).'
        ) from exc

    self.NAXIS1 = self.scihdr['NAXIS1']
    self.NAXIS2 = self.scihdr['NAXIS2']
    self.instrument = str(self.primaryhdr.get('INSTRUME', 'WFPC2')).strip()
    _ensure_jhat_scihdr_mjd_avg(self.primaryhdr, self.scihdr)

    fk, fn = wfpc2_filter_key_and_name(self.primaryhdr)
    self.filterkey = fk
    self.filtername = fn

    ap_raw = self.primaryhdr.get('APERTURE', 'LARGE')
    ap = str(ap_raw).replace('-', '')
    if 'ACS' in self.instrument.upper():
        self.aperture = 'J' + ap
    else:
        self.aperture = 'I' + ap

    psf_scalar = self.psf_fwhm
    self.filters = {self.instrument: [self.filtername]}
    self.psf_fwhm = {self.instrument: [psf_scalar]}
    self.dict_utils = {}
    for instrument in self.filters:
        self.dict_utils[instrument.upper()] = {
            self.filters[instrument.upper()][i]: {
                'psf fwhm': self.psf_fwhm[instrument.upper()][i]
            }
            for i in range(len(self.filters[instrument]))
        }

    self.sci_wcs = wcs_mod.WCS(self.scihdr, self.im)
    try:
        self.err = self.im['ERR'].data
    except Exception:
        self.err = None
    self.pixel_scale = (
        wcs_mod.utils.proj_plane_pixel_scales(self.sci_wcs)[0]
        * self.sci_wcs.wcs.cunit[0].to('arcsec')
    )

    if getattr(self, 'verbose', False):
        log.info(
            'JHAT WFPC2 patch: instrument=%s filter=%s aperture=%s',
            self.instrument,
            self.filtername,
            self.aperture,
        )

    if imagetype is None:
        if re.search(
            r'flt\.fits$|flc\.fits$|tweakregstep\.fits$|assignwcsstep\.fits$',
            imagename,
            re.I,
        ):
            self.imagetype = 'flc'
        elif re.search(r'drz\.fits$|drc\.fits$', imagename, re.I):
            self.imagetype = 'drz'
        elif re.search(r'c0m\.fits$', imagename, re.I):
            self.imagetype = 'wfpc2_c0m'
        else:
            self.im.close()
            raise RuntimeError(
                f'JHAT WFPC2 patch: unknown image type for file {imagename!r}'
            )
        # Skip ACS/WFC3 PAM / AstroDrizzle: use direct SCI data.
        self.pipeline_level = 3
        self.do_driz = False
    else:
        self.imagetype = imagetype
        self.pipeline_level = 3
        self.do_driz = False

    if not skip_preparing:
        (self.data, self.mask) = self.prepare_image(
            self.im['SCI'].data,
            self.im['SCI'].header,
            self.do_driz,
        )


def _install_match_refcat_bounds_patch(sjp: Any) -> None:
    """
    Retry ``match_refcat`` with expanded image bounds for HST when the first
    pass finds no in-bounds Gaia sources (common for poorly WCS'd WFPC2).
    """
    marker = '_match_refcat_st123'
    cur = getattr(sjp.hst_photclass, 'match_refcat', None)
    if not callable(cur) or getattr(cur, '__name__', '') == marker:
        return
    _orig = cur

    def _match_refcat_st123(self, *args, **kwargs):
        out = _orig(self, *args, **kwargs)
        try:
            tel = str(getattr(self, 'primaryhdr', {}).get('TELESCOP', '')).strip().upper()
        except Exception:
            tel = ''
        if tel != 'HST':
            return out
        if out not in (0, None):
            return out
        try:
            kw = dict(kwargs)
            kw['borderpadding'] = -10000
            kw.setdefault('max_sep', 5.0)
            return _orig(self, *args, **kw)
        except Exception:
            return out

    _match_refcat_st123.__name__ = marker
    sjp.hst_photclass.match_refcat = _match_refcat_st123  # type: ignore[assignment]


def ensure_wfpc2_jhat_patch() -> None:
    """
    Replace ``jhat.simple_jwst_phot.hst_photclass.load_image`` with a WFPC2-safe
    wrapper (idempotent; safe if ``jhat`` is re-imported).

    Also installs SciPy ``interp2d`` / EE-correction shims needed on SciPy >=1.14,
    a tolerant HST ``match_refcat`` retry for poor initial WCS, and the
    Gaia Vizier-primary / ESA-TAP-fallback patch.
    """
    install_scipy_interp2d_compat()
    from st123.stages.alignment.gaia_catalog import install_jhat_gaia_vizier_patch

    install_jhat_gaia_vizier_patch()
    import jhat.simple_jwst_phot as sjp

    _install_hst_get_ee_corr_patch(sjp)
    _install_match_refcat_bounds_patch(sjp)

    cur = sjp.hst_photclass.load_image
    if getattr(cur, '__name__', '') == _PATCH_MARKER:
        return

    _orig_load_image = cur

    def load_image_st123_wfpc2(
        self,
        imagename: str,
        imagetype: str | None = None,
        DNunits: bool = False,
        use_dq: bool = False,
        skip_preparing: bool = False,
    ) -> None:
        from astropy.io import fits as fits_mod

        try:
            ph = fits_mod.getheader(imagename, 0)
        except Exception:
            return _orig_load_image(
                self,
                imagename,
                imagetype,
                DNunits,
                use_dq,
                skip_preparing,
            )
        inst = str(ph.get('INSTRUME', '')).strip().upper()
        if inst != 'WFPC2':
            # Avoid internal AstroDrizzle for multi-chip HST FLC/FLT (unstable
            # in some environments). Load with skip_preparing, force do_driz
            # off, then prepare SCI ourselves.
            out = _orig_load_image(
                self,
                imagename,
                imagetype,
                DNunits,
                use_dq,
                True,  # skip_preparing
            )
            _ensure_jhat_scihdr_mjd_avg(
                getattr(self, 'primaryhdr', ph), getattr(self, 'scihdr', None)
            )
            tel = str(getattr(self, 'primaryhdr', ph).get('TELESCOP', '')).strip().upper()
            if tel == 'HST' and hasattr(self, 'do_driz'):
                self.do_driz = False
            if not skip_preparing:
                dq = None
                if use_dq:
                    try:
                        dq = self.im['DQ'].data  # type: ignore[attr-defined]
                    except Exception:
                        dq = None
                area = None
                try:
                    from stsci.skypac import pamutils  # type: ignore

                    area = pamutils.pam_from_file(
                        self.imagename, ('sci', 1), self.imagename + '_pam.fits'
                    )
                except Exception:
                    area = None
                data_original = self.im['SCI'].data  # type: ignore[attr-defined]
                imhdr = self.im['SCI'].header  # type: ignore[attr-defined]
                (self.data, self.mask) = self.prepare_image(  # type: ignore[attr-defined]
                    data_original,
                    imhdr,
                    area=area,
                    dq=dq,
                )
            return out
        return _wfpc2_hst_photclass_load_image(
            self,
            imagename,
            imagetype,
            DNunits,
            use_dq,
            skip_preparing,
        )

    load_image_st123_wfpc2.__name__ = _PATCH_MARKER
    sjp.hst_photclass.load_image = load_image_st123_wfpc2
    log.debug('Applied JHAT hst_photclass.load_image WFPC2 monkey-patch')
    ensure_hst_rshift_fitgeometry_patch()


def ensure_hst_rshift_fitgeometry_patch() -> None:
    """
    Force ``fitgeometry='rshift'`` and ``minobj=3`` on JHAT TweakReg for HST.

    Patches whatever ``jhat`` is importable (site-packages or vendored), so
    WFPC2 ``do_driz=True`` no longer falls into upstream's ``general`` fit.
    """
    try:
        from jhat.st_wcs_align import st_wcs_align
    except ImportError:
        return
    cur = st_wcs_align.run_align2refcat
    if getattr(cur, '_st123_hst_rshift', False):
        return
    _orig = cur

    def run_align2refcat_st123(self, *args, **kwargs):
        # Intercept TweakRegStep instances created inside _orig by wrapping
        # the class __setattr__ / post-init via a temporary subclass hook.
        try:
            from jwst.tweakreg.tweakreg_step import TweakRegStep
        except Exception:
            return _orig(self, *args, **kwargs)

        _real_call = TweakRegStep.__call__

        def _call_force_rshift(step_self, *a, **k):
            tel = str(getattr(self, 'telescope', '') or '').lower()
            if tel == 'hst' or int(getattr(step_self, 'pipeline_level', 2) or 2) == 2:
                try:
                    step_self.fitgeometry = 'rshift'
                except Exception:
                    pass
                try:
                    step_self.minobj = 3
                except Exception:
                    pass
            return _real_call(step_self, *a, **k)

        TweakRegStep.__call__ = _call_force_rshift  # type: ignore[method-assign]
        try:
            return _orig(self, *args, **kwargs)
        finally:
            TweakRegStep.__call__ = _real_call  # type: ignore[method-assign]

    run_align2refcat_st123._st123_hst_rshift = True  # type: ignore[attr-defined]
    st_wcs_align.run_align2refcat = run_align2refcat_st123  # type: ignore[assignment]
    log.debug('Applied JHAT HST rshift/minobj monkey-patch')


def _jhat_hst_output_path(image: str | Path, outdir: str | Path) -> Path:
    """Expected JHAT HST product path (``*_jhat.fits``)."""
    base = os.path.basename(os.fspath(image))
    short = re.sub(r'_([a-zA-Z0-9]+)\.fits$', '_jhat.fits', base)
    if short == base:
        stem = re.sub(r'\.fits$', '', base, flags=re.I)
        short = f'{stem}_jhat.fits'
    return Path(outdir) / short


def hst_jhat_product_is_readable(path: str | Path) -> bool:
    """
    True when *path* is a usable JHAT MEF (SCI present, FITS verifies).

    Truncated / partially-written products still expose INSTRUME/FILTER on
    the primary header, so filter grouping must not trust that alone.
    """
    from astropy.io import fits

    p = Path(path)
    if not p.is_file() or p.stat().st_size < 1000:
        return False
    try:
        with fits.open(p, memmap=False) as hdul:
            hdul.verify('exception')
            if not _sci_hdu_indices(hdul):
                return False
            # Touch SCI data so truncated files fail closed.
            for i in _sci_hdu_indices(hdul):
                data = hdul[i].data
                if data is None or getattr(data, 'ndim', 0) < 2:
                    return False
                _ = data.shape
    except Exception:
        return False
    return True


def quarantine_unreadable_hst_jhat(path: str | Path) -> Path | None:
    """
    Rename an unreadable ``*_jhat.fits`` to ``*.fits.corrupt``.

    Returns the quarantine path, or None when the file is readable / missing.
    """
    p = Path(path).expanduser().resolve()
    if not p.is_file() or hst_jhat_product_is_readable(p):
        return None
    dest = p.with_name(p.name + '.corrupt')
    n = 1
    while dest.exists():
        dest = p.with_name(f'{p.name}.corrupt.{n}')
        n += 1
    try:
        p.rename(dest)
    except OSError as exc:
        log.warning('Could not quarantine unreadable JHAT %s: %s', p.name, exc)
        return None
    log.warning(
        'Quarantined unreadable JHAT product %s -> %s',
        p.name,
        dest.name,
    )
    return dest


def _recover_jhat_product(image: str | Path, outdir: str | Path) -> Path | None:
    """
    Locate / normalize JHAT products when tweakreg writes ``*_tweakregstep.fits``.

    Upstream JHAT renames ``{stem}_tweakregstep.fits`` -> ``{stem}_jhat.fits``, but
    tweakreg-hack often emits ``{inputstem}_tweakregstep.fits`` (e.g.
    ``iey902sdq_flc_tweakregstep.fits``), which the rename misses.
    """
    image_path = Path(image)
    out = Path(outdir)
    expected = _jhat_hst_output_path(image_path, out)
    if expected.is_file():
        return expected

    full_stem = re.sub(r'\.fits$', '', image_path.name, flags=re.I)
    short_stem = re.sub(r'_([a-zA-Z0-9]+)$', '', full_stem)
    candidates = [
        out / f'{full_stem}_tweakregstep.fits',
        out / f'{short_stem}_tweakregstep.fits',
        out / f'{full_stem}_jhat.fits',
        out / f'{short_stem}_jhat.fits',
    ]
    for cand in candidates:
        if not cand.is_file():
            continue
        if cand.resolve() != expected.resolve():
            if expected.exists():
                expected.unlink()
            cand.rename(expected)
        return expected

    # Last resort: newest matching tweakreg / jhat product for this root.
    globs = sorted(
        list(out.glob(f'{short_stem}*tweakregstep.fits'))
        + list(out.glob(f'{short_stem}*_jhat.fits')),
        key=lambda p: p.stat().st_mtime,
    )
    if globs:
        cand = globs[-1]
        if cand.resolve() != expected.resolve():
            if expected.exists():
                expected.unlink()
            cand.rename(expected)
        return expected
    return None


_WCS_COPY_KEYS = (
    'WCSAXES', 'CRPIX1', 'CRPIX2', 'CRVAL1', 'CRVAL2',
    'CTYPE1', 'CTYPE2', 'CUNIT1', 'CUNIT2',
    'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2',
    'PC1_1', 'PC1_2', 'PC2_1', 'PC2_2',
    'CDELT1', 'CDELT2', 'CROTA2',
    'LONPOLE', 'LATPOLE', 'RADESYS', 'EQUINOX',
    'WCSNAME', 'ORIENTAT',
)
_SIP_KEY_RE = re.compile(r'^(?:A|B|AP|BP)_(?:ORDER|\d+_\d+)$')
_TWEAKREG_PRIMARY_DROP = frozenset(
    {
        'S_TWKREG',
        'DATAMODL',
        'CAL_VCS',
        'ASDF_FH',
    }
)


def _is_sip_or_wcs_key(key: str) -> bool:
    """True for FITS WCS / SIP cards that JHAT may rewrite."""
    k = str(key or '').upper()
    if k in _WCS_COPY_KEYS:
        return True
    return bool(_SIP_KEY_RE.match(k))


def _jhat_product_needs_mef_rebake(jhat_path: Path, raw_path: Path) -> bool:
    """
    True when the JHAT product lost calibrated MEF structure.

    Tweakreg's asdf write path can strip WFPC2 group keywords (``DETECTOR``,
    ...) from SCI2+ and attach an ``ASDF`` / ``MultiSlitModel`` payload.
    """
    try:
        with as_datamodel(jhat_path).open(memmap=True) as jhat_hdul:
            if any(str(getattr(hdu, 'name', '') or '').upper() == 'ASDF' for hdu in jhat_hdul):
                return True
            prim = jhat_hdul[0].header
            if str(prim.get('DATAMODL') or '').strip():
                return True
            if str(prim.get('S_TWKREG') or '').strip():
                return True
            jhat_idxs = _sci_hdu_indices(jhat_hdul)
            with as_datamodel(raw_path).open(memmap=True) as raw_hdul:
                raw_idxs = _sci_hdu_indices(raw_hdul)
                n = min(len(jhat_idxs), len(raw_idxs))
                for k in range(n):
                    raw_det = raw_hdul[raw_idxs[k]].header.get('DETECTOR')
                    jhat_det = jhat_hdul[jhat_idxs[k]].header.get('DETECTOR')
                    if raw_det is not None and jhat_det is None:
                        return True
                    if (
                        raw_det is not None
                        and jhat_det is not None
                        and str(raw_det) != str(jhat_det)
                    ):
                        return True
                    # Stripped SCI headers are WCS-only (~40 cards vs ~100+).
                    if len(jhat_hdul[jhat_idxs[k]].header) < 0.5 * max(
                        len(raw_hdul[raw_idxs[k]].header), 1
                    ):
                        return True
    except Exception as exc:
        log.warning(
            'Could not inspect JHAT MEF %s for rebake: %s',
            Path(jhat_path).name,
            exc,
        )
        return False
    return False


def rebake_hst_jhat_from_calibrated_raw(
    jhat_path: str | Path,
    raw_path: str | Path,
    *,
    force: bool = False,
) -> bool:
    """
    Rewrite a JHAT product as the calibrated raw MEF with aligned sky only.

    Keeps every original extension / group keyword (``DETECTOR``, IDC/SIP
    distortion cards, photometry cards, ...) bit-identical to *raw_path*, and
    updates only ``CRVAL1`` / ``CRVAL2`` from the JHAT/tweakreg sky solution.
    Drops ASDF / ``MultiSlitModel`` baggage from the destructive tweakreg write.

    Returns
    -------
    bool
        True when the file was rewritten.
    """
    import numpy as np
    from astropy.io import fits as fits_mod

    dest = Path(jhat_path).expanduser().resolve()
    src = Path(raw_path).expanduser().resolve()
    if not dest.is_file() or not src.is_file():
        return False
    if not force and not _jhat_product_needs_mef_rebake(dest, src):
        return False

    with fits_mod.open(dest, memmap=True) as aligned_hdul:
        aligned_idxs = _sci_hdu_indices(aligned_hdul)
        aligned_crvals: list[tuple[float, float]] = []
        for idx in aligned_idxs:
            hdr = aligned_hdul[idx].header
            aligned_crvals.append(
                (float(hdr['CRVAL1']), float(hdr['CRVAL2']))
            )
        aligned_primary = aligned_hdul[0].header.copy()

    with fits_mod.open(src, memmap=False) as raw_hdul:
        out_hdul = fits_mod.HDUList([hdu.copy() for hdu in raw_hdul])

    raw_idxs = _sci_hdu_indices(out_hdul)
    n = min(len(raw_idxs), len(aligned_crvals))
    # Apply the aligned sky as a pure CRVAL translation so CD / SIP / IDC
    # cards stay exactly as in the calibrated raw.
    for k in range(n):
        hdr = out_hdul[raw_idxs[k]].header
        ra1, dec1 = aligned_crvals[k]
        ra0 = float(hdr['CRVAL1'])
        dec0 = float(hdr['CRVAL2'])
        # Prefer a single measured shift from SCI1 when chips share a rigid
        # translation; fall back to per-SCI CRVAL copy.
        if k == 0:
            dra0 = ra1 - ra0
            ddec0 = dec1 - dec0
        # Use the common shift when it matches this chip to ~1 mas; else
        # take the chip's own aligned CRVAL (rare non-rigid case).
        trial_ra = ra0 + dra0
        trial_dec = dec0 + ddec0
        if (
            abs((trial_ra - ra1) * 3600.0 * np.cos(np.radians(dec1))) < 0.001
            and abs((trial_dec - dec1) * 3600.0) < 0.001
        ):
            hdr['CRVAL1'] = trial_ra
            hdr['CRVAL2'] = trial_dec
        else:
            hdr['CRVAL1'] = ra1
            hdr['CRVAL2'] = dec1

    prim = out_hdul[0].header
    for key in _TWEAKREG_PRIMARY_DROP:
        if key in prim:
            del prim[key]
    for key in (
        'ALGNMODE',
        'ALGNTO',
        'ST123WPR',
        'ST123DRA',
        'ST123DDE',
        'ST123NUP',
        'ST123SCI',
        'ST123ALG',
        'ST123RAD',
        'ST123NSR',
        'ST123DSP',
    ):
        if key in aligned_primary and key not in prim:
            prim[key] = aligned_primary[key]
    prim['FILENAME'] = dest.name
    prim['ST123RBK'] = (
        True,
        'st123: JHAT rebaked from calibrated raw + CRVAL',
    )

    keep = [
        hdu
        for hdu in out_hdul
        if str(getattr(hdu, 'name', '') or '').upper() != 'ASDF'
    ]
    out_hdul = fits_mod.HDUList(keep)
    tmp = dest.with_suffix(dest.suffix + '.rebake_tmp')
    try:
        out_hdul.writeto(tmp, overwrite=True)
        tmp.replace(dest)
    finally:
        if tmp.is_file() and tmp != dest:
            try:
                tmp.unlink()
            except OSError:
                pass
    log.info(
        'Rebaked JHAT MEF %s from calibrated raw %s (CRVAL only, full extensions)',
        dest.name,
        src.name,
    )
    return True


def _sci_hdu_indices(hdul) -> list[int]:
    """Return indices of 2-D SCI (or first science) HDUs in *hdul*."""
    out: list[int] = []
    for i, hdu in enumerate(hdul):
        if getattr(hdu, 'name', '') == 'SCI' and hdu.data is not None:
            if getattr(hdu.data, 'ndim', 0) >= 2:
                out.append(i)
    return out


def measure_sci_sky_translation(
    wcs_before,
    wcs_after,
    shape: tuple[int, int],
    *,
    ngrid: int = 5,
    margin: int = 50,
) -> tuple[float, float]:
    """
    Median sky translation (DeltaRA, DeltaDec) in degrees from *wcs_before* -> *wcs_after*.

    Samples a grid of detector pixels and differences the world coordinates.
    """
    import numpy as np

    ny, nx = int(shape[0]), int(shape[1])
    m = min(int(margin), nx // 4, ny // 4)
    xs = np.linspace(m, nx - 1 - m, int(ngrid))
    ys = np.linspace(m, ny - 1 - m, int(ngrid))
    xx, yy = np.meshgrid(xs, ys)
    ra0, dec0 = wcs_before.pixel_to_world_values(xx, yy)
    ra1, dec1 = wcs_after.pixel_to_world_values(xx, yy)
    # Handle RA wrap near 0/360.
    dra = (np.asarray(ra1, dtype=float) - np.asarray(ra0, dtype=float) + 180.0) % 360.0 - 180.0
    ddec = np.asarray(dec1, dtype=float) - np.asarray(dec0, dtype=float)
    return float(np.median(dra)), float(np.median(ddec))


def apply_sky_translation_to_sci(
    hdul,
    dra_deg: float,
    ddec_deg: float,
    *,
    sci_indices: list[int] | None = None,
    comment: str = 'st123: multi-SCI JHAT sky',
) -> int:
    """Add (DeltaRA, DeltaDec) in degrees to ``CRVAL`` of selected SCI HDUs. Returns count."""
    idxs = sci_indices if sci_indices is not None else _sci_hdu_indices(hdul)
    n = 0
    for i in idxs:
        hdr = hdul[i].header
        if 'CRVAL1' not in hdr or 'CRVAL2' not in hdr:
            continue
        hdr['CRVAL1'] = (
            float(hdr['CRVAL1']) + float(dra_deg),
            f'{comment} dRA',
        )
        hdr['CRVAL2'] = (
            float(hdr['CRVAL2']) + float(ddec_deg),
            f'{comment} dDec',
        )
        n += 1
    return n


# Pre-drizzle internal alignment: frames in one coadd must agree better than this.
# Defaults track the shared JWST/HST 50 mas gate (sparse soft-fallback 80 mas).
HST_INTERNAL_ALIGN_MAX_ARCSEC = FRAME_INTERNAL_TOL_ARCSEC
# Level-3 coadds (different filters / instruments) should agree to this.
HST_L3_ALIGN_MAX_ARCSEC = FRAME_ABS_TOL_ARCSEC
# Soft L3 ceiling used for mosaic warnings (not a hard drizzle gate).
HST_L3_SOFT_ALIGN_MAX_ARCSEC = FRAME_L3_SOFT_TOL_ARCSEC
# Absolute tie search radius for 2-D offset histograms (handles ~arcsec pipeline errors).
HST_ABS_OFFSET_MAX_ARCSEC = 5.0
# When a 2dhist solution is sparse or dispersed, search these larger radii
# in order. 30" covers pipeline WCS errors such as sn2017bzb F606W (~7")
# and SN 2014cx F606W (~25"). Larger errors stay on the catastrophic
# smooth-peak / xcorr path.
HST_2DHIST_RADIUS_LADDER_ARCSEC = (5.0, 10.0, 20.0, 30.0)
HST_2DHIST_MAX_RADIUS_ARCSEC = 30.0
# Sources inside this radius of the peak are the alignment set.
HST_2DHIST_INLIER_ARCSEC = 0.30
# Stop widening once this many detections agree and their scatter is tight.
HST_2DHIST_MIN_SOURCES = 12
HST_2DHIST_MAX_DISPERSION_ARCSEC = 0.15
# Hard ceiling on L3-unify *applied* sky shifts. Measurement may search
# farther (catastrophic recovery QA), but smooth_peak / image_xcorr locks
# above this are treated as false nucleus-on-star solutions unless a
# corroborating multi_peak star-field shift agrees. Shared-stamp mosaics
# refuse any apply above this regardless of method.
HST_L3_UNIFY_APPLY_MAX_ARCSEC = HST_ABS_OFFSET_MAX_ARCSEC
# Sparse-match soft internal/abs tolerance (legacy 80 mas).
HST_SPARSE_ALIGN_MAX_ARCSEC = FRAME_SPARSE_TOL_ARCSEC


def histogram_sky_offset(
    dra_arcsec,
    ddec_arcsec,
    *,
    max_offset_arcsec: float,
    bin_arcsec: float = 0.1,
    min_peak: int = 8,
    exclude_zero_arcsec: float = 0.35,
    source_index=None,
) -> dict[str, Any]:
    """
    Peak of a 2-D histogram of (dRA, dDec) in arcsec.

    Prefers a dominant outer peak so a ~1-5" coherent offset is not lost to
    chance pairs near zero. Returns ``ok``, ``dra_arcsec``, ``ddec_arcsec``,
    ``abs_arcsec``, ``peak_count``.

    ``n_sources`` is the number of distinct detections inside the peak
    window (pair count when ``source_index`` is omitted). ``dispersion_arcsec``
    is the robust scatter of those sources about the peak. ``excess`` is
    ``n_sources`` minus the count expected from a uniform pair field, so a
    wider search that only adds chance pairs does not look better.
    """
    import numpy as np

    stats: dict[str, Any] = {
        'ok': False,
        'method': '2dhist',
        'n_pairs': 0,
        'peak_count': 0,
        'n_sources': 0,
        'dispersion_arcsec': None,
        'background': 0.0,
        'excess': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
        'peak_mode': None,
        'peak_core': 0,
        'peak_outer': 0,
        'search_radius_arcsec': float(max_offset_arcsec),
    }
    dra = np.asarray(dra_arcsec, dtype=float)
    ddec = np.asarray(ddec_arcsec, dtype=float)
    idx = None if source_index is None else np.asarray(source_index)
    good = np.isfinite(dra) & np.isfinite(ddec)
    dra = dra[good]
    ddec = ddec[good]
    if idx is not None:
        idx = idx[good]
    stats['n_pairs'] = int(dra.size)
    if dra.size < int(min_peak):
        return stats
    rmax = float(max_offset_arcsec)
    bins = np.arange(-rmax, rmax + float(bin_arcsec), float(bin_arcsec))
    if len(bins) < 4:
        return stats
    hist, xe, ye = np.histogram2d(dra, ddec, bins=[bins, bins])
    cx = 0.5 * (xe[:-1] + xe[1:])
    cy = 0.5 * (ye[:-1] + ye[1:])
    xx, yy = np.meshgrid(cx, cy, indexing='ij')
    hist_use = hist.copy()
    core = np.hypot(xx, yy) < float(exclude_zero_arcsec)
    peak_core = int(hist[core].max(initial=0)) if bool(np.any(core)) else 0
    peak_outer = int(hist[~core].max(initial=0)) if bool(np.any(~core)) else 0
    stats['peak_core'] = peak_core
    stats['peak_outer'] = peak_outer
    if peak_outer >= int(min_peak) and peak_outer > peak_core:
        hist_use[core] = 0
        stats['peak_mode'] = 'outer'
    else:
        stats['peak_mode'] = 'core' if peak_core >= peak_outer else 'global'
    iy, ix = np.unravel_index(int(np.argmax(hist_use)), hist_use.shape)
    peak = int(hist_use[iy, ix])
    if peak < int(min_peak):
        iy, ix = np.unravel_index(int(np.argmax(hist)), hist.shape)
        peak = int(hist[iy, ix])
        stats['peak_mode'] = 'global_fallback'
        if peak < int(min_peak):
            return stats
    dra_as = float(cx[iy])
    ddec_as = float(cy[ix])
    window = max(2.5 * float(bin_arcsec), float(HST_2DHIST_INLIER_ARCSEC))
    near = np.hypot(dra - dra_as, ddec - ddec_as) < window
    if int(np.count_nonzero(near)) >= int(min_peak):
        dra_as = float(np.median(dra[near]))
        ddec_as = float(np.median(ddec[near]))
        near = np.hypot(dra - dra_as, ddec - ddec_as) < window
        peak = int(np.count_nonzero(near))
    if idx is not None and int(np.count_nonzero(near)):
        n_sources = int(np.unique(idx[near]).size)
    else:
        n_sources = int(np.count_nonzero(near))
    if int(np.count_nonzero(near)) >= 3:
        def _mad_std(values: np.ndarray) -> float:
            med = float(np.median(values))
            return float(1.4826 * np.median(np.abs(values - med)))

        dispersion = float(np.hypot(_mad_std(dra[near]), _mad_std(ddec[near])))
    else:
        dispersion = None
    search_area = max((2.0 * float(max_offset_arcsec)) ** 2, 1e-6)
    inlier_area = float(np.pi * window * window)
    background = float(dra.size) * inlier_area / search_area
    excess = float(n_sources) - background
    stats.update(
        {
            'ok': True,
            'peak_count': peak,
            'n_sources': n_sources,
            'dispersion_arcsec': dispersion,
            'background': background,
            'excess': excess,
            'dra_arcsec': dra_as,
            'ddec_arcsec': ddec_as,
            'abs_arcsec': float(np.hypot(dra_as, ddec_as)),
        }
    )
    return stats


def _2dhist_quality_good(stats: Mapping[str, Any]) -> bool:
    """True when enough detections agree inside a tight peak."""
    import math

    if not stats.get('ok'):
        return False
    n_sources = int(stats.get('n_sources') or 0)
    dispersion = stats.get('dispersion_arcsec')
    if dispersion is None:
        return False
    background = float(stats.get('background') or 0.0)
    excess = float(stats.get('excess') or 0.0)
    significance = max(8.0, 3.0 * math.sqrt(max(background, 1.0)))
    return (
        n_sources >= int(HST_2DHIST_MIN_SOURCES)
        and float(dispersion) <= float(HST_2DHIST_MAX_DISPERSION_ARCSEC)
        and excess >= significance
    )


def _joint_pair_weight(stats: Mapping[str, Any]) -> float | None:
    """Inverse-variance weight for one frame pair, or None to leave it out.

    A pair with a real peak still votes when it is too dispersed to be
    called a good stop. Weight is ``n_sources / dispersion**2`` so a tight
    pair of fewer stars outranks a broad clump.
    """
    if not stats.get('ok'):
        return None
    n_sources = int(stats.get('n_sources') or 0)
    dispersion = stats.get('dispersion_arcsec')
    if n_sources < 4 or dispersion is None:
        return None
    disp = float(dispersion)
    if disp > 0.5:
        return None
    if float(stats.get('abs_arcsec') or 0.0) > float(HST_ABS_OFFSET_MAX_ARCSEC):
        return None
    return float(n_sources) / max(disp, 0.02) ** 2


def _2dhist_quality_better(new: Mapping[str, Any], old: Mapping[str, Any]) -> bool:
    """
    Prefer more excess over the chance background, then more sources,
    then a smaller scatter. A wider window full of chance pairs loses.
    """
    new_excess = float(new.get('excess') or 0.0)
    old_excess = float(old.get('excess') or 0.0)
    if new_excess > old_excess + 1.0:
        return True
    if old_excess > new_excess + 1.0:
        return False
    new_n = int(new.get('n_sources') or 0)
    old_n = int(old.get('n_sources') or 0)
    if new_n != old_n:
        return new_n > old_n
    new_disp = new.get('dispersion_arcsec')
    old_disp = old.get('dispersion_arcsec')
    new_disp_f = 999.0 if new_disp is None else float(new_disp)
    old_disp_f = 999.0 if old_disp is None else float(old_disp)
    return new_disp_f < old_disp_f


def _2dhist_search_radii(start_arcsec: float) -> list[float]:
    """Start radius, then each larger ladder radius up to the ceiling."""
    start = max(float(start_arcsec), 0.5)
    radii = [start]
    for radius in HST_2DHIST_RADIUS_LADDER_ARCSEC:
        if float(radius) > start + 1e-3 and float(radius) <= float(
            HST_2DHIST_MAX_RADIUS_ARCSEC
        ) + 1e-6:
            radii.append(float(radius))
    return radii


def select_2dhist_offset(
    dra_arcsec,
    ddec_arcsec,
    *,
    start_arcsec: float,
    source_index=None,
    bin_arcsec: float = 0.1,
    min_peak: int = 4,
    exclude_zero_arcsec: float = 0.35,
) -> dict[str, Any]:
    """
    All-pairs 2dhist, widening the radius while the solution is poor.

    ``dra_arcsec`` / ``ddec_arcsec`` must already include pairs out to the
    largest radius that may be tried. The first radius is ``start_arcsec``.
    A solution that already has many tight sources is kept: a larger window
    is only tried when the count is low or the scatter is high, and it
    replaces the current solution only when the excess of agreeing sources
    improves.
    """
    import numpy as np

    dra = np.asarray(dra_arcsec, dtype=float)
    ddec = np.asarray(ddec_arcsec, dtype=float)
    idx = None if source_index is None else np.asarray(source_index)
    best: dict[str, Any] | None = None
    for radius in _2dhist_search_radii(start_arcsec):
        keep = (np.abs(dra) <= radius) & (np.abs(ddec) <= radius)
        stats = histogram_sky_offset(
            dra[keep],
            ddec[keep],
            max_offset_arcsec=radius,
            bin_arcsec=bin_arcsec,
            min_peak=min_peak,
            exclude_zero_arcsec=exclude_zero_arcsec,
            source_index=None if idx is None else idx[keep],
        )
        stats['search_radius_arcsec'] = float(radius)
        if not stats.get('ok'):
            continue
        if best is None or _2dhist_quality_better(stats, best):
            best = stats
        if _2dhist_quality_good(stats):
            break
    if best is None:
        return {
            'ok': False,
            'method': '2dhist',
            'n_pairs': int(dra.size),
            'peak_count': 0,
            'n_sources': 0,
            'dispersion_arcsec': None,
            'excess': 0.0,
            'dra_arcsec': 0.0,
            'ddec_arcsec': 0.0,
            'abs_arcsec': 0.0,
            'search_radius_arcsec': float(start_arcsec),
        }
    return best


def _sky_offset_pairs_arcsec(
    c_img,
    c_ref,
    max_offset_arcsec: float,
    *,
    all_pairs: bool = True,
):
    """
    Return ``(dra_arcsec, ddec_arcsec, dec0_deg)`` for img-ref pairs.

    ``dra_arcsec`` is ``(img - ref) * cos(Dec)``. All-pairs
    (``search_around_sky``) is required to recover a coherent 1-5"
    translation: nearest-neighbour matching inside a wide radius prefers
    chance close pairs and hides the true peak (SN 2014cx F606W).
    """
    import numpy as np
    from astropy.coordinates import search_around_sky
    import astropy.units as u

    empty = np.asarray([], dtype=float)
    n_img = int(len(c_img))
    n_ref = int(len(c_ref))
    if n_img == 0 or n_ref == 0:
        return empty, empty, 0.0
    rmax = float(max_offset_arcsec) * u.arcsec
    if all_pairs:
        idx_img, idx_ref, _, _ = search_around_sky(c_img, c_ref, rmax)
        if idx_img.size:
            dra = (c_img.ra[idx_img] - c_ref.ra[idx_ref]).to(u.deg).value
            ddec = (c_img.dec[idx_img] - c_ref.dec[idx_ref]).to(u.deg).value
            dec0 = float(np.median(c_img.dec[idx_img].deg))
            cosdec = float(np.cos(np.radians(dec0)))
            dra_as = np.asarray(dra, dtype=float) * 3600.0 * cosdec
            ddec_as = np.asarray(ddec, dtype=float) * 3600.0
            return dra_as, ddec_as, dec0
        return empty, empty, 0.0
    idx, sep, _ = c_img.match_to_catalog_sky(c_ref)
    good = sep.arcsec < float(max_offset_arcsec)
    if not np.any(good):
        return empty, empty, 0.0
    dra = (c_img.ra[good] - c_ref.ra[idx[good]]).to(u.deg).value
    ddec = (c_img.dec[good] - c_ref.dec[idx[good]]).to(u.deg).value
    dec0 = float(np.median(c_img.dec[good].deg))
    cosdec = float(np.cos(np.radians(dec0)))
    dra_as = np.asarray(dra, dtype=float) * 3600.0 * cosdec
    ddec_as = np.asarray(ddec, dtype=float) * 3600.0
    return dra_as, ddec_as, dec0


def _sky_offset_pair_samples(c_img, c_ref, max_offset_arcsec: float) -> dict[str, Any]:
    """All-pairs img-ref offsets plus the image-source index of each pair."""
    import numpy as np
    from astropy.coordinates import search_around_sky
    import astropy.units as u

    empty = {
        'dra': np.asarray([], dtype=float),
        'ddec': np.asarray([], dtype=float),
        'dec0': 0.0,
        'idx_img': np.asarray([], dtype=int),
    }
    if int(len(c_img)) == 0 or int(len(c_ref)) == 0:
        return empty
    idx_img, idx_ref, _, _ = search_around_sky(
        c_img, c_ref, float(max_offset_arcsec) * u.arcsec
    )
    if int(idx_img.size) == 0:
        return empty
    dra = (c_img.ra[idx_img] - c_ref.ra[idx_ref]).to(u.deg).value
    ddec = (c_img.dec[idx_img] - c_ref.dec[idx_ref]).to(u.deg).value
    dec0 = float(np.median(c_img.dec[idx_img].deg))
    cosdec = float(np.cos(np.radians(dec0)))
    return {
        'dra': np.asarray(dra, dtype=float) * 3600.0 * cosdec,
        'ddec': np.asarray(ddec, dtype=float) * 3600.0,
        'dec0': dec0,
        'idx_img': np.asarray(idx_img, dtype=int),
    }


def _pack_2dhist_offset(hist: Mapping[str, Any], dec0: float) -> dict[str, Any]:
    """Attach degree deltas to a histogram solution. ``hist`` is img - ref."""
    import numpy as np

    stats: dict[str, Any] = {
        'ok': False,
        'method': '2dhist',
        'n_pairs': int(hist.get('n_pairs') or 0),
        'peak_count': int(hist.get('peak_count') or 0),
        'n_sources': int(hist.get('n_sources') or 0),
        'dispersion_arcsec': hist.get('dispersion_arcsec'),
        'background': float(hist.get('background') or 0.0),
        'excess': float(hist.get('excess') or 0.0),
        'search_radius_arcsec': hist.get('search_radius_arcsec'),
        'peak_mode': hist.get('peak_mode'),
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
    }
    if not hist.get('ok'):
        return stats
    dra_as = float(hist['dra_arcsec'])
    ddec_as = float(hist['ddec_arcsec'])
    cos_dec = float(np.cos(np.radians(float(dec0))))
    if abs(cos_dec) < 1e-6:
        cos_dec = 1e-6
    stats.update(
        {
            'ok': True,
            'dra_deg': dra_as / (3600.0 * cos_dec),
            'ddec_deg': ddec_as / 3600.0,
            'dra_arcsec': dra_as,
            'ddec_arcsec': ddec_as,
            'abs_arcsec': float(hist.get('abs_arcsec') or 0.0),
        }
    )
    return stats


def _fft_xcorr_shift_pixels(ref, img):
    """
    Return ``(dy, dx, peak)`` that shifts *img* onto *ref* via padded FFT.

    Both arrays must be the same shape. Padding avoids wrap-around aliases
    on offsets up to the cutout size (NGC 337 / SN 2014cx F606W).
    """
    import numpy as np
    from numpy.fft import fft2, ifft2

    a = np.asarray(ref, dtype=float)
    b = np.asarray(img, dtype=float)
    ny, nx = a.shape
    py, px = 2 * int(ny), 2 * int(nx)
    pa = np.zeros((py, px), dtype=float)
    pb = np.zeros((py, px), dtype=float)
    pa[:ny, :nx] = a
    pb[:ny, :nx] = b
    corr = np.fft.fftshift(np.real(ifft2(fft2(pa) * np.conj(fft2(pb)))))
    peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
    cy, cx = int(py // 2), int(px // 2)
    dy = int(peak[0] - cy)
    dx = int(peak[1] - cx)
    return dy, dx, float(corr[peak])


def _smoothed_sci_peak_sky(
    path: str | Path,
    *,
    smooth_pix: float = 20.0,
    edge_pix: int = 40,
    sci_ext: int | None = None,
) -> dict[str, Any] | None:
    """Brightest Gaussian-smoothed SCI peak and its sky coordinate."""
    peaks = _smoothed_sci_peaks_sky(
        path,
        n_peaks=1,
        smooth_pix=smooth_pix,
        edge_pix=edge_pix,
        sci_ext=sci_ext,
    )
    return peaks[0] if peaks else None


def _sky_offset_between_peaks(
    img_peak: Mapping[str, Any],
    ref_peak: Mapping[str, Any],
) -> dict[str, Any]:
    """Return ``img - ref`` sky offset dict for two smoothed-peak records."""
    import numpy as np

    dra = (float(img_peak['ra']) - float(ref_peak['ra']) + 180.0) % 360.0 - 180.0
    ddec = float(img_peak['dec']) - float(ref_peak['dec'])
    dec0 = 0.5 * (float(img_peak['dec']) + float(ref_peak['dec']))
    cosdec = float(np.cos(np.radians(dec0)))
    dra_as = float(dra) * 3600.0 * cosdec
    ddec_as = float(ddec) * 3600.0
    return {
        'ok': True,
        'method': 'smooth_peak',
        'n_match': 1,
        'peak_count': 1,
        'dra_deg': float(dra),
        'ddec_deg': float(ddec),
        'dra_arcsec': dra_as,
        'ddec_arcsec': ddec_as,
        'abs_arcsec': float(np.hypot(dra_as, ddec_as)),
        'sci_ext': img_peak.get('sci_ext'),
        'img_peak': {
            'x': img_peak.get('x'),
            'y': img_peak.get('y'),
            'peak': img_peak.get('peak'),
        },
        'ref_peak': {
            'x': ref_peak.get('x'),
            'y': ref_peak.get('y'),
            'peak': ref_peak.get('peak'),
        },
    }


def _smoothed_sci_peaks_sky(
    path: str | Path,
    *,
    n_peaks: int = 8,
    smooth_pix: float = 20.0,
    edge_pix: int = 40,
    excl_radius: int = 80,
    sci_ext: int | None = None,
) -> list[dict[str, Any]]:
    """
    Brightest Gaussian-smoothed SCI peaks (descending) with exclusion zones.

    Used to recover translations when the single brightest peak is a false
    lock -- e.g. sn2021dbg ACS F814W SW star lands on the F555W NE star
    pixel while the true NE/SW pair shares a ~27-32" offset.
    """
    import numpy as np
    from astropy.wcs import WCS
    from scipy.ndimage import gaussian_filter

    img = Path(path).expanduser().resolve()
    if not img.is_file() or int(n_peaks) < 1:
        return []
    best_ext: list[dict[str, Any]] = []
    best_peak0 = -1.0
    try:
        with as_datamodel(img).open(memmap=True) as hdul:
            idxs = _sci_hdu_indices(hdul)
            if sci_ext is not None:
                idxs = [i for i in idxs if int(i) == int(sci_ext)]
            for sci_i in idxs:
                data = np.nan_to_num(np.asarray(hdul[sci_i].data, dtype=float), nan=0.0)
                if data.ndim > 2:
                    data = data[0]
                if data.ndim != 2 or min(data.shape) < 8:
                    continue
                sm = gaussian_filter(data, float(smooth_pix))
                ny, nx = sm.shape
                e = int(edge_pix)
                work = sm.copy()
                if e > 0 and ny > 2 * e and nx > 2 * e:
                    work[:e, :] = -np.inf
                    work[-e:, :] = -np.inf
                    work[:, :e] = -np.inf
                    work[:, -e:] = -np.inf
                wcs = WCS(hdul[sci_i].header, hdul, naxis=2)
                found: list[dict[str, Any]] = []
                rad = max(int(excl_radius), 8)
                peak0 = None
                for _ in range(int(n_peaks)):
                    if not np.isfinite(work).any():
                        break
                    y, x = np.unravel_index(int(np.argmax(work)), work.shape)
                    peak = float(sm[int(y), int(x)])
                    if not np.isfinite(peak) or peak <= 0.0:
                        break
                    # Drop noise sidelobes so chance pairs do not swamp the
                    # coherent star-field translation (synthetic + UV).
                    if peak0 is None:
                        peak0 = peak
                    elif peak < 0.05 * float(peak0):
                        break
                    ra, dec = wcs.pixel_to_world_values(float(x), float(y))
                    found.append(
                        {
                            'sci_ext': int(sci_i),
                            'x': int(x),
                            'y': int(y),
                            'peak': peak,
                            'ra': float(ra),
                            'dec': float(dec),
                        }
                    )
                    y0 = max(0, int(y) - rad)
                    y1 = min(ny, int(y) + rad + 1)
                    x0 = max(0, int(x) - rad)
                    x1 = min(nx, int(x) + rad + 1)
                    work[y0:y1, x0:x1] = -np.inf
                if found and float(found[0]['peak']) > best_peak0:
                    best_peak0 = float(found[0]['peak'])
                    best_ext = found
    except Exception:
        return []
    return best_ext


def _count_colocated_smoothed_peaks(
    path_a: str | Path,
    path_b: str | Path,
    *,
    tol_arcsec: float = FRAME_L3_IMAGE_OFFSET_TOL_ARCSEC,
    n_peaks: int = 8,
) -> int:
    """How many top-N smoothed peaks in *path_a* have a neighbor in *path_b*."""
    import numpy as np
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    pa = _smoothed_sci_peaks_sky(path_a, n_peaks=n_peaks)
    pb = _smoothed_sci_peaks_sky(path_b, n_peaks=n_peaks)
    if not pa or not pb:
        return 0
    ca = SkyCoord(
        [p['ra'] for p in pa] * u.deg, [p['dec'] for p in pa] * u.deg
    )
    cb = SkyCoord(
        [p['ra'] for p in pb] * u.deg, [p['dec'] for p in pb] * u.deg
    )
    n = 0
    for i in range(len(ca)):
        sep = ca[i].separation(cb).arcsec
        if float(np.min(sep)) <= float(tol_arcsec):
            n += 1
    return int(n)


def measure_hst_sky_offset_multi_peak(
    path_img: str | Path,
    path_ref: str | Path,
    *,
    max_offset_arcsec: float = FRAME_CATASTROPHIC_RECOVER_MAX_ARCSEC,
    n_peaks: int = 8,
    min_peak: int = 2,
    # 1" bins avoid splitting equal translations across bin edges when WCS
    # projection adds ~1e-4" differences between star pairs.
    bin_arcsec: float = 1.0,
    exclude_zero_arcsec: float = 0.5,
    smooth_pix: float = 20.0,
    edge_pix: int = 40,
    excl_radius: int = 80,
    sci_ext: int | None = None,
) -> dict[str, Any]:
    """
    Sky offset from a 2-D histogram of smoothed-peak pairings.

    Single-peak comparison false-locks when different stars coincide on a
    shared stamp (sn2021dbg F555W NE vs F814W SW). Pairing the top-N
    smoothed peaks recovers the coherent star-field translation.
    Returns ``img - ref`` (east/north arcsec).
    """
    import numpy as np

    stats: dict[str, Any] = {
        'ok': False,
        'method': 'multi_peak',
        'n_match': 0,
        'peak_count': 0,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
    }
    img_peaks = _smoothed_sci_peaks_sky(
        path_img,
        n_peaks=n_peaks,
        smooth_pix=smooth_pix,
        edge_pix=edge_pix,
        excl_radius=excl_radius,
        sci_ext=sci_ext,
    )
    ref_peaks = _smoothed_sci_peaks_sky(
        path_ref,
        n_peaks=n_peaks,
        smooth_pix=smooth_pix,
        edge_pix=edge_pix,
        excl_radius=excl_radius,
    )
    if len(img_peaks) < 1 or len(ref_peaks) < 1:
        stats['error'] = 'no smoothed peaks'
        return stats
    dra_list: list[float] = []
    ddec_list: list[float] = []
    for ip in img_peaks:
        for rp in ref_peaks:
            dra = (float(ip['ra']) - float(rp['ra']) + 180.0) % 360.0 - 180.0
            ddec = float(ip['dec']) - float(rp['dec'])
            dec0 = 0.5 * (float(ip['dec']) + float(rp['dec']))
            cosdec = float(np.cos(np.radians(dec0)))
            dra_as = float(dra) * 3600.0 * cosdec
            ddec_as = float(ddec) * 3600.0
            if float(np.hypot(dra_as, ddec_as)) > float(max_offset_arcsec):
                continue
            dra_list.append(dra_as)
            ddec_list.append(ddec_as)
    stats['n_pairs'] = len(dra_list)
    if len(dra_list) < int(min_peak):
        stats['error'] = 'too few peak pairs'
        return stats
    dra_a = np.asarray(dra_list, dtype=float)
    ddec_a = np.asarray(ddec_list, dtype=float)
    # Neighbor voting (not a fixed 2-D histogram): WCS projection can put
    # equal translations on opposite sides of a bin edge (~1e-4"), which
    # would otherwise leave peak_outer=1 for a real 2-star match.
    tol = max(float(bin_arcsec), 0.5)
    n = int(dra_a.size)
    counts = np.zeros(n, dtype=int)
    for i in range(n):
        counts[i] = int(
            np.count_nonzero(
                np.hypot(dra_a - dra_a[i], ddec_a - ddec_a[i]) < tol
            )
        )
    abs_each = np.hypot(dra_a, ddec_a)
    core_mask = abs_each < float(exclude_zero_arcsec)
    peak_core = int(counts[core_mask].max(initial=0)) if bool(np.any(core_mask)) else 0
    peak_outer = (
        int(counts[~core_mask].max(initial=0)) if bool(np.any(~core_mask)) else 0
    )
    # Prefer a coherent outer translation when it is competitive with the
    # chance core (false single-star lock at 0"). Allow a 1-vote near-tie so
    # sn2020mmz-class (core=8, outer=7) does not hide a real few-arcsec
    # field shift; unify still corroborates with image_xcorr.
    if (
        peak_outer >= int(min_peak)
        and peak_outer >= max(int(peak_core) - 1, int(min_peak))
    ):
        use_mask = ~core_mask
        stats['peak_mode'] = 'outer'
        peak = peak_outer
    else:
        use_mask = np.ones(n, dtype=bool)
        stats['peak_mode'] = 'core' if peak_core > peak_outer else 'global'
        peak = int(counts.max(initial=0))
    if peak < int(min_peak):
        stats['error'] = 'peak below min'
        stats['peak_core'] = peak_core
        stats['peak_outer'] = peak_outer
        return stats
    # Seed from the densest allowed pair, then median-refine neighbors.
    use_counts = np.where(use_mask, counts, -1)
    seed = int(np.argmax(use_counts))
    near = np.hypot(dra_a - dra_a[seed], ddec_a - ddec_a[seed]) < tol
    if not bool(np.any(near & use_mask)):
        near = use_mask & (counts == peak)
    dra_as = float(np.median(dra_a[near]))
    ddec_as = float(np.median(ddec_a[near]))
    peak = int(np.count_nonzero(near))
    abs_as = float(np.hypot(dra_as, ddec_as))
    dec0 = float(np.mean([p['dec'] for p in img_peaks[:3]]))
    cosdec = float(np.cos(np.radians(dec0)))
    stats.update(
        {
            'ok': True,
            'n_match': peak,
            'peak_count': peak,
            'peak_core': peak_core,
            'peak_outer': peak_outer,
            'n_img_peaks': len(img_peaks),
            'n_ref_peaks': len(ref_peaks),
            'dra_arcsec': dra_as,
            'ddec_arcsec': ddec_as,
            'abs_arcsec': abs_as,
            'dra_deg': (dra_as / (3600.0 * cosdec)) if cosdec else 0.0,
            'ddec_deg': ddec_as / 3600.0,
            'img_peaks': [
                {'x': p['x'], 'y': p['y'], 'peak': p['peak']} for p in img_peaks[:5]
            ],
            'ref_peaks': [
                {'x': p['x'], 'y': p['y'], 'peak': p['peak']} for p in ref_peaks[:5]
            ],
        }
    )
    return stats


def measure_hst_sky_offset_smooth_peak(
    path_img: str | Path,
    path_ref: str | Path,
    *,
    max_offset_arcsec: float = FRAME_CATASTROPHIC_RECOVER_MAX_ARCSEC,
    smooth_pix: float = 20.0,
    edge_pix: int = 40,
    sci_ext: int | None = None,
) -> dict[str, Any]:
    """
    Sky offset of *path_img* vs *path_ref* from smoothed-SCI galaxy peaks.

    Catalog 2-D histograms and small-cutout FFT miss tens-of-arcsec
    translations on a shared stamp (SN 2014cx F606W is 25" west and 6"
    north of F555W after a false ~69" FFT lock; pipeline WCS placed the
    nucleus ~65" off). The brightest smoothed peak is the galaxy
    nucleus; the sky difference is the CRVAL correction.

    Returns ``img - ref`` (east/north arcsec); add ``-dra/-ddec`` to
    *path_img* CRVAL to place it on *path_ref*.
    """
    import numpy as np

    stats: dict[str, Any] = {
        'ok': False,
        'method': 'smooth_peak',
        'n_match': 1,
        'peak_count': 1,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
    }
    img_p = _smoothed_sci_peak_sky(
        path_img, smooth_pix=smooth_pix, edge_pix=edge_pix, sci_ext=sci_ext
    )
    ref_p = _smoothed_sci_peak_sky(
        path_ref, smooth_pix=smooth_pix, edge_pix=edge_pix
    )
    if img_p is None or ref_p is None:
        stats['error'] = 'no smoothed peak'
        return stats
    dra = (float(img_p['ra']) - float(ref_p['ra']) + 180.0) % 360.0 - 180.0
    ddec = float(img_p['dec']) - float(ref_p['dec'])
    dec0 = 0.5 * (float(img_p['dec']) + float(ref_p['dec']))
    cosdec = float(np.cos(np.radians(dec0)))
    dra_as = float(dra) * 3600.0 * cosdec
    ddec_as = float(ddec) * 3600.0
    abs_as = float(np.hypot(dra_as, ddec_as))
    stats['dra_deg'] = float(dra)
    stats['ddec_deg'] = float(ddec)
    stats['dra_arcsec'] = dra_as
    stats['ddec_arcsec'] = ddec_as
    stats['abs_arcsec'] = abs_as
    stats['sci_ext'] = img_p.get('sci_ext')
    stats['img_peak'] = {'x': img_p['x'], 'y': img_p['y'], 'peak': img_p['peak']}
    stats['ref_peak'] = {'x': ref_p['x'], 'y': ref_p['y'], 'peak': ref_p['peak']}
    if abs_as > float(max_offset_arcsec):
        stats['error'] = 'offset exceeds search'
        return stats
    stats['ok'] = True
    return stats


# Process-local hub cutout cache for catastrophic image_xcorr (key -> dict).
_HUB_XCORR_CUTOUT_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def _hub_xcorr_cutout(
    ref_path: Path,
    *,
    cutout_pix: int,
    max_offset_arcsec: float,
) -> dict[str, Any] | None:
    """Load / cache the abs-ref nucleus cutout used by image_xcorr."""
    import numpy as np
    from astropy.nddata import Cutout2D
    from astropy.wcs import WCS

    try:
        mtime = ref_path.stat().st_mtime_ns
    except OSError:
        mtime = 0
    key = (
        str(ref_path),
        int(mtime),
        int(cutout_pix),
        round(float(max_offset_arcsec), 3),
    )
    cached = _HUB_XCORR_CUTOUT_CACHE.get(key)
    if cached is not None:
        return cached
    with as_datamodel(ref_path).open(memmap=True, sanitize=False) as hdul:
        ridx = _sci_hdu_indices(hdul)
        if not ridx:
            return None
        ref = np.asarray(hdul[ridx[0]].data, dtype=float)
        rwcs = WCS(hdul[ridx[0]].header, hdul, naxis=2)
    sm = np.nan_to_num(ref, nan=0.0)
    step = 8
    coarse = sm[::step, ::step]
    iy, ix = np.unravel_index(int(np.argmax(coarse)), coarse.shape)
    cy, cx = int(iy * step), int(ix * step)
    pixscale = float(
        np.sqrt(np.abs(np.linalg.det(rwcs.pixel_scale_matrix)))
    ) * 3600.0
    if pixscale <= 0:
        pixscale = 0.05
    need = int(2.2 * float(max_offset_arcsec) / pixscale) + 80
    cut_n = int(max(int(cutout_pix), need))
    cut_n = int(min(cut_n, max(int(ref.shape[0]), int(ref.shape[1]))))
    cut = Cutout2D(
        ref, (cx, cy), cut_n, wcs=rwcs, mode='partial', fill_value=0
    )
    a = np.nan_to_num(cut.data, nan=0.0)
    out = {
        'cut_wcs': cut.wcs,
        'a': a,
        'shape': a.shape,
        'cx': cx,
        'cy': cy,
        'pixscale': pixscale,
    }
    _HUB_XCORR_CUTOUT_CACHE[key] = out
    return out


def measure_hst_sky_offset_image_xcorr(
    path_img: str | Path,
    path_ref: str | Path,
    *,
    cutout_pix: int = 360,
    max_offset_arcsec: float = FRAME_CATASTROPHIC_RECOVER_MAX_ARCSEC,
    sci_ext: int | None = None,
) -> dict[str, Any]:
    """
    Translational offset of *path_img* vs *path_ref* from galaxy-cutout FFT.

    Catalog 2-D histograms fail on NGC 337: detections are galaxy knots, not
    Gaia stars. Cross-correlating a nucleus cutout against an already-aligned
    hub coadd recovers the CRVAL shift. Returns ``img - ref``; add
    ``-dra/-ddec`` to *path_img* CRVAL to place it on *path_ref*.
    """
    import numpy as np
    from astropy.wcs import WCS
    from reproject import reproject_interp

    stats: dict[str, Any] = {
        'ok': False,
        'method': 'image_xcorr',
        'n_match': 0,
        'peak_count': 0,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
    }
    img_path = Path(path_img).expanduser().resolve()
    ref_path = Path(path_ref).expanduser().resolve()
    if not img_path.is_file() or not ref_path.is_file():
        stats['error'] = 'missing image or abs_ref'
        return stats
    try:
        hub = _hub_xcorr_cutout(
            ref_path,
            cutout_pix=int(cutout_pix),
            max_offset_arcsec=float(max_offset_arcsec),
        )
        if hub is None:
            stats['error'] = 'no SCI in abs_ref'
            return stats
        a = hub['a']
        cut_wcs = hub['cut_wcs']
        shape_out = hub['shape']
        candidates: list[dict[str, Any]] = []
        with as_datamodel(img_path).open(memmap=True) as hdul:
            idxs = _sci_hdu_indices(hdul)
            if sci_ext is not None:
                idxs = [i for i in idxs if int(i) == int(sci_ext)]
            for sci_i in idxs:
                data = np.asarray(hdul[sci_i].data, dtype=float)
                iwcs = WCS(hdul[sci_i].header, hdul, naxis=2)
                reproj, fp = reproject_interp(
                    (data, iwcs), cut_wcs, shape_out=shape_out
                )
                b = np.nan_to_num(np.asarray(reproj, dtype=float), nan=0.0)
                m = (np.asarray(fp) > 0.5) & (a > 0) & (b > 0)
                if int(np.count_nonzero(m)) < 2000:
                    continue
                thr = float(np.percentile(a[m], 70))
                mask = m & (a > thr)
                ny, nx = a.shape
                r = max(int(min(ny, nx) * 0.12), 24)
                inner = np.zeros_like(mask)
                inner[ny // 2 - r : ny // 2 + r, nx // 2 - r : nx // 2 + r] = True
                n_inner = int(np.count_nonzero(mask & inner))
                n_mask = int(np.count_nonzero(mask))
                if n_mask < 200:
                    continue
                aa = np.where(mask, a - float(np.mean(a[mask])), 0.0)
                bb = np.where(m, b - float(np.mean(b[m])), 0.0)
                dy, dx, peak = _fft_xcorr_shift_pixels(aa, bb)
                pixscale = float(
                    np.sqrt(np.abs(np.linalg.det(cut_wcs.pixel_scale_matrix)))
                ) * 3600.0
                abs_px = float(np.hypot(dx, dy))
                abs_as = abs_px * pixscale
                if abs_as > float(max_offset_arcsec):
                    continue
                x0, y0 = nx / 2.0, ny / 2.0
                ra0, dec0 = cut_wcs.pixel_to_world_values(x0, y0)
                ra1, dec1 = cut_wcs.pixel_to_world_values(x0 + dx, y0 + dy)
                # Pixel shift of the reprojected image on the hub grid. The
                # CRVAL correction that aligned SN 2014cx F606W is +this sky
                # delta, so img-ref (apply negative) is the opposite.
                s_ra = (float(ra1) - float(ra0)) * 3600.0 * float(
                    np.cos(np.radians(float(dec0)))
                )
                s_dec = (float(dec1) - float(dec0)) * 3600.0
                cand = {
                    'ok': True,
                    'method': 'image_xcorr',
                    'sci_ext': int(sci_i),
                    'n_match': n_mask,
                    'peak_count': n_inner,
                    'n_inner': n_inner,
                    'dx': int(dx),
                    'dy': int(dy),
                    'corr': float(peak),
                    'dra_arcsec': -s_ra,
                    'ddec_arcsec': -s_dec,
                    'abs_arcsec': float(np.hypot(s_ra, s_dec)),
                    'dra_deg': (-s_ra / (3600.0 * float(np.cos(np.radians(float(dec0))))))
                    if np.cos(np.radians(float(dec0)))
                    else 0.0,
                    'ddec_deg': -s_dec / 3600.0,
                }
                candidates.append(cand)
        if candidates:
            candidates.sort(key=lambda c: (float(c['abs_arcsec']), -int(c['n_inner'])))
            stats['candidates'] = candidates
            stats.update(candidates[0])
    except Exception as exc:
        stats['error'] = f'{type(exc).__name__}: {exc}'
    return stats


def arbitrate_hst_l3_sky_offset(
    peak: dict[str, Any] | None,
    multi: dict[str, Any] | None,
    xcorr: dict[str, Any] | None,
    *,
    image_tol: float = FRAME_L3_IMAGE_OFFSET_TOL_ARCSEC,
    agree_arcsec: float = 1.5,
) -> dict[str, Any]:
    """
    Choose which L3 sky-offset measure to apply (unify) / trust.

    ``validate_hst_coadds_alignment`` can fail on ``image_xcorr`` after
    ``multi_peak`` reports locked; unify must use the same arbiter or it
    stops at a false multi_peak=0 (sn2020mmz F555W/F814W).

    Precedence:
    - If multi claims a large shift while smooth_peak is locked, require
      image_xcorr corroboration (reject sn2020mmz-class false multi).
    - If multi looks locked but image_xcorr is large, trust image_xcorr.
    - If smooth and multi both large, prefer multi (sn2021dbg-class).
    - Large smooth alone (e.g. UV) needs xcorr agreement when available.
    """
    peak = dict(peak or {})
    multi = dict(multi or {})
    xcorr = dict(xcorr or {})
    tol = float(image_tol)
    agree = float(agree_arcsec)

    def _as(d: dict[str, Any]) -> float | None:
        v = d.get('abs_arcsec')
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def _ok_large(d: dict[str, Any]) -> bool:
        a = _as(d)
        return bool(d.get('ok')) and a is not None and a > tol

    def _ok_locked(d: dict[str, Any]) -> bool:
        a = _as(d)
        return bool(d.get('ok')) and a is not None and a <= tol

    def _agree(a: float, b: float) -> bool:
        return abs(float(a) - float(b)) <= agree

    def _with_method(d: dict[str, Any], method: str) -> dict[str, Any]:
        out = dict(d)
        out['ok'] = True
        out['method'] = method
        return out

    peak_as = _as(peak)
    multi_as = _as(multi)
    xc_as = _as(xcorr)

    # Multi claims a real field shift.
    if _ok_large(multi) and multi_as is not None:
        if peak_as is not None and peak_as <= tol:
            # Nuclei locked: multi may be wrong-star pairings (sn2020mmz) or
            # a true sn2021dbg star-field shift. Image xcorr is the arbiter.
            if _ok_locked(xcorr):
                out = dict(peak) if peak_as is not None else dict(multi)
                out['ok'] = True
                out['method'] = 'smooth_peak' if peak.get('ok') else 'multi_rejected'
                out['abs_arcsec'] = float(peak_as if peak_as is not None else 0.0)
                out['dra_arcsec'] = float(peak.get('dra_arcsec') or 0.0)
                out['ddec_arcsec'] = float(peak.get('ddec_arcsec') or 0.0)
                out['dra_deg'] = float(peak.get('dra_deg') or 0.0)
                out['ddec_deg'] = float(peak.get('ddec_deg') or 0.0)
                out['arbiter'] = 'xcorr_rejects_multi'
                return out
            if _ok_large(xcorr) and xc_as is not None:
                if _agree(multi_as, xc_as):
                    out = _with_method(multi, 'multi_peak')
                    out['arbiter'] = 'multi_xcorr_agree'
                    return out
                out = _with_method(xcorr, 'image_xcorr')
                out['arbiter'] = 'xcorr_over_multi'
                return out
            # No usable xcorr: keep prior multi-peak behavior (sn2021dbg).
            out = _with_method(multi, 'multi_peak')
            out['arbiter'] = 'multi_no_xcorr'
            return out
        out = _with_method(multi, 'multi_peak')
        out['arbiter'] = 'multi_large'
        return out

    # Smooth peak large (UV / catastrophic WCS).
    if peak_as is not None and peak_as > tol:
        if _ok_locked(multi):
            if _ok_large(xcorr) and xc_as is not None:
                out = _with_method(xcorr, 'image_xcorr')
                out['arbiter'] = 'xcorr_over_false_multi_lock'
                return out
            out = _with_method(multi, 'multi_peak')
            out['arbiter'] = 'multi_locks_smooth'
            return out
        if _ok_large(xcorr) and xc_as is not None:
            if _agree(peak_as, xc_as):
                out = _with_method(peak, 'smooth_peak')
                out['arbiter'] = 'smooth_xcorr_agree'
                return out
            out = _with_method(xcorr, 'image_xcorr')
            out['arbiter'] = 'xcorr_over_smooth'
            return out
        if _ok_locked(xcorr):
            out = {
                'ok': True,
                'method': 'image_xcorr',
                'n_match': int(xcorr.get('n_match') or xcorr.get('n_inner') or 0),
                'abs_arcsec': float(xc_as or 0.0),
                'dra_arcsec': float(xcorr.get('dra_arcsec') or 0.0),
                'ddec_arcsec': float(xcorr.get('ddec_arcsec') or 0.0),
                'dra_deg': float(xcorr.get('dra_deg') or 0.0),
                'ddec_deg': float(xcorr.get('ddec_deg') or 0.0),
                'arbiter': 'xcorr_rejects_smooth',
            }
            return out
        out = _with_method(peak, 'smooth_peak')
        out['arbiter'] = 'smooth_large'
        return out

    # Both peak and multi look locked (or missing): still honor xcorr.
    if _ok_large(xcorr) and xc_as is not None:
        out = _with_method(xcorr, 'image_xcorr')
        out['arbiter'] = 'xcorr_breaks_false_lock'
        return out

    if _ok_locked(multi):
        out = _with_method(multi, 'multi_peak')
        out['arbiter'] = 'multi_locked'
        return out
    if peak_as is not None and peak.get('ok'):
        out = _with_method(peak, str(peak.get('method') or 'smooth_peak'))
        out['arbiter'] = 'peak_locked'
        return out
    if xcorr.get('ok') and xc_as is not None:
        out = _with_method(xcorr, 'image_xcorr')
        out['arbiter'] = 'xcorr_fallback'
        return out
    return {'ok': False, 'method': 'none', 'abs_arcsec': 0.0, 'arbiter': 'none'}


def measure_hst_sky_offset_2dhist(
    path_img: str | Path,
    path_ref: str | Path,
    *,
    sci_order: int | None = None,
    max_offset_arcsec: float = HST_ABS_OFFSET_MAX_ARCSEC,
    bin_arcsec: float = 0.1,
    nbright: int = 400,
    min_peak: int = 4,
    exclude_zero_arcsec: float = 0.35,
    expand_if_poor: bool = True,
) -> dict[str, Any]:
    """
    Robust sky offset of *path_img* relative to *path_ref* via a 2-D histogram.

    Uses **all-pairs** within ``max_offset_arcsec`` (not nearest-neighbour).
    NN matching prefers chance pairs near 0 and hides a coherent ~0.5-2"
    translation (sn2020mmz F275W vs F555W: NN locked at 0.13" while all-pairs
    recovers ~0.85" matching the stars). Returns ``img - ref``; add
    ``-dra/-ddec`` to *path_img* CRVAL to place it on *path_ref*.

    When the peak has few agreeing sources or a large scatter and
    ``expand_if_poor`` is set, the same pairs are remeasured at each larger
    radius in :data:`HST_2DHIST_RADIUS_LADDER_ARCSEC` up to
    :data:`HST_2DHIST_MAX_RADIUS_ARCSEC`. A wider window replaces the current
    solution only when more sources agree above the chance background.

    *sci_order* ``None`` (default) stacks detections from every SCI; an int
    selects one SCI only (legacy).
    """
    import numpy as np
    from st123.datamodels.detection_cache import skycoord_from_cache

    stats: dict[str, Any] = {
        'ok': False,
        'method': '2dhist',
        'n_pairs': 0,
        'peak_count': 0,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
    }

    def _det(path: Path):
        return skycoord_from_cache(
            path,
            nbright=int(nbright),
            nsig=4.0,
            fwhm=2.5,
            zero_mask=True,
            sci_order=None if sci_order is None else int(sci_order),
        )

    c_i = _det(Path(path_img))
    c_r = _det(Path(path_ref))
    if c_i is None or c_r is None:
        return stats
    start = float(max_offset_arcsec)
    samples = _sky_offset_pair_samples(c_i, c_r, start)
    hist = histogram_sky_offset(
        samples['dra'],
        samples['ddec'],
        max_offset_arcsec=start,
        bin_arcsec=float(bin_arcsec),
        min_peak=int(min_peak),
        exclude_zero_arcsec=float(exclude_zero_arcsec),
        source_index=samples['idx_img'],
    )
    hist['search_radius_arcsec'] = start
    dec0 = float(samples['dec0'])
    if expand_if_poor and not _2dhist_quality_good(hist):
        ceiling = max(start, float(HST_2DHIST_MAX_RADIUS_ARCSEC))
        wide = _sky_offset_pair_samples(c_i, c_r, ceiling)
        chosen = select_2dhist_offset(
            wide['dra'],
            wide['ddec'],
            start_arcsec=start,
            source_index=wide['idx_img'],
            bin_arcsec=float(bin_arcsec),
            min_peak=int(min_peak),
            exclude_zero_arcsec=float(exclude_zero_arcsec),
        )
        if chosen.get('ok'):
            hist = chosen
            dec0 = float(wide['dec0'])
    packed = _pack_2dhist_offset(hist, dec0)
    packed['peak_core'] = int(hist.get('peak_core') or 0)
    packed['peak_outer'] = int(hist.get('peak_outer') or 0)
    if not packed.get('ok'):
        stats['n_pairs'] = int(packed.get('n_pairs') or 0)
        return stats
    return packed


def find_hst_abs_ref_image(jhat_dir: str | Path) -> Path | None:
    """
    Prefer a deep aligned frame/coadd for absolute ties (F625 / ACS*WFC3 F814).

    Prefers boxed ``reference/group_*/ref_*/`` products, then legacy flat
    coadds. Modern ACS/WFC3 coadds beat WFPC2 when both exist - WFPC2
    multi-visit coadds can be self-ghosted and make a poor absolute reference.
    Candidates with healthy ``JWDISPM``/``JWNCAL`` or dense phot catalogs are
    boosted (JWST-style hub quality gate).
    """

    jhat = Path(jhat_dir).expanduser().resolve()
    refdir = jhat.parent / 'reference'
    candidates: list[Path] = []
    if refdir.is_dir():
        for pat in (
            'group_*/ref_*/coadd_*_wfc3_f625w_drc.fits',
            'group_*/ref_*/coadd_*_wfc3_f814w_drc.fits',
            'group_*/ref_*/coadd_*_acs_f814w_drc.fits',
            'group_*/ref_*/coadd_*_wfpc2_f814w_drz.fits',
            'group_*/ref_*/coadd_*_f625w_*.fits',
            'group_*/ref_*/coadd_*_f814w_*.fits',
            'group_*/ref_*/coadd_*_f555w_*.fits',
            'coadd_wfc3_f625w_drc.fits',
            'coadd_wfc3_f814w_drc.fits',
            'coadd_acs_f814w_drc.fits',
            'coadd_wfpc2_f814w_drz.fits',
            'coadd_*_f625w_*.fits',
            'coadd_*_f814w_*.fits',
            'coadd_*_f555w_*.fits',
        ):
            candidates.extend(sorted(refdir.glob(pat)))
    candidates.extend(
        [
            jhat / 'iey902seq_jhat.fits',
            jhat / 'iey902shq_jhat.fits',
        ]
    )
    # Prefer Gaia-anchored L3 under jhat/l3_ref when present.
    l3 = jhat / 'l3_ref'
    if l3.is_dir():
        candidates.extend(sorted(l3.glob('coadd_*_drc.fits')))
        candidates.extend(sorted(l3.glob('coadd_*_drz.fits')))
        candidates.extend(sorted(l3.glob('coadd_*_jhat.fits')))

    def _score(p: Path) -> tuple[int, int, int]:
        name = p.name.lower()
        pref = 0
        if 'wfc3' in name and 'f625' in name:
            pref = 400
        elif 'wfc3' in name and 'f814' in name:
            pref = 350
        elif 'acs' in name and 'f814' in name:
            pref = 320
        elif 'wfpc2' in name and 'f814' in name:
            pref = 120  # demote ghost-prone WFPC2 hubs
        elif 'f625' in name:
            pref = 150
        elif 'f814' in name:
            pref = 100
        layout = 1 if 'group_' in p.as_posix() else 0
        # Prefer hubs that already carry a healthy JWDISPM stamp / dense phot.
        quality = 0
        try:
            with as_datamodel(p).open(memmap=True) as hdul:
                disp = hdul[0].header.get('JWDISPM')
                ncal = hdul[0].header.get('JWNCAL')
                if disp is not None and ncal is not None:
                    try:
                        d = float(disp)
                        n = int(ncal)
                        if n >= FRAME_MIN_MATCH_HEALTHY and d <= FRAME_ABS_TOL_ARCSEC:
                            quality = 50
                        elif n >= FRAME_MIN_MATCH_HEALTHY and d <= FRAME_SPARSE_TOL_ARCSEC:
                            quality = 25
                    except (TypeError, ValueError):
                        pass
        except Exception:
            pass
        phot = p.with_name(
            p.name.replace('_drc.fits', '_drc.phot.txt')
            .replace('_drz.fits', '_drz.phot.txt')
            .replace('_jhat.fits', '.phot.txt')
        )
        # Also check l3_ref sibling naming.
        if not phot.is_file() and 'drc' in p.name:
            alt = p.parent / 'l3_ref' / (p.stem.replace('_drc', '_drc') + '.phot.txt')
            # common: coadd_acs_f814w_drc.phot.txt next to jhat/l3_ref
            for cand in (
                p.parent / f'{p.name.replace(".fits", ".phot.txt")}',
                jhat / 'l3_ref' / f'{p.stem}.phot.txt',
                jhat / 'l3_ref' / p.name.replace('_drc.fits', '_drc.phot.txt').replace(
                    '_drz.fits', '_drz.phot.txt'
                ),
            ):
                if cand.is_file():
                    phot = cand
                    break
        if phot.is_file():
            try:
                n_lines = sum(1 for _ in phot.open())
                quality += min(40, n_lines // 50)
            except Exception:
                pass
        try:
            size = int(p.stat().st_size)
        except OSError:
            size = 0
        return (pref + 10 * layout + quality, size, quality)

    usable: list[Path] = []
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 500_000:
                usable.append(cand.resolve())
        except OSError:
            continue
    if not usable:
        return None
    return max(usable, key=_score)


def _frame_exptime(path: str | Path) -> float:
    """EXPTIME from primary/SCI; 0.0 if missing, zero, or a failed EXPFLAG.

    Does not fall back to EXPSTART/EXPEND when EXPTIME is explicitly 0
    (dead ``EXCESSIVE DOWNTIME`` frames can still carry planned times and
    must not become visit abs-retie anchors).
    """

    p = Path(path)
    try:
        with as_datamodel(p).open(memmap=True) as hdul:
            prim = hdul[0].header
            expflag = str(prim.get('EXPFLAG') or '').strip().upper()
            if expflag and expflag not in {'NORMAL', 'INDETERMINATE'}:
                return 0.0
            saw_exptime = False
            last_exp = 0.0
            for hdu in hdul:
                val = hdu.header.get('EXPTIME')
                if val is None:
                    continue
                saw_exptime = True
                try:
                    exp = float(val)
                except (TypeError, ValueError):
                    exp = 0.0
                last_exp = exp
                if exp > 0:
                    return exp
            if saw_exptime:
                return float(last_exp)
            start, end = prim.get('EXPSTART'), prim.get('EXPEND')
            if start is not None and end is not None:
                derived = (float(end) - float(start)) * 86400.0
                if derived > 0:
                    return float(derived)
    except Exception:
        return 0.0
    return 0.0


def _detect_sci_sky_sources(
    path: str | Path,
    *,
    sci_order: int = 0,
    nbright: int = 250,
    fwhm: float = 2.5,
    nsig: float = 5.0,
):
    """
    Detect bright sources on one SCI and return (ra, dec, wcs) arrays.

    Returns ``(None, None, None)`` when detection fails.
    """
    import numpy as np
    from astropy.stats import sigma_clipped_stats
    from astropy.wcs import WCS
    from photutils.detection import DAOStarFinder

    p = Path(path)
    with as_datamodel(p).open(memmap=True) as hdul:
        idxs = _sci_hdu_indices(hdul)
        if not idxs or sci_order < 0 or sci_order >= len(idxs):
            return None, None, None
        ext = hdul[idxs[sci_order]]
        data = np.asarray(ext.data, dtype=float)
        wcs = WCS(ext.header, hdul, naxis=2)
    mask = ~np.isfinite(data)
    try:
        _, med, std = sigma_clipped_stats(data, mask=mask, sigma=3.0, maxiters=5)
        tbl = DAOStarFinder(fwhm=float(fwhm), threshold=float(nsig) * std)(
            data - med, mask=mask
        )
    except Exception:
        return None, None, None
    if tbl is None or len(tbl) < 5:
        return None, None, None
    xcol = 'x_centroid' if 'x_centroid' in tbl.colnames else 'xcentroid'
    ycol = 'y_centroid' if 'y_centroid' in tbl.colnames else 'ycentroid'
    tbl.sort('flux')
    tbl.reverse()
    tbl = tbl[: int(nbright)]
    ra, dec = wcs.pixel_to_world_values(tbl[xcol], tbl[ycol])
    return np.asarray(ra, dtype=float), np.asarray(dec, dtype=float), wcs


def measure_hst_frame_sky_offset(
    path_img: str | Path,
    path_ref: str | Path,
    *,
    sci_order: int = 0,
    match_radius_arcsec: float = 1.0,
    min_matches: int = 8,
    nbright: int = 250,
) -> dict[str, Any]:
    """
    Median sky offset of *path_img* relative to *path_ref* (same SCI order).

    Sources are detected independently; matched in sky. Positive
    ``dra_arcsec`` / ``ddec_arcsec`` mean img catalogs sit east/north of ref -
    subtract those CRVAL shifts from *path_img* to place it on *path_ref*.
    """
    import numpy as np
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    stats: dict[str, Any] = {
        'path_img': str(Path(path_img)),
        'path_ref': str(Path(path_ref)),
        'sci_order': int(sci_order),
        'n_match': 0,
        'ok': False,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
        'med_sep_arcsec': 0.0,
    }
    ra_i, dec_i, _ = _detect_sci_sky_sources(
        path_img, sci_order=sci_order, nbright=nbright
    )
    ra_r, dec_r, _ = _detect_sci_sky_sources(
        path_ref, sci_order=sci_order, nbright=nbright
    )
    if ra_i is None or ra_r is None:
        return stats
    c_i = SkyCoord(ra_i * u.deg, dec_i * u.deg)
    c_r = SkyCoord(ra_r * u.deg, dec_r * u.deg)
    idx, sep, _ = c_i.match_to_catalog_sky(c_r)
    good = sep.arcsec < float(match_radius_arcsec)
    n = int(np.count_nonzero(good))
    stats['n_match'] = n
    if n < int(min_matches):
        return stats
    # img - ref in degrees (RA wrapped).
    dra = (c_i.ra - c_r.ra[idx]).to(u.deg).value
    dra = (dra + 180.0) % 360.0 - 180.0
    ddec = (c_i.dec - c_r.dec[idx]).to(u.deg).value
    dra_m = float(np.median(dra[good]))
    ddec_m = float(np.median(ddec[good]))
    dec0 = float(np.median(dec_i[good]))
    dra_as = dra_m * 3600.0 * float(np.cos(np.radians(dec0)))
    ddec_as = ddec_m * 3600.0
    stats.update(
        {
            'ok': True,
            'dra_deg': dra_m,
            'ddec_deg': ddec_m,
            'dra_arcsec': dra_as,
            'ddec_arcsec': ddec_as,
            'abs_arcsec': float(np.hypot(dra_as, ddec_as)),
            'med_sep_arcsec': float(np.median(sep.arcsec[good])),
        }
    )
    return stats


def measure_hst_frame_sky_offset_via_refcat(
    path_img: str | Path,
    path_ref: str | Path,
    refcat: str | Path,
    *,
    sci_order: int = 0,
    search_radius_arcsec: float = 0.8,
    min_matches: int = 8,
    max_sources: int = 2000,
) -> dict[str, Any]:
    """
    Sky offset of *path_img* vs *path_ref* using the same refcat sources.

    Centroids each refcat star on both detectors and differences the WCS sky
    positions. This avoids false matches between independent detections.
    """
    import numpy as np
    import pandas as pd
    from astropy.stats import sigma_clip
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales

    from st123.stages.alignment.gaia_simple import _centroid

    stats: dict[str, Any] = {
        'path_img': str(Path(path_img)),
        'path_ref': str(Path(path_ref)),
        'sci_order': int(sci_order),
        'method': 'refcat',
        'n_match': 0,
        'ok': False,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
        'med_sep_arcsec': 0.0,
    }
    ref_path = Path(refcat).expanduser().resolve()
    if not ref_path.is_file():
        return stats
    ref_df = pd.read_csv(ref_path, sep=r'\s+', engine='python')
    if 'ra' not in ref_df.columns or 'dec' not in ref_df.columns:
        return stats
    if 'mag' in ref_df.columns:
        ref_df = ref_df.sort_values('mag')
    ras = np.asarray(ref_df['ra'], dtype=float)[: int(max_sources)]
    decs = np.asarray(ref_df['dec'], dtype=float)[: int(max_sources)]

    def _load(path: Path):
        with as_datamodel(path).open(memmap=True) as hdul:
            idxs = _sci_hdu_indices(hdul)
            if not idxs or sci_order >= len(idxs):
                return None
            ext = hdul[idxs[sci_order]]
            data = np.asarray(ext.data, dtype=float)
            wcs = WCS(ext.header, hdul, naxis=2)
            return data, wcs

    loaded_i = _load(Path(path_img))
    loaded_r = _load(Path(path_ref))
    if loaded_i is None or loaded_r is None:
        return stats
    data_i, w_i = loaded_i
    data_r, w_r = loaded_r
    bad_i = ~np.isfinite(data_i)
    bad_r = ~np.isfinite(data_r)
    ny_i, nx_i = data_i.shape[-2:]
    ny_r, nx_r = data_r.shape[-2:]
    scale_i = float(np.nanmedian(proj_plane_pixel_scales(w_i)) * 3600.0)
    scale_r = float(np.nanmedian(proj_plane_pixel_scales(w_r)) * 3600.0)
    r_pix_i = float(search_radius_arcsec) / max(scale_i, 1e-6)
    r_pix_r = float(search_radius_arcsec) / max(scale_r, 1e-6)

    dra_list: list[float] = []
    ddec_list: list[float] = []
    sep_list: list[float] = []
    # One quiet vectorized projection -- avoids per-star all_world2pix warnings.
    x_i_all, y_i_all = world_to_pixel_quiet(w_i, ras, decs)
    x_r_all, y_r_all = world_to_pixel_quiet(w_r, ras, decs)
    for x_i0, y_i0, x_r0, y_r0, ra, dec in zip(
        x_i_all, y_i_all, x_r_all, y_r_all, ras, decs
    ):
        if not (
            np.isfinite(x_i0)
            and np.isfinite(y_i0)
            and np.isfinite(x_r0)
            and np.isfinite(y_r0)
        ):
            continue
        if (
            x_i0 < -r_pix_i
            or x_i0 > (nx_i - 1) + r_pix_i
            or y_i0 < -r_pix_i
            or y_i0 > (ny_i - 1) + r_pix_i
            or x_r0 < -r_pix_r
            or x_r0 > (nx_r - 1) + r_pix_r
            or y_r0 < -r_pix_r
            or y_r0 > (ny_r - 1) + r_pix_r
        ):
            continue
        try:
            x_i, y_i, _ = _centroid(
                data_i, bad_i, x0=float(x_i0), y0=float(y_i0), r_pix=r_pix_i
            )
            x_r, y_r, _ = _centroid(
                data_r, bad_r, x0=float(x_r0), y0=float(y_r0), r_pix=r_pix_r
            )
            ra_i, dec_i = w_i.pixel_to_world_values(x_i, y_i)
            ra_r, dec_r = w_r.pixel_to_world_values(x_r, y_r)
        except Exception:
            continue
        dra = (float(ra_i) - float(ra_r) + 180.0) % 360.0 - 180.0
        ddec = float(dec_i) - float(dec_r)
        dra_list.append(dra)
        ddec_list.append(ddec)
        sep_list.append(
            float(
                np.hypot(
                    dra * 3600.0 * np.cos(np.radians(0.5 * (dec_i + dec_r))),
                    ddec * 3600.0,
                )
            )
        )
    if len(dra_list) < int(min_matches):
        stats['n_match'] = len(dra_list)
        return stats
    dra_a = np.asarray(dra_list, dtype=float)
    ddec_a = np.asarray(ddec_list, dtype=float)
    sep_a = np.asarray(sep_list, dtype=float)
    clipped = sigma_clip(sep_a, sigma=3.0, maxiters=5, masked=True)
    keep = ~np.asarray(getattr(clipped, 'mask', np.zeros_like(sep_a, dtype=bool)))
    if int(np.count_nonzero(keep)) < int(min_matches):
        stats['n_match'] = int(np.count_nonzero(keep))
        return stats
    dra_m = float(np.median(dra_a[keep]))
    ddec_m = float(np.median(ddec_a[keep]))
    dec0 = float(np.median(decs[: len(dra_list)]))
    dra_as = dra_m * 3600.0 * float(np.cos(np.radians(dec0)))
    ddec_as = ddec_m * 3600.0
    stats.update(
        {
            'ok': True,
            'n_match': int(np.count_nonzero(keep)),
            'dra_deg': dra_m,
            'ddec_deg': ddec_m,
            'dra_arcsec': dra_as,
            'ddec_arcsec': ddec_as,
            'abs_arcsec': float(np.hypot(dra_as, ddec_as)),
            'med_sep_arcsec': float(np.median(sep_a[keep])),
        }
    )
    return stats


def _measure_offset_one_sci(
    path_img: str | Path,
    path_ref: str | Path,
    *,
    sci_order: int,
    refcat: str | Path | None,
    match_radius_arcsec: float,
    min_matches: int,
) -> dict[str, Any]:
    """Prefer refcat centroids; fall back to independent source matching."""
    if refcat is not None and Path(refcat).is_file():
        st = measure_hst_frame_sky_offset_via_refcat(
            path_img,
            path_ref,
            refcat,
            sci_order=sci_order,
            search_radius_arcsec=min(float(match_radius_arcsec), 0.8),
            min_matches=min_matches,
        )
        if st.get('ok'):
            return st
    return measure_hst_frame_sky_offset(
        path_img,
        path_ref,
        sci_order=sci_order,
        match_radius_arcsec=match_radius_arcsec,
        min_matches=min_matches,
    )


def measure_hst_frame_sky_offset_multichip(
    path_img: str | Path,
    path_ref: str | Path,
    *,
    match_radius_arcsec: float = 1.0,
    min_matches: int = 8,
    max_sci: int = 4,
    refcat: str | Path | None = None,
) -> dict[str, Any]:
    """
    Per-SCI sky offsets of *path_img* vs *path_ref*.

    Top-level ``dra_*`` / ``abs_arcsec`` are from SCI1 (the primary drizzle
    alignment chip). ``max_abs_arcsec`` is the worst chip - used for QA.
    """

    chip_stats: list[dict[str, Any]] = []
    with as_datamodel(path_img).open(memmap=True) as hdul:
        n_sci = min(len(_sci_hdu_indices(hdul)), int(max_sci))
    for k in range(n_sci):
        st = _measure_offset_one_sci(
            path_img,
            path_ref,
            sci_order=k,
            refcat=refcat,
            match_radius_arcsec=match_radius_arcsec,
            min_matches=min_matches,
        )
        if st.get('ok'):
            chip_stats.append(st)
    out: dict[str, Any] = {
        'path_img': str(Path(path_img)),
        'path_ref': str(Path(path_ref)),
        'ok': False,
        'n_chips': len(chip_stats),
        'chips': chip_stats,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
        'max_abs_arcsec': 0.0,
    }
    if not chip_stats:
        return out
    # Prefer SCI1 (sci_order==0) for the global translation; else first chip.
    primary = next((c for c in chip_stats if c.get('sci_order') == 0), chip_stats[0])
    max_abs = max(float(c['abs_arcsec']) for c in chip_stats)
    out.update(
        {
            'ok': True,
            'dra_deg': float(primary['dra_deg']),
            'ddec_deg': float(primary['ddec_deg']),
            'dra_arcsec': float(primary['dra_arcsec']),
            'ddec_arcsec': float(primary['ddec_arcsec']),
            'abs_arcsec': float(primary['abs_arcsec']),
            'max_abs_arcsec': float(max_abs),
        }
    )
    return out


def _raw_sibling_for_jhat(path: Path) -> Path | None:
    """Calibrated ``raw/`` sibling for a JHAT product, if present."""
    stem = path.name
    for suffix in ('_jhat.fits', '.fits'):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    for raw_dir in (path.parent.parent / 'raw', path.parent / 'raw'):
        if not raw_dir.is_dir():
            continue
        for cand in (
            raw_dir / f'{stem}_flc.fits',
            raw_dir / f'{stem}_flt.fits',
            raw_dir / f'{stem}_c0m.fits',
        ):
            if cand.is_file():
                return cand.resolve()
    return None


def world_to_pixel_quiet(wcs, ra, dec, *, origin: int = 0):
    """
    Sky -> pixel without per-star ``all_world2pix`` warning spam.

    Uses :meth:`astropy.wcs.WCS.all_world2pix` with ``quiet=True`` so
    divergent SIP / WFPC2 solutions return NaN instead of flooding stderr.
    Accepts scalars or arrays; returns ``(x, y)`` with the same shape.
    """
    import numpy as np

    ra_a = np.asarray(ra, dtype=float)
    dec_a = np.asarray(dec, dtype=float)
    scalar = ra_a.ndim == 0 and dec_a.ndim == 0
    if scalar:
        ra_a = ra_a.reshape(1)
        dec_a = dec_a.reshape(1)
    try:
        raw = wcs.all_world2pix(ra_a, dec_a, int(origin), quiet=True)
        # Astropy returns [x_arr, y_arr] (list) or an Nx2 / 2xN array.
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            x = np.asarray(raw[0], dtype=float)
            y = np.asarray(raw[1], dtype=float)
        else:
            xy = np.asarray(raw, dtype=float)
            if xy.ndim == 2 and xy.shape[0] == 2:
                x, y = xy[0], xy[1]
            elif xy.ndim == 2 and xy.shape[-1] == 2:
                x, y = xy[:, 0], xy[:, 1]
            else:
                raise TypeError(f'unexpected all_world2pix shape {xy.shape}')
    except Exception:
        x = np.full(np.broadcast(ra_a, dec_a).shape, np.nan, dtype=float)
        y = np.full(np.broadcast(ra_a, dec_a).shape, np.nan, dtype=float)
    if scalar:
        return float(x.reshape(-1)[0]), float(y.reshape(-1)[0])
    return x, y


def measure_hst_frame_relative_offset_pixel(
    path_img: str | Path,
    path_ref: str | Path,
    *,
    sci_order: int = 0,
    max_match_pix: float = 10.0,
    min_matches: int = 12,
    nbright: int = 250,
) -> dict[str, Any]:
    """
    Relative WCS offset via detections matched on the sky.

    Both frames are projected with ``pixel_to_world`` only (stable for HST),
    then matched with :meth:`~astropy.coordinates.SkyCoord.match_to_catalog_sky`.
    This avoids ``all_world2pix`` divergence that WFPC2 / mistied SIP solutions
    trigger when projecting one frame into the other's pixel grid.
    """
    import numpy as np
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales
    from st123.datamodels.detection_cache import (
        ensure_pixel_detections,
        pixel_detections_to_skycoord,
    )
    import astropy.units as u

    stats: dict[str, Any] = {
        'path_img': str(Path(path_img)),
        'path_ref': str(Path(path_ref)),
        'sci_order': int(sci_order),
        'method': 'sky_match',
        'n_match': 0,
        'ok': False,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
        'med_sep_arcsec': 0.0,
        'med_dpix': 0.0,
    }

    def _det(path: Path):
        # Relative QA historically used 5-sigma without zero-mask.
        det = ensure_pixel_detections(
            path, nsig=5.0, fwhm=2.5, zero_mask=False
        )
        sky = pixel_detections_to_skycoord(
            path, det, nbright=int(nbright), sci_order=int(sci_order)
        )
        if sky is None:
            return None
        with as_datamodel(path).open(memmap=True, sanitize=False) as hdul:
            idxs = _sci_hdu_indices(hdul)
            if not idxs or int(sci_order) >= len(idxs):
                return None
            wcs = WCS(hdul[idxs[int(sci_order)]].header, hdul, naxis=2)
        return sky, wcs

    det_i = _det(Path(path_img))
    det_r = _det(Path(path_ref))
    if det_i is None or det_r is None:
        return stats
    c_i, wi = det_i
    c_r, wr = det_r
    del wi  # sky coords already projected through current WCS
    try:
        scale = float(np.nanmedian(proj_plane_pixel_scales(wr)) * 3600.0)
    except Exception:
        scale = 0.04
    match_as = float(max_match_pix) * max(scale, 1e-6)
    idx, sep, _ = c_i.match_to_catalog_sky(c_r)
    good = np.isfinite(sep.arcsec) & (sep.arcsec < match_as)
    n = int(np.count_nonzero(good))
    stats['n_match'] = n
    if n < int(min_matches):
        return stats
    # img - ref on matched stars (same convention as other offset helpers).
    dra = (c_i.ra[good] - c_r.ra[idx[good]]).to(u.deg).value
    dra = (dra + 180.0) % 360.0 - 180.0
    ddec = (c_i.dec[good] - c_r.dec[idx[good]]).to(u.deg).value
    dra_m = float(np.median(dra))
    ddec_m = float(np.median(ddec))
    dec0 = float(np.median(c_i.dec[good].degree))
    dra_as = dra_m * 3600.0 * float(np.cos(np.radians(dec0)))
    ddec_as = ddec_m * 3600.0
    stats.update(
        {
            'ok': True,
            'dra_deg': dra_m,
            'ddec_deg': ddec_m,
            'dra_arcsec': dra_as,
            'ddec_arcsec': ddec_as,
            'abs_arcsec': float(np.hypot(dra_as, ddec_as)),
            'med_sep_arcsec': float(np.median(sep.arcsec[good])),
            'med_dpix': float(np.median(sep.arcsec[good]) / max(scale, 1e-6)),
        }
    )
    return stats


def _relative_offset_from_skycoords(
    c_i,
    c_r,
    *,
    scale_arcsec: float,
    max_match_pix: float,
    min_matches: int,
) -> dict[str, Any]:
    """Match two SkyCoords and return the relative offset stats dict."""
    import numpy as np
    import astropy.units as u

    stats: dict[str, Any] = {
        'method': 'sky_match',
        'n_match': 0,
        'ok': False,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
        'med_sep_arcsec': 0.0,
        'med_dpix': 0.0,
    }
    if c_i is None or c_r is None:
        return stats
    match_as = float(max_match_pix) * max(float(scale_arcsec), 1e-6)
    idx, sep, _ = c_i.match_to_catalog_sky(c_r)
    good = np.isfinite(sep.arcsec) & (sep.arcsec < match_as)
    n = int(np.count_nonzero(good))
    stats['n_match'] = n
    if n < int(min_matches):
        return stats
    dra = (c_i.ra[good] - c_r.ra[idx[good]]).to(u.deg).value
    dra = (dra + 180.0) % 360.0 - 180.0
    ddec = (c_i.dec[good] - c_r.dec[idx[good]]).to(u.deg).value
    dra_m = float(np.median(dra))
    ddec_m = float(np.median(ddec))
    dec0 = float(np.median(c_i.dec[good].degree))
    dra_as = dra_m * 3600.0 * float(np.cos(np.radians(dec0)))
    ddec_as = ddec_m * 3600.0
    stats.update(
        {
            'ok': True,
            'dra_deg': dra_m,
            'ddec_deg': ddec_m,
            'dra_arcsec': dra_as,
            'ddec_arcsec': ddec_as,
            'abs_arcsec': float(np.hypot(dra_as, ddec_as)),
            'med_sep_arcsec': float(np.median(sep.arcsec[good])),
            'med_dpix': float(
                np.median(sep.arcsec[good]) / max(float(scale_arcsec), 1e-6)
            ),
        }
    )
    return stats


def validate_hst_group_internal_alignment(
    frames: list[str | Path],
    *,
    max_coherent_arcsec: float | None = None,
    match_radius_arcsec: float = 1.0,
    min_matches: int = 12,
    refcat: str | Path | None = None,
) -> dict[str, Any]:
    """
    Pairwise internal-alignment QA for level-2 frames that will share a coadd.

    Detects each frame once from the permanent cache, then pairs from those
    SkyCoords (no re-DAOStarFinder per pair).
    """
    import numpy as np
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales
    from st123.datamodels.detection_cache import skycoord_from_cache

    del match_radius_arcsec, refcat  # unused; kept for call-site compatibility
    paths = [Path(p).expanduser().resolve() for p in frames]
    # Adaptive default: start at the tight gate; raise to sparse if needed.
    limit0 = (
        float(max_coherent_arcsec)
        if max_coherent_arcsec is not None
        else float(HST_INTERNAL_ALIGN_MAX_ARCSEC)
    )
    report: dict[str, Any] = {
        'ok': True,
        'n_frames': len(paths),
        'max_coherent_arcsec': limit0,
        'max_abs_arcsec': 0.0,
        'pairs': [],
        'failed_pairs': [],
        'method': 'sky_match',
    }
    if len(paths) < 2:
        return report

    # Detect once per frame from the permanent 5-sigma QA cache.
    skies: list[Any] = []
    scales: list[float] = []
    for path in paths:
        sky = skycoord_from_cache(
            path,
            nbright=250,
            nsig=5.0,
            fwhm=2.5,
            zero_mask=False,
            sci_order=0,
        )
        skies.append(sky)
        scale = 0.04
        try:
            with as_datamodel(path).open(memmap=True, sanitize=False) as hdul:
                idxs = _sci_hdu_indices(hdul)
                if idxs:
                    wr = WCS(hdul[idxs[0]].header, hdul, naxis=2)
                    scale = float(
                        np.nanmedian(proj_plane_pixel_scales(wr)) * 3600.0
                    )
        except Exception:
            pass
        scales.append(scale)

    worst = 0.0
    match_counts: list[int] = []
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            st = _relative_offset_from_skycoords(
                skies[i],
                skies[j],
                scale_arcsec=scales[j],
                max_match_pix=10.0,
                min_matches=min_matches,
            )
            abs_as = float(st.get('abs_arcsec') or 0.0)
            n_match = int(st.get('n_match') or 0)
            pair = {
                'a': paths[i].name,
                'b': paths[j].name,
                'ok': bool(st.get('ok')),
                'abs_arcsec': abs_as,
                'max_abs_arcsec': abs_as,
                'dra_arcsec': float(st.get('dra_arcsec') or 0.0),
                'ddec_arcsec': float(st.get('ddec_arcsec') or 0.0),
                'n_match': n_match,
                'med_dpix': float(st.get('med_dpix') or 0.0),
                'method': 'sky_match',
            }
            report['pairs'].append(pair)
            # Too few matches => pair is unmeasurable, not a failed alignment.
            if not st.get('ok') and n_match < int(min_matches):
                continue
            if st.get('ok'):
                match_counts.append(n_match)
            if not st.get('ok'):
                report['failed_pairs'].append(pair)
                report['ok'] = False
                continue
            worst = max(worst, abs_as)
    # Adaptive limit from median healthy match count when caller left default.
    if max_coherent_arcsec is None and match_counts:
        limit0 = coherent_tol_arcsec(int(sorted(match_counts)[len(match_counts) // 2]))
        report['max_coherent_arcsec'] = limit0
    for pair in report['pairs']:
        if not pair.get('ok'):
            continue
        if int(pair.get('n_match') or 0) < int(min_matches):
            continue
        if float(pair['abs_arcsec']) > float(limit0):
            if pair not in report['failed_pairs']:
                report['failed_pairs'].append(pair)
            report['ok'] = False
    report['max_abs_arcsec'] = float(worst)
    return report


def _l3_qa_pair_indices(n: int) -> list[tuple[int, int]]:
    """
    Pair indices for L3 coadd QA.

    Full pairwise when ``n`` is small; hub-vs-each (hub=0 after optical
    sort) when large so 16-18 filter mosaics do not hang (sn2016bkv /
    sn2020zbv).
    """
    if n < 2:
        return []
    if n <= int(L3_PAIRWISE_SOFT_LIMIT):
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    return [(0, j) for j in range(1, n)]


def _optical_hub_score(path: Path) -> tuple[int, int]:
    """Higher is better optical L3 hub (demote UV/blue)."""
    name = path.name.lower()
    pref = 0
    if 'f814w' in name:
        pref = 400
    elif 'f625w' in name:
        pref = 380
    elif 'f606w' in name:
        pref = 360
    elif 'f555w' in name:
        pref = 300
    elif 'f775w' in name:
        pref = 280
    for uv in (
        'f225w',
        'f275w',
        'f300x',
        'f336w',
        'f218w',
        'f280n',
        'f450w',
        'f439w',
        'f438w',
        'f435w',
    ):
        if uv in name:
            pref -= 300
            break
    if 'acs' in name:
        pref += 20
    elif 'wfc3' in name:
        pref += 10
    try:
        size = int(path.stat().st_size)
    except OSError:
        size = 0
    return (pref, size)


def _sort_coadds_optical_hub_first(paths: list[Path]) -> list[Path]:
    """Put preferred optical abs_ref first for hub-vs-each L3 QA."""
    if not paths:
        return []
    ranked = sorted(paths, key=_optical_hub_score, reverse=True)
    hub = ranked[0]
    rest = [p for p in paths if p.resolve() != hub.resolve()]
    return [hub] + rest


def _l3_pair_is_uv_optical(path_a: Path, path_b: Path) -> bool:
    """True when one coadd is UV-sparse and the other is not."""
    try:
        from st123.stages.alignment.clinic import (
            filter_token_from_name,
            is_uv_filter_token,
        )

        ua = is_uv_filter_token(filter_token_from_name(path_a.name))
        ub = is_uv_filter_token(filter_token_from_name(path_b.name))
        return bool(ua) != bool(ub)
    except Exception:
        return False


def validate_hst_coadds_alignment(
    coadds: list[str | Path],
    *,
    max_coherent_arcsec: float = HST_L3_ALIGN_MAX_ARCSEC,
    match_radius_arcsec: float = 1.0,
    min_matches: int = 8,
    refcat: str | Path | None = None,
) -> dict[str, Any]:
    """
    Relative-alignment QA among level-3 coadds (SCI,1).

    Catalog / detection methods only (2dhist, pixel match, optional refcat).
    Galaxy-peak, multi-peak, and image-xcorr are **not** used: they are not
    valid calibrators for most HST fields (HUDF / blank / multi-peak hosts)
    and were driving false ~tens-to-hundreds-of-arcsec failures that triggered
    mosaic unify.

    UV vs optical pairs soft-keep when the catalog lock is sparse or absent
    (align already owns UV_GAIA + L3 refine).
    """
    paths = [Path(p).expanduser().resolve() for p in coadds if Path(p).is_file()]
    paths = _sort_coadds_optical_hub_first(paths)
    pair_idx = _l3_qa_pair_indices(len(paths))
    report: dict[str, Any] = {
        'ok': True,
        'n_coadds': len(paths),
        'max_coherent_arcsec': float(max_coherent_arcsec),
        'max_abs_arcsec': 0.0,
        'pairs': [],
        'failed_pairs': [],
        'refcat': str(refcat) if refcat else None,
        'qa_mode': (
            'hub_vs_each'
            if len(paths) > 2 and len(pair_idx) == max(0, len(paths) - 1)
            else 'pairwise'
        ),
        'hub': paths[0].name if paths else None,
        'method_policy': 'catalog_only',
    }
    if len(paths) < 2:
        return report

    worst = 0.0
    for i, j in pair_idx:
        uv_opt = _l3_pair_is_uv_optical(paths[i], paths[j])
        st = measure_hst_sky_offset_2dhist(
            paths[i],
            paths[j],
            max_offset_arcsec=HST_ABS_OFFSET_MAX_ARCSEC,
        )
        if not st.get('ok'):
            st = measure_hst_frame_relative_offset_pixel(
                paths[i],
                paths[j],
                sci_order=0,
                max_match_pix=12.0,
                min_matches=min_matches,
                nbright=400,
            )
        if not st.get('ok'):
            st = _measure_offset_one_sci(
                paths[i],
                paths[j],
                sci_order=0,
                refcat=refcat,
                match_radius_arcsec=match_radius_arcsec,
                min_matches=min_matches,
            )
        pair = {
            'a': paths[i].name,
            'b': paths[j].name,
            'ok': bool(st.get('ok')),
            'abs_arcsec': float(st.get('abs_arcsec') or 0.0),
            'dra_arcsec': float(st.get('dra_arcsec') or 0.0),
            'ddec_arcsec': float(st.get('ddec_arcsec') or 0.0),
            'n_match': int(st.get('n_match') or st.get('peak_count') or 0),
            'method': st.get('method', 'dao'),
        }
        report['pairs'].append(pair)

        if not st.get('ok'):
            pair['ok'] = False
            pair['reason'] = 'no_common_sources'
            report['failed_pairs'].append(pair)
            if uv_opt:
                pair['reason'] = 'uv_sparse'
                pair['soft'] = True
                log.info(
                    'L3 QA: soft-keeping UV/optical pair %s vs %s '
                    '(no catalog lock; align owns UV_GAIA)',
                    paths[i].name,
                    paths[j].name,
                )
            else:
                report['ok'] = False
                log.warning(
                    'L3 QA: could not measure %s vs %s (n=%d)',
                    paths[i].name,
                    paths[j].name,
                    pair['n_match'],
                )
            continue

        abs_as = float(st['abs_arcsec'])
        # UV/optical: catalog residual soft-keep above optical tol (sparse
        # common stars); align refine already put UV on the optical L3 frame.
        if uv_opt and abs_as > float(max_coherent_arcsec):
            pair['reason'] = 'uv_sparse'
            pair['soft'] = True
            report['failed_pairs'].append(pair)
            log.info(
                'L3 QA: soft-keeping UV/optical catalog residual %.3f" '
                'for %s vs %s (n=%d)',
                abs_as,
                paths[i].name,
                paths[j].name,
                pair['n_match'],
            )
            continue

        worst = max(worst, abs_as)
        if abs_as > float(max_coherent_arcsec):
            report['failed_pairs'].append(pair)
            report['ok'] = False
            log.warning(
                'L3 QA: catalog offset %s vs %s is %.3f" (limit %.3f"; n=%d)',
                paths[i].name,
                paths[j].name,
                abs_as,
                float(max_coherent_arcsec),
                pair['n_match'],
            )

    hard_fails = [p for p in report['failed_pairs'] if not p.get('soft')]
    if not hard_fails and report['failed_pairs']:
        report['ok'] = True
        report['soft_uv_pairs'] = list(report['failed_pairs'])
    report['max_abs_arcsec'] = float(worst)
    return report


def find_hst_l3_refcat(jhat_dir: str | Path) -> Path | None:
    """Locate ``l3_ref/*.phot.txt`` under a JHAT directory when present."""
    jhat = Path(jhat_dir).expanduser().resolve()
    l3 = jhat / 'l3_ref'
    preferred = (
        l3 / 'coadd_acs_f814w_drc.phot.txt',
        l3 / 'coadd_acs_f814w_jhat.phot.txt',
        l3 / 'coadd_wfc3_f814w_drc.phot.txt',
        l3 / 'coadd_wfc3_f625w.phot.txt',
        l3 / 'coadd_wfc3_f625w_jhat.phot.txt',
        l3 / 'coadd_wfc3_f625w_drc.phot.txt',
    )
    for cand in preferred:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand.resolve()
    if l3.is_dir():
        for cand in sorted(l3.glob('*.phot.txt')):
            if cand.is_file() and cand.stat().st_size > 0:
                return cand.resolve()
    return None


def _jhat_minus_raw_sky_shift(jhat_path: Path, raw_path: Path) -> tuple[float, float]:
    """SCI1 sky translation (degrees) from *raw_path* -> *jhat_path* WCS."""
    import numpy as np
    from astropy.wcs import WCS

    with as_datamodel(raw_path).open(memmap=True) as raw_hdul, as_datamodel(jhat_path).open(memmap=True) as jhat_hdul:
        ri = _sci_hdu_indices(raw_hdul)
        ji = _sci_hdu_indices(jhat_hdul)
        if not ri or not ji:
            return 0.0, 0.0
        shape = np.asarray(raw_hdul[ri[0]].data).shape[-2:]
        w0 = WCS(raw_hdul[ri[0]].header, raw_hdul, naxis=2)
        w1 = WCS(jhat_hdul[ji[0]].header, jhat_hdul, naxis=2)
        return measure_sci_sky_translation(w0, w1, shape)


def measure_hst_abs_offset_vs_refcat(
    path: str | Path,
    refcat: str | Path,
    *,
    sci_order: int = 0,
    match_radius_arcsec: float = 1.5,
    min_matches: int = 15,
    nbright: int = 300,
) -> dict[str, Any]:
    """
    Absolute sky offset of *path* vs *refcat* (ref - image), SCI *sci_order*.

    Returns degrees/arcsec suitable to **add** to CRVAL to place the frame on
    the refcat frame.
    """
    import numpy as np
    import pandas as pd
    from astropy.coordinates import SkyCoord
    from astropy.stats import sigma_clipped_stats
    from astropy.wcs import WCS
    from photutils.detection import DAOStarFinder
    import astropy.units as u

    stats: dict[str, Any] = {
        'ok': False,
        'n_match': 0,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
    }
    ref_path = Path(refcat).expanduser().resolve()
    if not ref_path.is_file():
        return stats
    ref_df = pd.read_csv(ref_path, sep=r'\s+', engine='python')
    if 'ra' not in ref_df.columns or 'dec' not in ref_df.columns:
        return stats
    c_ref = SkyCoord(
        np.asarray(ref_df['ra'], dtype=float) * u.deg,
        np.asarray(ref_df['dec'], dtype=float) * u.deg,
    )

    with as_datamodel(path).open(memmap=True) as hdul:
        idxs = _sci_hdu_indices(hdul)
        if not idxs or sci_order >= len(idxs):
            return stats
        ext = hdul[idxs[sci_order]]
        data = np.asarray(ext.data, dtype=float)
        wcs = WCS(ext.header, hdul, naxis=2)
    mask = ~np.isfinite(data)
    _, med, std = sigma_clipped_stats(data, mask=mask, sigma=3.0, maxiters=5)
    tbl = DAOStarFinder(fwhm=2.5, threshold=5.0 * std)(data - med, mask=mask)
    if tbl is None or len(tbl) < 5:
        return stats
    xcol = 'x_centroid' if 'x_centroid' in tbl.colnames else 'xcentroid'
    ycol = 'y_centroid' if 'y_centroid' in tbl.colnames else 'ycentroid'
    tbl.sort('flux')
    tbl.reverse()
    tbl = tbl[: int(nbright)]
    ra, dec = wcs.pixel_to_world_values(tbl[xcol], tbl[ycol])
    c_img = SkyCoord(np.asarray(ra, dtype=float) * u.deg, np.asarray(dec, dtype=float) * u.deg)
    idx, sep, _ = c_img.match_to_catalog_sky(c_ref)
    good = sep.arcsec < float(match_radius_arcsec)
    n = int(np.count_nonzero(good))
    stats['n_match'] = n
    if n < int(min_matches):
        return stats
    # ref - img ; add to CRVAL to move image onto ref.
    dra = (c_ref.ra[idx] - c_img.ra).to(u.deg).value
    dra = (dra + 180.0) % 360.0 - 180.0
    ddec = (c_ref.dec[idx] - c_img.dec).to(u.deg).value
    dra_m = float(np.median(dra[good]))
    ddec_m = float(np.median(ddec[good]))
    dec0 = float(np.median(c_img.dec.degree[good]))
    dra_as = dra_m * 3600.0 * float(np.cos(np.radians(dec0)))
    ddec_as = ddec_m * 3600.0
    stats.update(
        {
            'ok': True,
            'dra_deg': dra_m,
            'ddec_deg': ddec_m,
            'dra_arcsec': dra_as,
            'ddec_arcsec': ddec_as,
            'abs_arcsec': float(np.hypot(dra_as, ddec_as)),
        }
    )
    return stats


def _snapshot_sci_wcs(path: Path) -> dict[int, dict[str, Any]]:
    """Capture SCI WCS keywords (+ a few ST123 flags) for later restore."""

    snap: dict[int, dict[str, Any]] = {}
    with as_datamodel(path).open(memmap=True) as hdul:
        for idx in _sci_hdu_indices(hdul):
            hdr = hdul[idx].header
            snap[idx] = {k: hdr[k] for k in _WCS_COPY_KEYS if k in hdr}
        # Primary flags written by prior harmonize / chip refine.
        pflags = {}
        for key in ('ST123HAR', 'ST123HRA', 'ST123HDE', 'ST123HNC', 'ST123CHP'):
            if key in hdul[0].header:
                pflags[key] = hdul[0].header[key]
        snap[-1] = pflags
    return snap


def _restore_sci_wcs_snapshot(path: Path, snap: dict[int, dict[str, Any]]) -> None:
    """Rewrite SCI WCS (+ primary ST123 flags) from :func:`_snapshot_sci_wcs`."""

    with as_datamodel(path).open(mode='update', memmap=False) as hdul:
        for idx, values in snap.items():
            if idx < 0:
                continue
            if idx >= len(hdul):
                continue
            hdr = hdul[idx].header
            for key, val in values.items():
                hdr[key] = val
        pflags = snap.get(-1) or {}
        for key in ('ST123HAR', 'ST123HRA', 'ST123HDE', 'ST123HNC', 'ST123CHP'):
            if key in pflags:
                hdul[0].header[key] = pflags[key]
            elif key in hdul[0].header:
                del hdul[0].header[key]
        hdul.flush()


def _hst_visit_key(path: Path) -> str:
    """
    Coarse HST visit / obset key for splitting mixed archives.

    Prefer ``ROOTNAME`` (ipppssoot) chars [:6]; fall back to the JHAT stem.
    Distinct programs/visits (e.g. ``ie9801`` vs ``iejn02``) must not share a
    single pipeline-relative restore - their calibrated relative WCS differ.
    """

    try:
        with as_datamodel(path).open(memmap=True) as hdul:
            for hdu in hdul:
                root = hdu.header.get('ROOTNAME') or hdu.header.get('ROOT')
                if root:
                    root = str(root).strip().lower()
                    if len(root) >= 6:
                        return root[:6]
    except Exception:
        pass
    stem = path.name.lower()
    for suf in ('_jhat.fits', '_flc.fits', '_flt.fits', '_c0m.fits', '.fits'):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break
    return stem[:6] if len(stem) >= 6 else stem


def measure_hst_sky_offset_vs_gaia(
    path: str | Path,
    *,
    max_offset_arcsec: float = HST_ABS_OFFSET_MAX_ARCSEC,
    nbright: int = 400,
    min_matches: int = 12,
) -> dict[str, Any]:
    """
    Absolute sky offset of one frame vs Gaia (Vizier), via detection matching.

    Matches detections to Gaia on sky (RA/Dec) only - avoids
    ``all_world2pix`` failures on pathological WFPC2 WCS solutions that break
    refcat x/y projection. Pair offsets are histogrammed from *all* Gaia
    neighbours inside ``max_offset_arcsec`` so a coherent 1-5" shift is not
    lost to nearest-neighbour chance pairs.

    Returns the same key shape as :func:`measure_hst_sky_offset_2dhist`
    (``ok``, ``dra_deg``, ``ddec_deg``, ``abs_arcsec``, ...).
    """
    import numpy as np
    from astropy.coordinates import SkyCoord
    from astropy.stats import sigma_clipped_stats
    from astropy.wcs import WCS
    from photutils.detection import DAOStarFinder
    import astropy.units as u

    from st123.stages.alignment.gaia_catalog import (
        default_gaia_cache_dir,
        fetch_gaia_cone,
        load_gaia_cache,
    )

    stats: dict[str, Any] = {
        'path': str(Path(path)),
        'method': 'gaia_match',
        'ok': False,
        'n_match': 0,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
        'peak_count': 0,
    }
    path = Path(path).expanduser().resolve()
    try:
        # Prefer the field cache (or a CRVAL cone) and skip cut_gaia_sources -
        # WFPC2 WCS often fails all_world2pix during the image footprint cut.
        gaia = None
        cache_dir = default_gaia_cache_dir(path)
        if cache_dir is not None:
            cached, _meta = load_gaia_cache(cache_dir)
            if cached is not None and len(cached) >= int(min_matches):
                gaia = cached
        if gaia is None:
            with as_datamodel(path).open(memmap=True) as hdul:
                idxs = _sci_hdu_indices(hdul)
                if not idxs:
                    return stats
                hdr = hdul[idxs[0]].header
                ra0 = float(hdr.get('CRVAL1') or hdul[0].header.get('CRVAL1'))
                dec0 = float(hdr.get('CRVAL2') or hdul[0].header.get('CRVAL2'))
            gaia = fetch_gaia_cone(
                SkyCoord(ra0 * u.deg, dec0 * u.deg),
                0.08 * u.deg,
            )
        if gaia is None or len(gaia) < int(min_matches):
            stats['error'] = 'insufficient_gaia'
            return stats
        c_ref = SkyCoord(
            np.asarray(gaia['ra'], dtype=float) * u.deg,
            np.asarray(gaia['dec'], dtype=float) * u.deg,
        )

        best: dict[str, Any] | None = None
        with as_datamodel(path).open(memmap=True) as hdul:
            idxs = _sci_hdu_indices(hdul)
            if not idxs:
                return stats
            for sci_i in idxs:
                ext = hdul[sci_i]
                data = np.asarray(ext.data, dtype=float)
                try:
                    wcs = WCS(ext.header, hdul, naxis=2)
                except Exception:
                    continue
                mask = ~np.isfinite(data)
                _, med, std = sigma_clipped_stats(
                    data, mask=mask, sigma=3.0, maxiters=5
                )
                if not np.isfinite(std) or std <= 0:
                    continue
                tbl = DAOStarFinder(fwhm=2.5, threshold=5.0 * std)(
                    data - med, mask=mask
                )
                if tbl is None or len(tbl) < int(min_matches):
                    continue
                xcol = 'x_centroid' if 'x_centroid' in tbl.colnames else 'xcentroid'
                ycol = 'y_centroid' if 'y_centroid' in tbl.colnames else 'ycentroid'
                tbl.sort('flux')
                tbl.reverse()
                tbl = tbl[: int(nbright)]
                try:
                    ra_img, dec_img = wcs.pixel_to_world_values(
                        np.asarray(tbl[xcol], dtype=float),
                        np.asarray(tbl[ycol], dtype=float),
                    )
                except Exception:
                    continue
                c_img = SkyCoord(
                    np.asarray(ra_img, dtype=float) * u.deg,
                    np.asarray(dec_img, dtype=float) * u.deg,
                )
                # All-pairs inside the search radius. NN matching at 5-15"
                # prefers chance close pairs and hides a coherent 2-3" peak.
                dra_as_arr, ddec_as_arr, dec0 = _sky_offset_pairs_arcsec(
                    c_img,
                    c_ref,
                    float(max_offset_arcsec),
                    all_pairs=True,
                )
                n_pairs = int(dra_as_arr.size)
                if n_pairs < int(min_matches):
                    continue
                hist = histogram_sky_offset(
                    dra_as_arr,
                    ddec_as_arr,
                    max_offset_arcsec=float(max_offset_arcsec),
                    bin_arcsec=0.1,
                    min_peak=max(int(min_matches) // 2, 8),
                    exclude_zero_arcsec=0.35,
                )
                if hist.get('ok'):
                    dra_as = float(hist['dra_arcsec'])
                    ddec_as = float(hist['ddec_arcsec'])
                    peak = int(hist.get('peak_count') or n_pairs)
                    n = peak
                    method = 'gaia_2dhist'
                    cosdec = float(np.cos(np.radians(dec0)))
                else:
                    # All-pairs median is chance-dominated; NN is the fallback.
                    dra_nn, ddec_nn, dec0 = _sky_offset_pairs_arcsec(
                        c_img,
                        c_ref,
                        float(max_offset_arcsec),
                        all_pairs=False,
                    )
                    n = int(dra_nn.size)
                    if n < int(min_matches):
                        continue
                    dra_as = float(np.median(dra_nn))
                    ddec_as = float(np.median(ddec_nn))
                    peak = n
                    method = 'gaia_match'
                    hist = {
                        'peak_mode': 'nn_median',
                        'peak_core': 0,
                        'peak_outer': 0,
                    }
                    cosdec = float(np.cos(np.radians(dec0)))
                dra_m = dra_as / (3600.0 * cosdec) if cosdec else 0.0
                ddec_m = ddec_as / 3600.0
                cand = {
                    'ok': True,
                    'n_match': n,
                    'peak_count': peak,
                    'dra_deg': dra_m,
                    'ddec_deg': ddec_m,
                    'dra_arcsec': dra_as,
                    'ddec_arcsec': ddec_as,
                    'abs_arcsec': float(np.hypot(dra_as, ddec_as)),
                    'sci_ext': int(sci_i),
                    'method': method,
                    'peak_mode': hist.get('peak_mode'),
                    'peak_core': hist.get('peak_core'),
                    'peak_outer': hist.get('peak_outer'),
                }
                if best is None or cand['peak_count'] > best['peak_count']:
                    best = cand
        if best is not None:
            stats.update(best)
    except Exception as exc:
        stats['error'] = f'{type(exc).__name__}: {exc}'
    return stats


def apply_common_abs_shift_vs_ref(
    frames: list[Path],
    abs_ref: Path | None,
    *,
    max_abs_offset_arcsec: float = HST_ABS_OFFSET_MAX_ARCSEC,
    min_apply_arcsec: float = 0.005,
    allow_gaia_fallback: bool = True,
) -> dict[str, Any]:
    """
    Apply one common CRVAL shift so the visit's deepest frame matches *abs_ref*.

    Used after within-visit relative harmonize so multi-visit filter groups share
    an absolute frame before AstroDrizzle. When the coadd/image 2-D hist tie
    fails, fall back to a Gaia match on the visit anchor (same common shift).

    A 2-D histogram vs an HST coadd may recover WFPC2 pipeline errors of
    ~1" (the search radius is *max_abs_offset_arcsec*). Those shifts are
    applied. Gaia fallback keeps the smaller JWST-style apply cap so a
    false catalog peak cannot walk the visit.
    """

    paths = [Path(p).resolve() for p in frames]
    report: dict[str, Any] = {
        'ok': False,
        'n_frames': len(paths),
        'abs_ref': str(abs_ref) if abs_ref else None,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
        'applied': False,
        'method': None,
    }
    if not paths:
        return report
    live = [p for p in paths if _frame_exptime(p) > 0]
    if not live:
        report['error'] = 'no live frames (EXPTIME/EXPFLAG)'
        return report
    if len(live) < len(paths):
        log.warning(
            'Visit abs retie: skipping %d dead/zero-exptime frame(s)',
            len(paths) - len(live),
        )
    paths = live
    anchor = max(paths, key=_frame_exptime)
    report['anchor'] = str(anchor)

    off: dict[str, Any] = {'ok': False}
    if abs_ref is not None and Path(abs_ref).is_file():
        overlap = measured_sky_overlap_fraction(anchor, abs_ref)
        report['abs_ref_overlap'] = overlap
        # Known disjoint footprints: a 2dhist still returns a chance peak
        # (sn2017bzb WFPC2 vs ACS F814W locked at 1.4") and the source
        # detection on the coadd is the slow part of visit harmonize.
        if overlap is not None and overlap < HST_OPTICAL_RETIE_MIN_OVERLAP:
            log.info(
                'Visit abs retie: skip image probe %s vs %s '
                '(overlap %.3f < %.2f)',
                anchor.name,
                Path(abs_ref).name,
                overlap,
                HST_OPTICAL_RETIE_MIN_OVERLAP,
            )
        else:
            off = measure_hst_sky_offset_2dhist(
                anchor,
                abs_ref,
                max_offset_arcsec=max_abs_offset_arcsec,
            )
        report['probe'] = {
            'ok': bool(off.get('ok')),
            'abs_arcsec': off.get('abs_arcsec'),
            'dra_arcsec': off.get('dra_arcsec'),
            'ddec_arcsec': off.get('ddec_arcsec'),
            'peak_count': off.get('peak_count'),
        }
        if off.get('ok'):
            report['method'] = 'abs_ref_2dhist'

    if not off.get('ok') and allow_gaia_fallback:
        log.info(
            'Visit abs retie: coadd/image probe failed for %s; trying Gaia',
            anchor.name,
        )
        off = measure_hst_sky_offset_vs_gaia(
            anchor, max_offset_arcsec=max_abs_offset_arcsec
        )
        report['gaia_probe'] = {
            'ok': bool(off.get('ok')),
            'abs_arcsec': off.get('abs_arcsec'),
            'dra_arcsec': off.get('dra_arcsec'),
            'ddec_arcsec': off.get('ddec_arcsec'),
            'n_match': off.get('n_match'),
        }
        if off.get('ok'):
            report['method'] = 'gaia_match'
            report['abs_ref'] = 'Gaia'

    if not off.get('ok'):
        return report
    abs_as = float(off['abs_arcsec'])
    report['ok'] = True
    report['dra_arcsec'] = float(off['dra_arcsec'])
    report['ddec_arcsec'] = float(off['ddec_arcsec'])
    report['abs_arcsec'] = abs_as
    if abs_as < float(min_apply_arcsec):
        return report
    # Gaia NN matching can false-lock at large radius; 2dhist vs an HST
    # coadd is the WFPC2 pipeline-WCS recovery path (search ~5").
    max_apply = float(FRAME_ABS_RETIE_MAX_APPLY_ARCSEC)
    if report.get('method') == 'abs_ref_2dhist':
        max_apply = float(max_abs_offset_arcsec)
    if abs_as > max_apply:
        report['skipped_large'] = True
        log.warning(
            'Visit abs retie skip %s: |Delta|=%.3f" > max apply %.3f" (%s)',
            anchor.name,
            abs_as,
            max_apply,
            report.get('method'),
        )
        return report
    peak = int(off.get('peak_count') or off.get('n_match') or 0)
    if peak and peak < int(FRAME_ABS_RETIE_MIN_PEAK) and report.get('method') == 'abs_ref_2dhist':
        report['skipped_weak_peak'] = True
        log.warning(
            'Visit abs retie skip %s: weak 2dhist peak=%d < %d',
            anchor.name,
            peak,
            FRAME_ABS_RETIE_MIN_PEAK,
        )
        return report
    dra_deg = -float(off['dra_deg'])
    ddec_deg = -float(off['ddec_deg'])
    for path in paths:
        with as_datamodel(path).open(mode='update', memmap=False) as hdul:
            apply_sky_translation_to_sci(
                hdul,
                dra_deg,
                ddec_deg,
                comment=f'st123: visit common abs ({report["method"]})',
            )
            hdul[0].header['ST123VAB'] = (
                True,
                'st123: visit-level abs retie to shared ref',
            )
            hdul[0].header['ST123VAM'] = (
                str(report['method'] or ''),
                'st123: visit abs retie method',
            )
            hdul.flush()
    report['applied'] = True
    log.info(
        'Visit abs retie %s -> %s (%s): applied opposite of dRA=%+.3f" dDec=%+.3f" '
        '(|Delta|=%.3f") on %d frame(s)',
        anchor.name,
        report.get('abs_ref'),
        report.get('method'),
        off['dra_arcsec'],
        off['ddec_arcsec'],
        abs_as,
        len(paths),
    )
    return report


def validate_hst_visits_internal_alignment(
    frames: list[str | Path],
    *,
    max_coherent_arcsec: float = HST_INTERNAL_ALIGN_MAX_ARCSEC,
    min_matches: int = 12,
) -> dict[str, Any]:
    """
    Within-visit internal QA for mixed archives (cross-visit pairs ignored).
    """
    from collections import defaultdict

    paths = [Path(p).expanduser().resolve() for p in frames]
    by_visit: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        by_visit[_hst_visit_key(p)].append(p)
    visit_rows: list[dict[str, Any]] = []
    all_ok = True
    max_abs = 0.0
    for vid, vpaths in sorted(by_visit.items()):
        if len(vpaths) < 2:
            visit_rows.append({'visit': vid, 'n_frames': 1, 'ok': True, 'max_abs_arcsec': 0.0})
            continue
        qa = validate_hst_group_internal_alignment(
            vpaths,
            max_coherent_arcsec=max_coherent_arcsec,
            min_matches=min_matches,
        )
        row = {
            'visit': vid,
            'n_frames': len(vpaths),
            'ok': bool(qa.get('ok')),
            'max_abs_arcsec': qa.get('max_abs_arcsec'),
            'failed_pairs': qa.get('failed_pairs'),
        }
        visit_rows.append(row)
        all_ok = all_ok and bool(qa.get('ok'))
        if qa.get('max_abs_arcsec') is not None:
            max_abs = max(max_abs, float(qa['max_abs_arcsec']))
    return {
        'ok': all_ok,
        'max_abs_arcsec': max_abs,
        'n_visits': len(by_visit),
        'visits': visit_rows,
        'scope': 'within_visit',
    }


def restore_pipeline_relative_wcs_with_common_shift(
    frames: list[Path],
    *,
    dra_deg: float,
    ddec_deg: float,
) -> list[dict[str, Any]]:
    """
    Reset each JHAT MEF SCI WCS to its calibrated raw sibling, then apply one
    common sky shift. Preserves pipeline dither / chip geometry.
    """

    rows: list[dict[str, Any]] = []
    for path in frames:
        raw = _raw_sibling_for_jhat(path)
        row: dict[str, Any] = {
            'path': str(path),
            'raw': str(raw) if raw else None,
            'applied': False,
            'n_sci': 0,
        }
        if raw is None:
            log.warning('No raw sibling for %s; cannot restore relative WCS', path.name)
            rows.append(row)
            continue
        with as_datamodel(raw).open(memmap=True) as raw_hdul, as_datamodel(path).open(mode='update', memmap=False) as jhat_hdul:
            raw_idxs = _sci_hdu_indices(raw_hdul)
            jhat_idxs = _sci_hdu_indices(jhat_hdul)
            n = min(len(raw_idxs), len(jhat_idxs))
            row['n_sci'] = n
            if n <= 0:
                log.warning(
                    'No SCI HDUs to restore relative WCS on %s', path.name
                )
                rows.append(row)
                continue
            for k in range(n):
                src = raw_hdul[raw_idxs[k]].header
                dst = jhat_hdul[jhat_idxs[k]].header
                for key in _WCS_COPY_KEYS:
                    if key in src:
                        dst[key] = src[key]
            apply_sky_translation_to_sci(
                jhat_hdul,
                float(dra_deg),
                float(ddec_deg),
                sci_indices=jhat_idxs[:n],
                comment='st123: common group abs shift on pipeline WCS',
            )
            dec0 = float(jhat_hdul[jhat_idxs[0]].header.get('CRVAL2', 0.0))
            import numpy as np

            dra_as = float(dra_deg) * 3600.0 * float(np.cos(np.radians(dec0)))
            ddec_as = float(ddec_deg) * 3600.0
            jhat_hdul[0].header['ST123HAR'] = (
                True,
                'st123: pipeline-relative WCS + common abs shift',
            )
            jhat_hdul[0].header['ST123HRA'] = (dra_as, '[arcsec] common dRA cos(Dec)')
            jhat_hdul[0].header['ST123HDE'] = (ddec_as, '[arcsec] common dDec')
            jhat_hdul[0].header['ST123CHP'] = (
                False,
                'st123: per-SCI CRPIX refine cleared by relative restore',
            )
            jhat_hdul.flush()
            row['applied'] = True
            row['dra_arcsec'] = dra_as
            row['ddec_arcsec'] = ddec_as
        rows.append(row)
        log.info(
            'Restored pipeline WCS + common shift on %s (dRA=%+.3f" dDec=%+.3f")',
            path.name,
            row.get('dra_arcsec', 0.0),
            row.get('ddec_arcsec', 0.0),
        )
    return rows


def _visit_cross_filter_relative_offset(
    path: Path,
    anchor: Path,
    *,
    max_offset_arcsec: float,
) -> dict[str, Any]:
    """
    Relative sky offset for cross-filter visit harmonize.

    Prefer catalog 2-D hist, then pixel matches, then image xcorr / galaxy
    peak (crowded / WFPC2 cases where source catalogs disagree). Sparse UV
    frames never use morphological image locks against optical anchors.
    """
    off = measure_hst_sky_offset_2dhist(
        path, anchor, max_offset_arcsec=max_offset_arcsec
    )
    if off.get('ok'):
        off = dict(off)
        off['method'] = off.get('method') or '2dhist'
        return off
    off = measure_hst_frame_relative_offset_pixel(
        path, anchor, min_matches=8
    )
    if off.get('ok'):
        off = dict(off)
        off['method'] = off.get('method') or 'pixel'
        return off
    # No galaxy-peak / image-xcorr fallbacks: morphology is not a valid
    # calibrator for most HST fields (blank / HUDF / multi-peak hosts).
    return {'ok': False, 'error': 'relative_match_failed'}


def harmonize_hst_visits_across_filters(
    frames: Sequence[str | Path],
    *,
    abs_ref: str | Path | None = None,
    max_internal_arcsec: float = 0.25,
    max_abs_offset_arcsec: float = HST_ABS_OFFSET_MAX_ARCSEC,
    min_apply_arcsec: float = 0.005,
    image_lock_apply_arcsec: float = 1.0,
) -> dict[str, Any]:
    """
    Within each HST visit, put **all filters** on one relative + absolute frame.

    Per-filter harmonize can Gaia-retie only the F555W members of a visit while
    skipping an "already aligned" F814W pair, leaving a ~0.05" inter-filter
    split. This pass:

    1. Groups JHAT frames by visit key (ignoring filter).
    2. Shifts every frame onto the deepest visit anchor (2-D hist, pixel,
       image xcorr, or galaxy peak).
    3. Applies one common absolute retie (abs_ref / Gaia) to the whole visit.

    Image-lock offsets up to *image_lock_apply_arcsec* are applied even when
    they exceed *max_internal_arcsec* (catalog gate); those rows stay ``ok``
    so visit_cross_filter does not hard-fail crowded ACS/WFC3 visits (#7, #11).
    """
    from collections import defaultdict

    paths = [Path(p).expanduser().resolve() for p in frames if Path(p).is_file()]
    abs_ref_path = Path(abs_ref).expanduser().resolve() if abs_ref else None
    if abs_ref_path is not None and not abs_ref_path.is_file():
        abs_ref_path = None

    by_visit: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        by_visit[_hst_visit_key(p)].append(p)

    log.info(
        'Visit cross-filter: %d visit(s), %d frame(s)',
        len(by_visit),
        len(paths),
    )
    report: dict[str, Any] = {
        'ok': True,
        'method': 'visit_cross_filter',
        'n_visits': len(by_visit),
        'abs_ref': str(abs_ref_path) if abs_ref_path else None,
        'visits': [],
    }
    for vid, vpaths in sorted(by_visit.items()):
        uniq = sorted({p.resolve() for p in vpaths})
        row: dict[str, Any] = {
            'visit': vid,
            'n_frames': len(uniq),
            'ok': True,
            'relative': [],
            'abs_retie': None,
        }
        if not uniq:
            report['visits'].append(row)
            continue

        anchor = max(uniq, key=_frame_exptime)
        row['anchor'] = str(anchor)
        for path in uniq:
            if path == anchor:
                continue
            off = _visit_cross_filter_relative_offset(
                path,
                anchor,
                max_offset_arcsec=max_abs_offset_arcsec,
            )
            if not off.get('ok'):
                # Soft: leave prior WCS; do not fail the whole visit (#7/#11).
                row['relative'].append(
                    {
                        'path': str(path),
                        'ok': True,
                        'skipped': True,
                        'applied': False,
                        'error': off.get('error') or 'relative_match_failed',
                        'method': off.get('method'),
                    }
                )
                log.warning(
                    'Visit cross-filter: no relative tie for %s vs %s (%s); '
                    'keeping prior WCS',
                    path.name,
                    anchor.name,
                    off.get('error') or 'relative_match_failed',
                )
                continue
            abs_as = float(off.get('abs_arcsec') or 0.0)
            method = str(off.get('method') or '')
            image_lock = method in ('image_xcorr', 'smooth_peak')
            apply_cap = (
                float(image_lock_apply_arcsec)
                if image_lock
                else float(max_internal_arcsec)
            )
            entry = {
                'path': str(path),
                'ok': True,
                'abs_arcsec': abs_as,
                'dra_arcsec': float(off.get('dra_arcsec') or 0.0),
                'ddec_arcsec': float(off.get('ddec_arcsec') or 0.0),
                'applied': False,
                'method': method,
            }
            if abs_as > apply_cap:
                # Too large even for image-lock: skip apply, keep prior WCS.
                entry['skipped'] = True
                entry['error'] = (
                    f'relative |Delta|={abs_as:.3f}" > {apply_cap:.3f}" '
                    f'(method={method or "unknown"})'
                )
                row['relative'].append(entry)
                log.warning(
                    'Visit cross-filter: |Delta|=%.3f" for %s exceeds %.3f" '
                    '(%s); keeping prior WCS',
                    abs_as,
                    path.name,
                    apply_cap,
                    method or 'unknown',
                )
                continue
            if abs_as >= float(min_apply_arcsec):
                dra_deg = off.get('dra_deg')
                ddec_deg = off.get('ddec_deg')
                if dra_deg is None and off.get('dra_arcsec') is not None:
                    # Image probes sometimes only stamp arcsec.
                    dra_deg = float(off['dra_arcsec']) / 3600.0
                    ddec_deg = float(off['ddec_arcsec']) / 3600.0
                with as_datamodel(path).open(mode='update', memmap=False) as hdul:
                    apply_sky_translation_to_sci(
                        hdul,
                        -float(dra_deg),
                        -float(ddec_deg),
                        comment='st123: visit cross-filter relative',
                    )
                    hdul[0].header['ST123VXF'] = (
                        True,
                        'st123: visit cross-filter relative to deepest',
                    )
                    hdul.flush()
                entry['applied'] = True
                entry['dra_arcsec'] = -float(off.get('dra_arcsec') or 0.0)
                entry['ddec_arcsec'] = -float(off.get('ddec_arcsec') or 0.0)
            row['relative'].append(entry)

        # UV-only visits: keep UV_GAIA (no pipeline restore / morphology), then
        # optional catalog refine onto the Gaia-aligned optical L3 hub.
        if uniq and all(_jhat_is_uv_sparse(p) for p in uniq):
            row['abs_retie'] = refine_hst_uv_gaia_to_abs_l3(
                uniq,
                abs_ref_path,
            )
            log.info(
                'Visit cross-filter %s: UV-sparse visit (%d frame(s)); '
                'UV->L3 refine applied=%s |Delta|=%.3f"',
                vid,
                len(uniq),
                bool((row.get('abs_retie') or {}).get('applied')),
                float((row.get('abs_retie') or {}).get('abs_arcsec') or 0.0),
            )
        else:
            row['abs_retie'] = apply_common_abs_shift_vs_ref(
                uniq,
                abs_ref_path,
                max_abs_offset_arcsec=max_abs_offset_arcsec,
                min_apply_arcsec=min_apply_arcsec,
                # Prefer abs_ref image; Gaia is optional (Vizier may be down).
                allow_gaia_fallback=True,
            )
        n_rel = sum(1 for r in row['relative'] if r.get('applied'))
        n_skip = sum(1 for r in row['relative'] if r.get('skipped'))
        if n_rel or (row.get('abs_retie') or {}).get('applied') or n_skip:
            log.info(
                'Visit cross-filter harmonize %s: %d frame(s), '
                'relative-shifted %d, skipped %d, abs_retie=%s',
                vid,
                len(uniq),
                n_rel,
                n_skip,
                (row.get('abs_retie') or {}).get('method'),
            )
        report['visits'].append(row)
    return report


def harmonize_hst_group_wcs(
    frames: list[str | Path],
    *,
    max_internal_arcsec: float = HST_INTERNAL_ALIGN_MAX_ARCSEC,
    match_radius_arcsec: float = 1.0,
    min_matches: int = 12,
    min_correct_arcsec: float = 0.008,
    max_iters: int = 4,
    anchor: str | Path | None = None,
    refcat: str | Path | None = None,
    abs_ref: str | Path | None = None,
    max_abs_offset_arcsec: float = HST_ABS_OFFSET_MAX_ARCSEC,
    force: bool = False,
    allow_visit_split: bool = True,
) -> dict[str, Any]:
    """
    Force relative WCS agreement among L2 frames before AstroDrizzle.

    Independent JHAT / per-chip CRPIX solutions often break the pipeline's
    intra-visit dither WCS (classic drizzle ghosting). This restores each
    frame's calibrated-raw SCI WCS (preserving dithers) and applies **one
    common** absolute sky shift measured with a 2-D offset histogram vs
    *abs_ref* (default: F814 coadd or F625), searching up to
    *max_abs_offset_arcsec* (default 5"). Small-radius catalog matches are
    not used for the absolute tie - they false-lock near 0".

    Mixed multi-visit / multi-program archives are split by visit key before
    pipeline-relative restore (cross-visit residuals are left for mosaic).
    When a restore would leave the group worse than *max_internal_arcsec*,
    the pre-restore JHAT WCS is reinstated and the report returns
    ``ok=False`` with ``method='jhat_kept_unharmonized'`` (no raise).
    """
    import numpy as np
    from collections import defaultdict

    del match_radius_arcsec, min_correct_arcsec, max_iters, refcat  # API compat
    paths = [Path(p).expanduser().resolve() for p in frames]
    abs_ref_path = Path(abs_ref).expanduser().resolve() if abs_ref else None
    if abs_ref_path is None and paths:
        abs_ref_path = find_hst_abs_ref_image(paths[0].parent)
    report: dict[str, Any] = {
        'n_frames': len(paths),
        'anchor': None,
        'method': 'pipeline_relative_common_shift',
        'abs_ref': str(abs_ref_path) if abs_ref_path else None,
        'corrections': [],
        'pre': None,
        'post': None,
        'ok': True,
        'iterations': 0,
        'common_dra_arcsec': 0.0,
        'common_ddec_arcsec': 0.0,
    }
    qa_kw = dict(
        max_coherent_arcsec=max_internal_arcsec,
        min_matches=min_matches,
    )
    if len(paths) < 2:
        report['pre'] = validate_hst_group_internal_alignment(paths, **qa_kw)
        report['post'] = report['pre']
        return report

    if anchor is not None:
        anchor_path = Path(anchor).expanduser().resolve()
    else:
        anchor_path = max(paths, key=_frame_exptime)
    if anchor_path not in paths:
        raise FileNotFoundError(f'anchor {anchor_path} not in group')
    report['anchor'] = str(anchor_path)

    # Sparse UV groups already sit on Gaia CRPIX (UV_GAIA). Do not restore
    # pipeline WCS / morphology-polish onto optical L3. Catalog refine onto
    # the Gaia-aligned optical hub runs once in visit cross-filter (after
    # within-visit relative), not here.
    if paths and all(_jhat_is_uv_sparse(p) for p in paths):
        report['pre'] = validate_hst_group_internal_alignment(paths, **qa_kw)
        report['post'] = report['pre']
        report['method'] = 'uv_sparse_keep_gaia'
        report['ok'] = True
        log.info(
            'Skipping pipeline/optical abs retie for UV-sparse group around %s '
            '(%d frame(s); keep Gaia WCS; L3 refine deferred to visit pass)',
            anchor_path.name,
            len(paths),
        )
        return report

    # Multi-visit filter groups: pipeline-relative WCS is only coherent within
    # a visit. Split *before* expensive full-group QA; leave cross-visit for mosaic.
    by_visit: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        by_visit[_hst_visit_key(p)].append(p)
    if allow_visit_split and len(by_visit) > 1:
        log.info(
            'Splitting %d-frame group into %d visit(s) for harmonize: %s',
            len(paths),
            len(by_visit),
            ', '.join(f'{k}:{len(v)}' for k, v in sorted(by_visit.items())),
        )
        sub_reports: list[dict[str, Any]] = []
        all_ok = True
        for vid, vpaths in sorted(by_visit.items()):
            if len(vpaths) < 2:
                sub = {
                    'visit': vid,
                    'n_frames': len(vpaths),
                    'ok': True,
                    'method': 'singleton_visit',
                }
            else:
                sub = harmonize_hst_group_wcs(
                    vpaths,
                    max_internal_arcsec=max_internal_arcsec,
                    min_matches=min_matches,
                    abs_ref=abs_ref_path,
                    max_abs_offset_arcsec=max_abs_offset_arcsec,
                    force=force,
                    allow_visit_split=False,
                )
                sub['visit'] = vid
            # Tie every visit (incl. singletons) to the shared abs_ref so a
            # multi-visit filter coadd does not ghost at the ~0.1-0.2" level.
            # Gaia fallback covers visits where coadd 2-D hist matching fails
            # (e.g. sparse WFPC2 epochs vs a modern ACS/WFC3 abs_ref).
            if bool(sub.get('ok')):
                ref_for_retie = (
                    abs_ref_path
                    if abs_ref_path is not None and abs_ref_path.is_file()
                    else None
                )
                sub['abs_retie'] = apply_common_abs_shift_vs_ref(
                    vpaths,
                    ref_for_retie,
                    max_abs_offset_arcsec=max_abs_offset_arcsec,
                    allow_gaia_fallback=True,
                )
            sub_reports.append(sub)
            all_ok = all_ok and bool(sub.get('ok'))
        report['method'] = 'visit_split_harmonize'
        report['subgroups'] = sub_reports
        report['ok'] = all_ok
        # Avoid O(n^2) full-group QA across visits; summarize from subgroups.
        sub_max = [
            float((s.get('post') or s.get('pre') or {}).get('max_abs_arcsec') or 0.0)
            for s in sub_reports
            if (s.get('post') or s.get('pre')) is not None
        ]
        report['pre'] = {
            'ok': False,
            'max_abs_arcsec': max(sub_max) if sub_max else None,
            'note': 'multi-visit; per-visit QA only',
        }
        report['post'] = {
            'ok': all_ok,
            'max_abs_arcsec': max(sub_max) if sub_max else None,
            'n_visits': len(by_visit),
            'n_visit_ok': sum(1 for s in sub_reports if s.get('ok')),
        }
        if all_ok:
            log.info(
                'Visit-split harmonize OK for %d visit(s) (within-visit max |Delta|=%.3f")',
                len(by_visit),
                report['post']['max_abs_arcsec'] or 0.0,
            )
        else:
            log.warning(
                'Visit-split harmonize incomplete for group around %s '
                '(%d/%d visit subgroup(s) kept prior WCS / failed)',
                anchor_path.name,
                sum(1 for s in sub_reports if not s.get('ok')),
                len(sub_reports),
            )
        return report

    report['pre'] = validate_hst_group_internal_alignment(paths, **qa_kw)

    # Probe absolute offset before deciding to rewrite WCS.
    need_abs = bool(force)
    if abs_ref_path is not None and abs_ref_path.is_file() and not need_abs:
        overlap = measured_sky_overlap_fraction(anchor_path, abs_ref_path)
        report['abs_ref_overlap'] = overlap
        if overlap is not None and overlap < HST_OPTICAL_RETIE_MIN_OVERLAP:
            log.info(
                'Absolute probe skip %s vs %s (overlap %.3f < %.2f)',
                anchor_path.name,
                abs_ref_path.name,
                overlap,
                HST_OPTICAL_RETIE_MIN_OVERLAP,
            )
            probe = {'ok': False}
        else:
            probe = measure_hst_sky_offset_2dhist(
                anchor_path,
                abs_ref_path,
                max_offset_arcsec=max_abs_offset_arcsec,
            )
        report['abs_probe'] = {
            'ok': bool(probe.get('ok')),
            'abs_arcsec': probe.get('abs_arcsec'),
            'dra_arcsec': probe.get('dra_arcsec'),
            'ddec_arcsec': probe.get('ddec_arcsec'),
            'peak_count': probe.get('peak_count'),
        }
        if probe.get('ok') and float(probe['abs_arcsec']) > FRAME_ABS_TOL_ARCSEC:
            need_abs = True
            log.info(
                'Absolute probe %s vs %s: |Delta|=%.3f" (dRA=%+.3f dDec=%+.3f) -> retie',
                anchor_path.name,
                abs_ref_path.name,
                probe['abs_arcsec'],
                probe['dra_arcsec'],
                probe['ddec_arcsec'],
            )

    if report['pre']['ok'] and not need_abs:
        report['post'] = report['pre']
        log.info(
            'Group already aligned (internal max |Delta|=%.3f"; abs OK) - skip',
            report['pre']['max_abs_arcsec'],
        )
        return report

    raw_siblings = {p: _raw_sibling_for_jhat(p) for p in paths}
    # Snapshot JHAT WCS so a failed pipeline restore can be undone.
    wcs_backup = {p: _snapshot_sci_wcs(p) for p in paths}

    def _revert_jhat_wcs(reason: str) -> None:
        for p in paths:
            try:
                _restore_sci_wcs_snapshot(p, wcs_backup[p])
            except Exception as exc:
                log.error('Failed to revert JHAT WCS on %s: %s', p.name, exc)
        log.warning(
            'Reverted JHAT WCS for %d frame(s) after failed harmonize (%s)',
            len(paths),
            reason,
        )

    if not any(raw_siblings.values()):
        log.warning(
            'No raw siblings for group around %s; falling back to sibling CRVAL tweak',
            anchor_path.name,
        )
        for path in paths:
            if path == anchor_path:
                continue
            off = measure_hst_frame_relative_offset_pixel(
                path, anchor_path, min_matches=min_matches
            )
            if not off.get('ok'):
                continue
            with as_datamodel(path).open(mode='update', memmap=False) as hdul:
                apply_sky_translation_to_sci(
                    hdul,
                    -float(off['dra_deg']),
                    -float(off['ddec_deg']),
                    comment='st123: sibling relative harmonize',
                )
                hdul[0].header['ST123HAR'] = True
                hdul.flush()
            report['corrections'].append(
                {
                    'path': str(path),
                    'dra_arcsec': -float(off['dra_arcsec']),
                    'ddec_arcsec': -float(off['ddec_arcsec']),
                }
            )
    else:
        # Skip restoring frames that are themselves the abs reference.
        if abs_ref_path is not None and any(
            p.resolve() == abs_ref_path for p in paths
        ):
            report['post'] = report['pre']
            report['method'] = 'abs_ref_group_skip'
            log.info('Skipping harmonize for abs-ref group (%s)', abs_ref_path.name)
            return report

        # 1) Restore pipeline WCS (relative OK, absolute = pipeline).
        restore_pipeline_relative_wcs_with_common_shift(
            paths, dra_deg=0.0, ddec_deg=0.0
        )
        # 2) Absolute via 2-D histogram vs abs_ref (handles up to ~5").
        dra_deg = ddec_deg = 0.0
        if abs_ref_path is not None and abs_ref_path.is_file():
            abs_off = measure_hst_sky_offset_2dhist(
                anchor_path,
                abs_ref_path,
                max_offset_arcsec=max_abs_offset_arcsec,
            )
            if abs_off.get('ok'):
                # img-ref -> apply -Delta to CRVAL.
                dra_deg = -float(abs_off['dra_deg'])
                ddec_deg = -float(abs_off['ddec_deg'])
                report['method'] = 'pipeline_relative_2dhist_abs'
                log.info(
                    '2D-hist abs %s -> %s: img-ref dRA=%+.3f" dDec=%+.3f" '
                    '(peak n=%d); applying opposite to group',
                    anchor_path.name,
                    abs_ref_path.name,
                    abs_off['dra_arcsec'],
                    abs_off['ddec_arcsec'],
                    abs_off['peak_count'],
                )
            else:
                log.warning(
                    '2D-hist abs failed for %s vs %s (pairs=%d peak=%d); '
                    'keeping the JHAT WCS',
                    anchor_path.name,
                    abs_ref_path.name,
                    abs_off.get('n_pairs', 0),
                    abs_off.get('peak_count', 0),
                )
                _revert_jhat_wcs('2d-hist abs failed')
                # Soft-keep prior JHAT WCS (same class as pipeline-restore
                # abort). Do not MidRun-fail the align stage for one filter.
                report['method'] = 'jhat_kept_unharmonized'
                report['post'] = validate_hst_group_internal_alignment(
                    paths, **qa_kw
                )
                report['ok'] = False
                return report
        else:
            report['method'] = 'pipeline_relative_only'
            log.warning('No abs_ref for %s; leaving pipeline absolute WCS', anchor_path.name)

        if abs(dra_deg) > 0 or abs(ddec_deg) > 0:
            for path in paths:
                with as_datamodel(path).open(mode='update', memmap=False) as hdul:
                    apply_sky_translation_to_sci(
                        hdul,
                        dra_deg,
                        ddec_deg,
                        comment='st123: common 2dhist abs shift',
                    )
                    dec0 = float(
                        hdul[_sci_hdu_indices(hdul)[0]].header.get('CRVAL2', 0.0)
                    )
                    dra_as = dra_deg * 3600.0 * float(np.cos(np.radians(dec0)))
                    ddec_as = ddec_deg * 3600.0
                    hdul[0].header['ST123HRA'] = (
                        dra_as,
                        '[arcsec] common dRA cos(Dec)',
                    )
                    hdul[0].header['ST123HDE'] = (
                        ddec_as,
                        '[arcsec] common dDec',
                    )
                    if abs_ref_path is not None:
                        hdul[0].header['ST123HNC'] = (
                            abs_ref_path.name,
                            'absolute reference for common shift',
                        )
                    hdul.flush()
            report['common_dra_arcsec'] = float(
                dra_deg * 3600.0 * np.cos(np.radians(55.35))
            )
            report['common_ddec_arcsec'] = float(ddec_deg * 3600.0)
        report['iterations'] = 1
        report['corrections'] = [{'path': str(p), 'restored': True} for p in paths]
        log.info(
            'Pipeline-relative restore + common abs on %d frames: dRA=%+.3f" dDec=%+.3f"',
            len(paths),
            report['common_dra_arcsec'],
            report['common_ddec_arcsec'],
        )

    report['post'] = validate_hst_group_internal_alignment(paths, **qa_kw)
    report['ok'] = bool(report['post']['ok'])
    if not report['ok']:
        reason = (
            f'max |Delta|={report["post"]["max_abs_arcsec"]:.3f}" > '
            f'{max_internal_arcsec:.3f}"'
        )
        _revert_jhat_wcs(reason)
        # Pipeline relative can itself be incoherent (e.g. some WFC3/IR visits).
        # Fall back to pairwise CRVAL tweaks onto the anchor.
        log.info(
            'Trying sibling CRVAL harmonize for %d frame(s) after pipeline restore failed',
            len(paths),
        )
        sib_corrections: list[dict[str, Any]] = []
        for path in paths:
            if path == anchor_path:
                continue
            off = measure_hst_frame_relative_offset_pixel(
                path, anchor_path, min_matches=min_matches
            )
            if not off.get('ok'):
                continue
            with as_datamodel(path).open(mode='update', memmap=False) as hdul:
                apply_sky_translation_to_sci(
                    hdul,
                    -float(off['dra_deg']),
                    -float(off['ddec_deg']),
                    comment='st123: sibling relative after pipeline fail',
                )
                hdul[0].header['ST123HAR'] = (
                    True,
                    'st123: sibling CRVAL harmonize (pipeline relative failed)',
                )
                hdul.flush()
            sib_corrections.append(
                {
                    'path': str(path),
                    'dra_arcsec': -float(off['dra_arcsec']),
                    'ddec_arcsec': -float(off['ddec_arcsec']),
                }
            )
        report['post'] = validate_hst_group_internal_alignment(paths, **qa_kw)
        if report['post']['ok'] and sib_corrections:
            report['method'] = 'sibling_relative_after_pipeline_fail'
            report['ok'] = True
            report['corrections'] = sib_corrections
            log.info(
                'Sibling CRVAL harmonize OK: max |Delta| -> %.3f" (limit %.3f")',
                report['post']['max_abs_arcsec'],
                max_internal_arcsec,
            )
            return report
        # Sibling path also failed - reinstate pre-harmonize WCS and soft-fail.
        _revert_jhat_wcs('sibling CRVAL harmonize also failed')
        report['method'] = 'jhat_kept_unharmonized'
        report['ok'] = False
        report['post_failed'] = report['post']
        report['corrections'] = sib_corrections
        report['post'] = validate_hst_group_internal_alignment(paths, **qa_kw)
        log.warning(
            'HST group harmonize aborted; kept prior WCS (%s; failed_pairs=%s)',
            reason,
            report.get('post_failed', {}).get('failed_pairs'),
        )
        return report
    log.info(
        'Group harmonize OK: max |Delta| %.3f" -> %.3f" (limit %.3f")',
        report['pre']['max_abs_arcsec'],
        report['post']['max_abs_arcsec'],
        max_internal_arcsec,
    )
    return report


def _harmonize_filter_group_worker(job: dict[str, Any]) -> dict[str, Any]:
    """
    Harmonize one (instrument, filter) group (ProcessPool-safe).

    Frame sets are disjoint across groups; the abs-ref is read-only.
    """
    configure_worker_logging()
    # Cap BLAS/OpenMP so many workers do not oversubscribe the host.
    import os

    for key in (
        'OMP_NUM_THREADS',
        'OPENBLAS_NUM_THREADS',
        'MKL_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
    ):
        os.environ.setdefault(key, '1')

    inst = str(job['instrument'])
    filt = str(job['filter'])
    imgs = [Path(p) for p in job['images']]
    abs_ref = Path(job['abs_ref']) if job.get('abs_ref') else None
    max_internal = float(job['max_internal_arcsec'])
    try:
        harm = harmonize_hst_group_wcs(
            sorted(imgs),
            max_internal_arcsec=max_internal,
            abs_ref=abs_ref,
        )
        method = harm.get('method')
        if harm.get('ok'):
            status = 'ok'
        elif method in (
            'jhat_kept',
            'jhat_kept_unharmonized',
            'visit_split_harmonize',
        ):
            # Keep prior JHAT WCS; mosaic can still use the frames.
            status = 'skipped'
        else:
            status = 'failed'
        import gc

        gc.collect()
        return {
            'instrument': inst,
            'filter': filt,
            'status': status,
            'harmonize': harm,
            'images': [str(p) for p in imgs],
        }
    except Exception as exc:
        return {
            'instrument': inst,
            'filter': filt,
            'status': 'failed',
            'error': f'{type(exc).__name__}: {exc}',
            'images': [str(p) for p in imgs],
        }


def harmonize_hst_jhat_dir(
    jhat_dir: str | Path,
    *,
    pattern: str = '*_jhat.fits',
    max_internal_arcsec: float = HST_INTERNAL_ALIGN_MAX_ARCSEC,
    refcat: str | Path | None = None,
    abs_ref: str | Path | None = None,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """
    Harmonize every (instrument, filter) group under a JHAT directory.

    Filter groups are independent (disjoint FITS writers). When *workers*
    ``>1``, they run in a ``spawn`` process pool. Cross-filter visit retie
    always runs serially afterward as a barrier.
    """
    from collections import defaultdict

    from st123.utils.helpers import get_filter, get_instrument

    jhat = Path(jhat_dir).expanduser().resolve()
    del refcat  # absolute ties use abs_ref / 2dhist, not sparse L3 catalog matches
    abs_ref_path = (
        Path(abs_ref).expanduser().resolve()
        if abs_ref
        else find_hst_abs_ref_image(jhat)
    )
    # Mixed JWST/HST projects often share reduction/jhat; never harmonize JWST
    # products with the HST relative-WCS path.
    _hst_insts = frozenset({'acs', 'wfc3', 'wfpc2'})
    frames = sorted(
        p
        for p in jhat.glob(pattern)
        if not p.name.lower().startswith('coadd_')
        and not p.name.lower().startswith('jw')
        and 'l3_ref' not in p.parts
    )
    groups: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for p in frames:
        # Truncated JHAT MEFs still expose INSTRUME/FILTER on the primary
        # header; verify the MEF before grouping or harmonize MidRuns.
        if not hst_jhat_product_is_readable(p):
            quarantined = quarantine_unreadable_hst_jhat(p)
            log.warning(
                'Skipping unreadable JHAT frame %s%s',
                p.name,
                f' (quarantined as {quarantined.name})' if quarantined else '',
            )
            continue
        try:
            inst = get_instrument(p).split('_')[0].lower()
            filt = get_filter(p).lower()
        except Exception as exc:
            log.warning('Skipping ungroupable frame %s (%s)', p, exc)
            continue
        if inst not in _hst_insts:
            log.warning('Skipping non-HST instrument %s for %s', inst, p.name)
            continue
        groups[(inst, filt)].append(p.resolve())

    jobs: list[dict[str, Any]] = [
        {
            'instrument': inst,
            'filter': filt,
            'images': [str(p) for p in sorted(imgs)],
            'abs_ref': str(abs_ref_path) if abs_ref_path else None,
            'max_internal_arcsec': float(max_internal_arcsec),
        }
        for (inst, filt), imgs in sorted(groups.items())
    ]

    results: list[dict[str, Any]] = []
    all_imgs: list[Path] = []
    n_workers = _parallel_worker_budget(len(jobs), workers) if jobs else 1

    def _ingest(row: dict[str, Any]) -> None:
        status = row.get('status')
        inst = row.get('instrument')
        filt = row.get('filter')
        method = (row.get('harmonize') or {}).get('method')
        if status == 'skipped':
            log.warning(
                'Harmonize skipped for %s/%s (kept prior WCS; method=%s)',
                inst,
                filt,
                method,
            )
        elif status == 'failed':
            log.error(
                'Harmonize failed for %s/%s: %s',
                inst,
                filt,
                row.get('error') or method,
            )
        results.append(
            {
                'instrument': inst,
                'filter': filt,
                'status': status,
                'harmonize': row.get('harmonize'),
                **(
                    {'error': row['error']}
                    if row.get('error') and status == 'failed'
                    else {}
                ),
            }
        )
        all_imgs.extend(Path(p).resolve() for p in (row.get('images') or []))

    if n_workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            _ingest(_harmonize_filter_group_worker(job))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed

        log.info(
            'Harmonize: %d filter group(s) with %d worker(s)',
            len(jobs),
            n_workers,
        )
        ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(
            max_workers=n_workers, mp_context=ctx
        ) as pool:
            futs = {
                pool.submit(_harmonize_filter_group_worker, job): job
                for job in jobs
            }
            for fut in as_completed(futs):
                job = futs[fut]
                try:
                    _ingest(fut.result())
                except Exception as exc:
                    log.error(
                        'Harmonize worker crashed for %s/%s: %s',
                        job.get('instrument'),
                        job.get('filter'),
                        exc,
                    )
                    results.append(
                        {
                            'instrument': job.get('instrument'),
                            'filter': job.get('filter'),
                            'status': 'failed',
                            'error': f'{type(exc).__name__}: {exc}',
                        }
                    )
                    all_imgs.extend(
                        Path(p).resolve() for p in (job.get('images') or [])
                    )

    # Cross-filter visit retie: one common absolute + relative frame per visit.
    # Barrier after per-filter writers finish -- must stay serial.
    if all_imgs:
        try:
            visit_x = harmonize_hst_visits_across_filters(
                all_imgs,
                abs_ref=abs_ref_path,
            )
            # Soft: skipped relative ties keep prior WCS; mosaic continues.
            n_skip = 0
            for visit in visit_x.get('visits') or []:
                n_skip += sum(
                    1 for r in (visit.get('relative') or []) if r.get('skipped')
                )
            if visit_x.get('ok'):
                status = 'skipped' if n_skip else 'ok'
            else:
                status = 'skipped'
            if status == 'skipped':
                log.warning(
                    'Visit cross-filter harmonize soft-complete '
                    '(skipped_relative=%d); kept prior WCS where untied',
                    n_skip,
                )
            results.append(
                {
                    'instrument': 'all',
                    'filter': 'visit_cross_filter',
                    'status': status,
                    'harmonize': visit_x,
                }
            )
        except Exception as exc:
            # Soft-fail: do not abort align when cross-filter retie crashes.
            log.error('Visit cross-filter harmonize failed: %s', exc)
            results.append(
                {
                    'instrument': 'all',
                    'filter': 'visit_cross_filter',
                    'status': 'skipped',
                    'error': f'{type(exc).__name__}: {exc}',
                }
            )
    return results

def propagate_jhat_wcs_to_all_sci(
    aligned: str | Path,
    source: str | Path,
    *,
    min_shift_arcsec: float = 1e-4,
) -> dict[str, Any]:
    """
    Propagate JHAT's first-SCI sky tweak to every SCI extension.

    Upstream JHAT / TweakReg often updates only ``SCI,1`` on multi-chip HST
    MEFs (WFPC2 4-chip, WFC3/UVIS 2-chip, ACS/WFC 2-chip). AstroDrizzle then
    stacks mostly uncorrected chips, leaving cross-visit residuals of several
    tenths of an arcsecond.

    This measures the median sky translation on the first SCI that changed
    relative to *source*, then applies the same DeltaCRVAL to every SCI that still
    matches *source* (typically SCI2+). Already-updated chips are left as JHAT
    wrote them.

    Returns a stats dict (``dra_deg``, ``ddec_deg``, ``n_updated``, ...).
    """
    import numpy as np
    from astropy.wcs import WCS

    aligned_path = Path(aligned).expanduser().resolve()
    source_path = Path(source).expanduser().resolve()
    stats: dict[str, Any] = {
        'path': str(aligned_path),
        'source': str(source_path),
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'n_sci': 0,
        'n_updated': 0,
        'ref_sci_index': None,
    }
    if not aligned_path.is_file() or not source_path.is_file():
        raise FileNotFoundError(
            f'propagate_jhat_wcs_to_all_sci needs aligned and source FITS '
            f'(got {aligned_path}, {source_path})'
        )

    with as_datamodel(source_path).open(memmap=True) as src_hdul:
        src_idxs = _sci_hdu_indices(src_hdul)
        if len(src_idxs) < 2:
            stats['n_sci'] = len(src_idxs)
            return stats  # single-SCI: nothing to propagate

        with as_datamodel(aligned_path).open(mode='update', memmap=False) as aln_hdul:
            aln_idxs = _sci_hdu_indices(aln_hdul)
            stats['n_sci'] = len(aln_idxs)
            if len(aln_idxs) < 2:
                return stats

            # Pair by order among SCI HDUs.
            n_pair = min(len(src_idxs), len(aln_idxs))
            ref_i = None
            dra = ddec = 0.0
            unchanged: list[int] = []
            for k in range(n_pair):
                si, ai = src_idxs[k], aln_idxs[k]
                w0 = WCS(src_hdul[si].header, src_hdul, naxis=2)
                w1 = WCS(aln_hdul[ai].header, aln_hdul, naxis=2)
                shape = np.asarray(src_hdul[si].data).shape[-2:]
                d_ra, d_dec = measure_sci_sky_translation(w0, w1, shape)
                shift_as = float(
                    np.hypot(
                        d_ra * 3600.0 * np.cos(np.radians(float(src_hdul[si].header['CRVAL2']))),
                        d_dec * 3600.0,
                    )
                )
                if shift_as >= float(min_shift_arcsec) and ref_i is None:
                    ref_i = ai
                    dra, ddec = d_ra, d_dec
                elif shift_as < float(min_shift_arcsec):
                    unchanged.append(ai)

            if ref_i is None or not unchanged:
                # Either no JHAT tweak, or all chips already updated.
                stats['ref_sci_index'] = ref_i
                return stats

            n_upd = apply_sky_translation_to_sci(
                aln_hdul, dra, ddec, sci_indices=unchanged
            )
            aln_hdul[0].header['ST123WPR'] = (
                True,
                'st123: JHAT sky tweak propagated to all SCI',
            )
            dec0 = float(aln_hdul[aln_idxs[0]].header.get('CRVAL2', 0.0))
            dra_as = float(dra * 3600.0 * np.cos(np.radians(dec0)))
            ddec_as = float(ddec * 3600.0)
            aln_hdul[0].header['ST123DRA'] = (dra_as, '[arcsec] multi-SCI dRA cos(Dec)')
            aln_hdul[0].header['ST123DDE'] = (ddec_as, '[arcsec] multi-SCI dDec')
            aln_hdul[0].header['ST123NUP'] = (int(n_upd), 'SCI extensions updated')
            aln_hdul.flush()

            stats.update(
                {
                    'dra_deg': float(dra),
                    'ddec_deg': float(ddec),
                    'dra_arcsec': dra_as,
                    'ddec_arcsec': ddec_as,
                    'n_updated': int(n_upd),
                    'ref_sci_index': int(ref_i),
                }
            )
    log.info(
        'Propagated JHAT WCS to %d/%d SCI on %s (dRA=%+.3f" dDec=%+.3f")',
        stats['n_updated'],
        stats['n_sci'],
        aligned_path.name,
        stats['dra_arcsec'],
        stats['ddec_arcsec'],
    )
    return stats


def refine_hst_wcs_per_chip_from_refcat(
    aligned: str | Path,
    refcat: str | Path,
    *,
    search_radius_arcsec: float = 1.0,
    min_matches: int = 5,
    max_shift_arcsec: float = 2.0,
) -> dict[str, Any]:
    """
    Per-SCI CRPIX refine against a sky refcat (L3 phot / Gaia).

    For each SCI chip, centroid refcat sources on the detector and apply a
    sigma-clipped median (dx, dy) as a CRPIX shift. This places WFPC2 WF chips
    (and WFC3/ACS chip 2) on the same absolute frame as the reference, not just
    SCI1.
    """
    import numpy as np
    import pandas as pd
    from astropy.stats import sigma_clip
    from astropy.table import Table
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales

    from st123.stages.alignment.gaia_simple import _centroid

    aligned_path = Path(aligned).expanduser().resolve()
    ref_path = Path(refcat).expanduser().resolve()
    stats: dict[str, Any] = {
        'path': str(aligned_path),
        'n_sci': 0,
        'n_updated': 0,
        'n_copied': 0,
        'complete': False,
        'chips': [],
    }
    if not aligned_path.is_file() or not ref_path.is_file():
        return stats

    ref_df = pd.read_csv(ref_path, sep=r'\s+', engine='python')
    if 'ra' not in ref_df.columns or 'dec' not in ref_df.columns:
        return stats
    ref = Table.from_pandas(ref_df)
    if 'mag' in ref.colnames:
        ref.sort('mag')

    with as_datamodel(aligned_path).open(mode='update', memmap=False) as hdul:
        idxs = _sci_hdu_indices(hdul)
        stats['n_sci'] = len(idxs)
        for ai in idxs:
            data = np.asarray(hdul[ai].data, dtype=float)
            ny, nx = data.shape[-2:]
            bad = ~np.isfinite(data)
            w = WCS(hdul[ai].header, hdul, naxis=2)
            scale = float(np.nanmedian(proj_plane_pixel_scales(w)) * 3600.0)
            r_pix = float(search_radius_arcsec) / max(scale, 1e-6)
            dxs: list[float] = []
            dys: list[float] = []
            # Quiet vectorized sky->pixel; skip off-detector / divergent rows.
            n_ref = min(4000, len(ref))
            ras = np.asarray(ref['ra'][:n_ref], dtype=float)
            decs = np.asarray(ref['dec'][:n_ref], dtype=float)
            x_pred_all, y_pred_all = world_to_pixel_quiet(w, ras, decs)
            for x_pred, y_pred in zip(x_pred_all, y_pred_all):
                if not (np.isfinite(x_pred) and np.isfinite(y_pred)):
                    continue
                if (
                    x_pred < -r_pix
                    or x_pred > (nx - 1) + r_pix
                    or y_pred < -r_pix
                    or y_pred > (ny - 1) + r_pix
                ):
                    continue
                try:
                    x_meas, y_meas, _flux = _centroid(
                        data, bad, x0=float(x_pred), y0=float(y_pred), r_pix=r_pix
                    )
                except Exception:
                    continue
                dxs.append(float(x_meas - x_pred))
                dys.append(float(y_meas - y_pred))
            chip_stat = {
                'sci_index': int(ai),
                'n_match': len(dxs),
                'dx_pix': 0.0,
                'dy_pix': 0.0,
                'applied': False,
            }
            if len(dxs) < int(min_matches):
                stats['chips'].append(chip_stat)
                continue
            dx_a = np.asarray(dxs, dtype=float)
            dy_a = np.asarray(dys, dtype=float)
            rr = np.hypot(dx_a, dy_a)
            clipped = sigma_clip(rr, sigma=3.0, maxiters=5, masked=True)
            keep = ~np.asarray(getattr(clipped, 'mask', np.zeros_like(rr, dtype=bool)))
            if int(np.count_nonzero(keep)) < int(min_matches):
                stats['chips'].append(chip_stat)
                continue
            dx_m = float(np.median(dx_a[keep]))
            dy_m = float(np.median(dy_a[keep]))
            shift_as = float(np.hypot(dx_m, dy_m) * scale)
            chip_stat.update(
                {
                    'n_match': int(np.count_nonzero(keep)),
                    'dx_pix': dx_m,
                    'dy_pix': dy_m,
                    'shift_arcsec': shift_as,
                }
            )
            if shift_as > float(max_shift_arcsec):
                stats['chips'].append(chip_stat)
                continue
            if shift_as < 0.005:
                stats['chips'].append(chip_stat)
                continue
            hdr = hdul[ai].header
            hdr['CRPIX1'] = (
                float(hdr['CRPIX1']) + dx_m,
                'st123: per-SCI refine dx',
            )
            hdr['CRPIX2'] = (
                float(hdr['CRPIX2']) + dy_m,
                'st123: per-SCI refine dy',
            )
            chip_stat['applied'] = True
            stats['n_updated'] += 1
            stats['chips'].append(chip_stat)

        # Partial refine (e.g. 1/2 SCI) leaves chip-chip WCS inconsistent and
        # doubles PSFs in the drizzle. Copy the median CRPIX shift from chips
        # that matched onto chips that did not.
        applied = [c for c in stats['chips'] if c.get('applied')]
        pending = [c for c in stats['chips'] if not c.get('applied')]
        stats['n_copied'] = 0
        if applied and pending:
            dx_m = float(np.median([float(c['dx_pix']) for c in applied]))
            dy_m = float(np.median([float(c['dy_pix']) for c in applied]))
            ref_ai = int(applied[0]['sci_index'])
            scale0 = float(
                np.nanmedian(
                    proj_plane_pixel_scales(
                        WCS(hdul[ref_ai].header, hdul, naxis=2)
                    )
                )
                * 3600.0
            )
            shift_as = float(np.hypot(dx_m, dy_m) * max(scale0, 1e-6))
            if shift_as <= float(max_shift_arcsec):
                for chip_stat in pending:
                    ai = int(chip_stat['sci_index'])
                    hdr = hdul[ai].header
                    if shift_as >= 0.005:
                        hdr['CRPIX1'] = (
                            float(hdr['CRPIX1']) + dx_m,
                            'st123: per-SCI refine dx (sibling copy)',
                        )
                        hdr['CRPIX2'] = (
                            float(hdr['CRPIX2']) + dy_m,
                            'st123: per-SCI refine dy (sibling copy)',
                        )
                    chip_stat.update(
                        {
                            'dx_pix': dx_m,
                            'dy_pix': dy_m,
                            'shift_arcsec': shift_as,
                            'applied': True,
                            'copied_from_sibling': True,
                        }
                    )
                    stats['n_copied'] += 1
                    stats['n_updated'] += 1
                log.info(
                    'Per-chip refine %s: copied CRPIX shift to %d/%d SCI '
                    '(sibling median dx=%.3f dy=%.3f px)',
                    aligned_path.name,
                    stats['n_copied'],
                    stats['n_sci'],
                    dx_m,
                    dy_m,
                )

        stats['complete'] = (
            int(stats['n_sci']) > 0
            and int(stats['n_updated']) >= int(stats['n_sci'])
        )
        if stats['n_updated']:
            hdul[0].header['ST123CHP'] = (
                True,
                'st123: per-SCI CRPIX refine vs refcat',
            )
            hdul[0].header['ST123CNU'] = (
                int(stats['n_updated']),
                'SCI chips CRPIX-refined',
            )
            if stats['complete']:
                hdul[0].header['ST123CAF'] = (
                    True,
                    'st123: all SCI chips CRPIX-refined',
                )
            hdul.flush()
    if stats['n_updated']:
        log.info(
            'Per-chip refine %s: updated %d/%d SCI%s',
            aligned_path.name,
            stats['n_updated'],
            stats['n_sci'],
            '' if stats.get('complete') else ' (INCOMPLETE)',
        )
        if stats['n_sci'] >= 2 and not stats.get('complete'):
            log.warning(
                'Per-chip refine incomplete for %s (%d/%d SCI); '
                'mosaic L2 QA will reject this frame',
                aligned_path.name,
                stats['n_updated'],
                stats['n_sci'],
            )
    return stats


def heal_hst_partial_chip_refine(
    frames: Sequence[str | Path],
) -> dict[str, Any]:
    """
    Finish incomplete multi-SCI CRPIX refines left on disk.

    Older / interrupted per-chip refine can leave ``ST123CHP`` with
    ``ST123CNU < n_SCI`` (one UVIS chip shifted, sibling untouched). That
    doubles PSFs in AstroDrizzle and trips :func:`validate_hst_multi_sci_chip_refine`.

    Recover the applied (dx, dy) from each refined SCI vs its ERR CRPIX (ERR
    keeps the pre-refine reference pixel), copy onto unreined SCI, and mark
    ``ST123CAF``.
    """

    report: dict[str, Any] = {
        'ok': True,
        'n_frames': 0,
        'n_healed': 0,
        'n_failed': 0,
        'frames': [],
    }
    for raw in frames:
        path = Path(raw).expanduser().resolve()
        row: dict[str, Any] = {'path': str(path), 'healed': False}
        report['n_frames'] += 1
        if not path.is_file():
            row['error'] = 'missing'
            report['n_failed'] += 1
            report['ok'] = False
            report['frames'].append(row)
            continue
        try:
            with as_datamodel(path).open(mode='update', memmap=False) as hdul:
                idxs = _sci_hdu_indices(hdul)
                n_sci = len(idxs)
                row['n_sci'] = n_sci
                if n_sci < 2:
                    report['frames'].append(row)
                    continue
                chp = bool(hdul[0].header.get('ST123CHP'))
                n_ref = hdul[0].header.get('ST123CNU')
                n_ref_i = int(n_ref) if n_ref is not None else None
                row['n_refined_before'] = n_ref_i
                if not chp or n_ref_i is None or n_ref_i >= n_sci:
                    report['frames'].append(row)
                    continue

                refined: list[tuple[int, float, float]] = []
                pending: list[int] = []
                for ai in idxs:
                    hdr = hdul[ai].header
                    comment = str(hdr.comments['CRPIX1'] if 'CRPIX1' in hdr else '')
                    is_refined = 'per-SCI refine' in comment
                    if is_refined:
                        # Prefer ERR companion (same EXTVER) as pre-refine CRPIX.
                        dx = dy = None
                        ver = int(getattr(hdul[ai], 'ver', 1) or 1)
                        for j, hdu in enumerate(hdul):
                            if (
                                getattr(hdu, 'name', '') == 'ERR'
                                and int(getattr(hdu, 'ver', 1) or 1) == ver
                                and hdu.header.get('CRPIX1') is not None
                            ):
                                dx = float(hdr['CRPIX1']) - float(hdu.header['CRPIX1'])
                                dy = float(hdr['CRPIX2']) - float(hdu.header['CRPIX2'])
                                break
                        if dx is None:
                            # Fallback: treat pipeline-like integers as baseline.
                            dx = float(hdr['CRPIX1']) - round(float(hdr['CRPIX1']))
                            dy = float(hdr['CRPIX2']) - round(float(hdr['CRPIX2']))
                            # If already on integer CRPIX, use delta from 2048/1026-ish
                            # is unreliable; skip this chip as a shift donor.
                            if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                                pending.append(ai)
                                continue
                        refined.append((ai, float(dx), float(dy)))
                    else:
                        pending.append(ai)

                if not refined or not pending:
                    row['error'] = (
                        f'cannot heal partial refine '
                        f'(refined={len(refined)} pending={len(pending)})'
                    )
                    report['n_failed'] += 1
                    report['ok'] = False
                    report['frames'].append(row)
                    continue

                dx_m = float(sum(t[1] for t in refined) / len(refined))
                dy_m = float(sum(t[2] for t in refined) / len(refined))
                for ai in pending:
                    hdr = hdul[ai].header
                    hdr['CRPIX1'] = (
                        float(hdr['CRPIX1']) + dx_m,
                        'st123: per-SCI refine dx (sibling heal)',
                    )
                    hdr['CRPIX2'] = (
                        float(hdr['CRPIX2']) + dy_m,
                        'st123: per-SCI refine dy (sibling heal)',
                    )
                hdul[0].header['ST123CHP'] = (
                    True,
                    'st123: per-SCI CRPIX refine vs refcat',
                )
                hdul[0].header['ST123CNU'] = (
                    n_sci,
                    'SCI chips CRPIX-refined',
                )
                hdul[0].header['ST123CAF'] = (
                    True,
                    'st123: all SCI chips CRPIX-refined',
                )
                hdul.flush()
                row['healed'] = True
                row['dx_pix'] = dx_m
                row['dy_pix'] = dy_m
                row['n_copied'] = len(pending)
                report['n_healed'] += 1
                log.info(
                    'Healed partial chip refine %s: copied dx=%.3f dy=%.3f px '
                    'to %d SCI (%d -> %d)',
                    path.name,
                    dx_m,
                    dy_m,
                    len(pending),
                    int(n_ref_i),
                    n_sci,
                )
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
            report['n_failed'] += 1
            report['ok'] = False
        report['frames'].append(row)
    return report


def validate_hst_multi_sci_chip_refine(
    frames: Sequence[str | Path],
) -> dict[str, Any]:
    """
    Pre-drizzle QA: multi-SCI frames must not retain a partial chip refine.

    Frames with ``ST123CHP`` set and ``ST123CNU < n_SCI`` fail (classic 1/2
    UVIS refine -> elongated PSFs). Frames with no chip-refine flag are allowed
    (global-only / single-SCI paths).
    """

    rows: list[dict[str, Any]] = []
    all_ok = True
    for raw in frames:
        path = Path(raw).expanduser().resolve()
        row: dict[str, Any] = {
            'path': str(path),
            'ok': True,
            'n_sci': 0,
            'n_refined': None,
        }
        if not path.is_file():
            row['ok'] = False
            row['error'] = 'missing'
            all_ok = False
            rows.append(row)
            continue
        try:
            with as_datamodel(path).open(memmap=True) as hdul:
                n_sci = len(_sci_hdu_indices(hdul))
                row['n_sci'] = int(n_sci)
                if n_sci < 2:
                    rows.append(row)
                    continue
                chp = bool(hdul[0].header.get('ST123CHP'))
                n_ref = hdul[0].header.get('ST123CNU')
                row['chip_refine'] = chp
                row['n_refined'] = int(n_ref) if n_ref is not None else None
                row['all_chips'] = bool(hdul[0].header.get('ST123CAF'))
                if chp and row['n_refined'] is not None and row['n_refined'] < n_sci:
                    row['ok'] = False
                    row['error'] = (
                        f'partial chip refine {row["n_refined"]}/{n_sci}'
                    )
                    all_ok = False
        except Exception as exc:
            row['ok'] = False
            row['error'] = f'{type(exc).__name__}: {exc}'
            all_ok = False
        rows.append(row)
    return {
        'ok': all_ok,
        'n_frames': len(rows),
        'n_failed': sum(1 for r in rows if not r.get('ok')),
        'frames': rows,
    }


def refine_hst_wcs_from_refcat(
    aligned: str | Path,
    refcat: str | Path,
    *,
    match_radius_arcsec: float = 1.0,
    max_residual_arcsec: float = 0.5,
) -> dict[str, Any]:
    """
    Optional residual CRVAL tweak from aligned-frame phot vs *refcat*.

    Uses ``{stem}.phot.txt`` beside *aligned* when present. Applies a median
    sky residual to **all** SCI extensions when |Delta| is between a noise floor
    and *max_residual_arcsec* (rejects gross mismatches).
    """
    import numpy as np
    import pandas as pd
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    import astropy.units as u

    aligned_path = Path(aligned).expanduser().resolve()
    ref_path = Path(refcat).expanduser().resolve()
    stats: dict[str, Any] = {
        'path': str(aligned_path),
        'n_match': 0,
        'applied': False,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
    }
    # JHAT phot next to product: iey902seq_jhat.fits -> iey902seq.phot.txt
    stem = aligned_path.name.replace('_jhat.fits', '').replace('.fits', '')
    phot_path = aligned_path.parent / f'{stem}.phot.txt'
    if not phot_path.is_file():
        # Also try stripping _flc/_c0m style roots already handled by stem
        return stats
    if not ref_path.is_file():
        return stats

    phot = pd.read_csv(phot_path, sep=r'\s+', engine='python')
    ref = pd.read_csv(ref_path, sep=r'\s+', engine='python')
    if 'x' not in phot.columns or 'y' not in phot.columns:
        return stats
    if 'ra' not in ref.columns or 'dec' not in ref.columns:
        return stats

    with as_datamodel(aligned_path).open(mode='update', memmap=False) as hdul:
        idxs = _sci_hdu_indices(hdul)
        if not idxs:
            return stats
        # JHAT phot x,y are in the primary/first-SCI (or do_driz) frame - not
        # per-chip. Project only through SCI1, then apply residual to all SCI.
        ai0 = idxs[0]
        w = WCS(hdul[ai0].header, hdul, naxis=2)
        ny, nx = np.asarray(hdul[ai0].data).shape[-2:]
        x = np.asarray(phot['x'], dtype=float)
        y = np.asarray(phot['y'], dtype=float)
        on = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & np.isfinite(x) & np.isfinite(y)
        if int(np.count_nonzero(on)) < 5:
            return stats
        ra_img, dec_img = w.pixel_to_world_values(x[on], y[on])
        ra_img = np.asarray(ra_img, dtype=float)
        dec_img = np.asarray(dec_img, dtype=float)
        c_img = SkyCoord(ra_img * u.deg, dec_img * u.deg)
        c_ref = SkyCoord(
            np.asarray(ref['ra'], dtype=float) * u.deg,
            np.asarray(ref['dec'], dtype=float) * u.deg,
        )
        idx, sep, _ = c_img.match_to_catalog_sky(c_ref)
        good = sep.arcsec < float(match_radius_arcsec)
        stats['n_match'] = int(good.sum())
        if stats['n_match'] < 5:
            return stats
        dra = (
            (c_ref.ra[idx] - c_img.ra).to(u.deg).value
        )
        ddec = (c_ref.dec[idx] - c_img.dec).to(u.deg).value
        # Image -> ref residual; apply to CRVAL so image moves onto ref.
        dra_m = float(np.median(dra[good]))
        ddec_m = float(np.median(ddec[good]))
        dec0 = float(np.median(dec_img[good]))
        dra_as = dra_m * 3600.0 * float(np.cos(np.radians(dec0)))
        ddec_as = ddec_m * 3600.0
        stats['dra_arcsec'] = dra_as
        stats['ddec_arcsec'] = ddec_as
        shift = float(np.hypot(dra_as, ddec_as))
        if shift < 0.01 or shift > float(max_residual_arcsec):
            return stats
        apply_sky_translation_to_sci(hdul, dra_m, ddec_m, sci_indices=idxs)
        hdul[0].header['ST123REF'] = (
            True,
            'st123: residual CRVAL refine vs refcat',
        )
        hdul[0].header['ST123RAS'] = (dra_as, '[arcsec] refine dRA cos(Dec)')
        hdul[0].header['ST123RDE'] = (ddec_as, '[arcsec] refine dDec')
        hdul.flush()
        stats['applied'] = True
    if stats['applied']:
        log.info(
            'Refined %s vs refcat: dRA=%+.3f" dDec=%+.3f" (n=%d)',
            aligned_path.name,
            stats['dra_arcsec'],
            stats['ddec_arcsec'],
            stats['n_match'],
        )
    return stats


def _post_jhat_refcat_refine(
    recovered: Path,
    photfilename: str | Path | None,
    *,
    refine_refcat: bool = True,
    refine_per_chip: bool = True,
) -> dict[str, Any]:
    """
    Post-JHAT absolute refine vs *photfilename*.

    Prefers per-chip CRPIX refine; runs global CRVAL refine only when per-chip
    is disabled or updates no SCI (fallback for sparse chips / missing phot).
    """
    stats: dict[str, Any] = {
        'per_chip_updated': 0,
        'global_ran': False,
        'global_applied': False,
    }
    if photfilename is None:
        return stats

    n_chip = 0
    if refine_per_chip:
        try:
            chip_stats = refine_hst_wcs_per_chip_from_refcat(
                recovered, photfilename
            )
            n_chip = int(chip_stats.get('n_updated') or 0)
        except Exception as exc:
            log.warning(
                'per-chip WCS refine failed for %s: %s', recovered.name, exc
            )
            n_chip = 0
        stats['per_chip_updated'] = n_chip

    run_global = refine_refcat and (
        not refine_per_chip or n_chip == 0
    )
    if run_global:
        try:
            gstats = refine_hst_wcs_from_refcat(recovered, photfilename)
            stats['global_ran'] = True
            stats['global_applied'] = bool(gstats.get('applied'))
        except Exception as exc:
            log.warning(
                'refcat WCS refine failed for %s: %s', recovered.name, exc
            )
    return stats


def _refcat_in_bounds_counts(
    image: str | Path,
    refcat: str | Path,
    *,
    border: int = 40,
) -> list[int]:
    """How many refcat sources land on each SCI chip of *image*."""
    import numpy as np
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    from astropy.wcs import WCS
    import astropy.units as u

    tab = Table.read(refcat, format='ascii')
    if 'ra' not in tab.colnames or 'dec' not in tab.colnames:
        return []
    coord = SkyCoord(
        np.asarray(tab['ra'], dtype=float) * u.deg,
        np.asarray(tab['dec'], dtype=float) * u.deg,
    )
    counts: list[int] = []
    with as_datamodel(image).open(memmap=True) as hdul:
        for index in _sci_hdu_indices(hdul):
            hdu = hdul[index]
            try:
                wcs = WCS(hdu.header, hdul, naxis=2)
                x, y = wcs.world_to_pixel(coord)
            except Exception:
                counts.append(0)
                continue
            n1 = int(hdu.header.get('NAXIS1') or 0)
            n2 = int(hdu.header.get('NAXIS2') or 0)
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            inside = (
                np.isfinite(x)
                & np.isfinite(y)
                & (x >= border)
                & (x <= n1 - border)
                & (y >= border)
                & (y <= n2 - border)
            )
            counts.append(int(np.count_nonzero(inside)))
    return counts


def _refcat_sci_order(counts: Sequence[int], *, min_sources: int = 3) -> int | None:
    """
    SCI order to photometer when the first chip misses the reference.

    JHAT reads only the first SCI. A WFPC2 PC (SCI 1) can miss an ACS
    catalog that sits entirely on a later WF chip. Return that chip's
    order, or None when SCI 1 already has enough sources.
    """
    if not counts:
        return None
    best = max(range(len(counts)), key=lambda i: (int(counts[i]), -i))
    if best == 0 or int(counts[best]) < int(min_sources):
        return None
    if int(counts[0]) >= int(min_sources):
        return None
    return int(best)


def _write_one_sci_mef(image: str | Path, sci_order: int, dest: str | Path) -> Path:
    """Write PRIMARY plus one SCI so JHAT and tweakreg update that chip."""
    import numpy as np
    from astropy.io import fits as fits_mod

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with fits_mod.open(image, memmap=True) as hdul:
        idxs = _sci_hdu_indices(hdul)
        src = hdul[idxs[int(sci_order)]]
        sci = fits_mod.ImageHDU(
            data=np.array(src.data),
            header=src.header.copy(),
            name='SCI',
        )
        sci.header['EXTVER'] = 1
        primary = fits_mod.PrimaryHDU(header=hdul[0].header.copy())
        fits_mod.HDUList([primary, sci]).writeto(dest, overwrite=True)
    return dest


def _detect_sci_skycoord(
    path: str | Path,
    sci_order: int,
    *,
    nbright: int = 400,
):
    """Sky positions on one SCI from the permanent detection cache."""
    from st123.datamodels.detection_cache import skycoord_from_cache

    return skycoord_from_cache(
        path,
        nbright=int(nbright),
        nsig=4.0,
        fwhm=2.5,
        zero_mask=True,
        sci_order=int(sci_order),
    )


def _detect_frame_skycoord(path: str | Path, *, nbright: int = 400):
    """Sky positions on every SCI from the permanent detection cache."""
    from st123.datamodels.detection_cache import skycoord_from_cache

    return skycoord_from_cache(
        path,
        nbright=int(nbright),
        nsig=4.0,
        fwhm=2.5,
        zero_mask=True,
        sci_order=None,
    )


def measure_hst_refcat_offset_2dhist(
    image: str | Path,
    refcat: str | Path,
    *,
    sci_order: int,
    max_offset_arcsec: float = HST_ABS_OFFSET_MAX_ARCSEC,
    bin_arcsec: float = 0.1,
    nbright: int = 400,
    min_peak: int = 4,
    exclude_zero_arcsec: float = 0.35,
) -> dict[str, Any]:
    """
    All-pairs 2dhist of one SCI against a ra/dec catalog.

    Nearest-neighbour matching against a dense catalog locks onto chance
    neighbors (sn2017bzb WFPC2). This searches ``max_offset_arcsec`` first
    and widens, while the solution is sparse or dispersed, up to
    :data:`HST_2DHIST_MAX_RADIUS_ARCSEC`. Returns ``img - ref``.
    """
    import numpy as np
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    import astropy.units as u

    empty: dict[str, Any] = {
        'ok': False,
        'method': '2dhist',
        'n_sources': 0,
        'dispersion_arcsec': None,
        'dra_deg': 0.0,
        'ddec_deg': 0.0,
        'dra_arcsec': 0.0,
        'ddec_arcsec': 0.0,
        'abs_arcsec': 0.0,
        'search_radius_arcsec': float(max_offset_arcsec),
    }
    detected = _detect_sci_skycoord(image, sci_order, nbright=nbright)
    if detected is None:
        return empty
    tab = Table.read(refcat, format='ascii')
    if 'ra' not in tab.colnames or 'dec' not in tab.colnames:
        return empty
    catalog = SkyCoord(
        np.asarray(tab['ra'], dtype=float) * u.deg,
        np.asarray(tab['dec'], dtype=float) * u.deg,
    )
    ceiling = max(float(max_offset_arcsec), float(HST_2DHIST_MAX_RADIUS_ARCSEC))
    samples = _sky_offset_pair_samples(detected, catalog, ceiling)
    chosen = select_2dhist_offset(
        samples['dra'],
        samples['ddec'],
        start_arcsec=float(max_offset_arcsec),
        source_index=samples['idx_img'],
        bin_arcsec=float(bin_arcsec),
        min_peak=int(min_peak),
        exclude_zero_arcsec=float(exclude_zero_arcsec),
    )
    return _pack_2dhist_offset(chosen, float(samples['dec0']))


def _align_hst_on_refcat_chip(
    image_path: Path,
    out: Path,
    *,
    sci_order: int,
    n_on_chip: int,
    photfilename: str,
    verbose: bool,
    jhat_params: dict | None,
    refine_refcat: bool,
    refine_per_chip: bool,
) -> Path:
    """
    Measure the shift on the SCI chip that contains the reference with a
    2d histogram, then apply that sky shift to every chip.

    JHAT's nearest-neighbour match is not used. A 1" per-chip centroid
    refine is also skipped: it pulls the WCS toward chance neighbors when
    the true offset is still an arcsecond or more. ``refine_refcat`` and
    ``refine_per_chip`` are accepted so the caller signature stays stable.
    """
    from astropy.io import fits as fits_mod

    del verbose, jhat_params, refine_refcat, refine_per_chip
    log.info(
        'Refcat misses the first SCI of %s; 2dhist on SCI %d '
        '(%d in-bounds sources)',
        image_path.name,
        int(sci_order) + 1,
        int(n_on_chip),
    )
    off = measure_hst_refcat_offset_2dhist(
        image_path,
        photfilename,
        sci_order=int(sci_order),
    )
    # img - ref. Add the opposite to CRVAL to place the frame on the catalog.
    dra = -float(off.get('dra_deg') or 0.0)
    ddec = -float(off.get('ddec_deg') or 0.0)
    out_path = _jhat_hst_output_path(image_path, out)
    with fits_mod.open(image_path) as src:
        src.writeto(out_path, overwrite=True)
    with as_datamodel(out_path).open(mode='update', memmap=False) as hdul:
        n_upd = 0
        if off.get('ok'):
            n_upd = apply_sky_translation_to_sci(
                hdul,
                dra,
                ddec,
                comment='st123: 2dhist overlapping-SCI sky',
            )
        hdul[0].header['ST123SCI'] = (
            int(sci_order) + 1,
            'st123: 1-based SCI used for the refcat 2dhist',
        )
        hdul[0].header['ST123ALG'] = (
            '2dhist' if off.get('ok') else 'pipeline',
            'st123: overlapping-SCI shift method',
        )
        if off.get('ok'):
            hdul[0].header['ST123RAD'] = (
                float(off.get('search_radius_arcsec') or 0.0),
                '[arcsec] 2dhist search radius',
            )
            hdul[0].header['ST123NSR'] = (
                int(off.get('n_sources') or 0),
                'detections in the 2dhist peak',
            )
            dispersion = off.get('dispersion_arcsec')
            if dispersion is not None:
                hdul[0].header['ST123DSP'] = (
                    float(dispersion),
                    '[arcsec] robust scatter of the 2dhist peak',
                )
        hdul.flush()
    if off.get('ok'):
        log.info(
            'Overlapping-SCI 2dhist %s img-ref dRA=%+.3f" dDec=%+.3f" '
            '(n=%d disp=%s r=%.1f", %d SCI; CRVAL gets the opposite)',
            out_path.name,
            float(off.get('dra_arcsec') or 0.0),
            float(off.get('ddec_arcsec') or 0.0),
            int(off.get('n_sources') or 0),
            (
                f'{float(off["dispersion_arcsec"]):.3f}'
                if off.get('dispersion_arcsec') is not None
                else 'na'
            ),
            float(off.get('search_radius_arcsec') or 0.0),
            n_upd,
        )
    else:
        log.warning(
            '2dhist found no shift for %s SCI %d; leaving pipeline WCS',
            out_path.name,
            int(sci_order) + 1,
        )
    try:
        from st123.datamodels.hst import (
            restore_hst_identity_cards,
            restore_hst_lookup_tables,
        )

        restore_hst_identity_cards(out_path, source=image_path)
        restore_hst_lookup_tables(out_path, source=image_path)
    except Exception as exc:
        log.warning(
            'HST identity/lookup restore failed for %s: %s',
            out_path.name,
            exc,
        )
    return out_path


def align_hst_image(
    image: str | Path,
    outdir: str | Path,
    *,
    gaia: bool = True,
    photfilename: str | None = None,
    verbose: bool = False,
    jhat_params: dict | None = None,
    propagate_multi_sci: bool = True,
    refine_refcat: bool = True,
    refine_per_chip: bool = True,
    _allow_sci_redirect: bool = True,
) -> Path:
    """
    Align one HST frame with JHAT (``telescope='hst'``).

    Applies the WFPC2 patch and pandas ``delim_whitespace`` compat, then runs
    ``st_wcs_align().run_all`` under :func:`capture_output`.

    After JHAT:
    1. When the reference catalog misses the first SCI and lands on a later
       chip (WFPC2 PC vs a WF chip), measure that chip with an all-pairs
       2d histogram (widening the radius when the peak is sparse or
       dispersed) and apply that sky shift to every SCI. JHAT's
       nearest-neighbour match is not used for this shift.
    2. Propagate the first-SCI sky tweak to all SCI extensions (WFPC2 / WFC3 /
       ACS multi-chip MEFs).
    3. Optional per-SCI CRPIX refine by centroiding *photfilename* sources on
       each chip (puts WF / ACS chips on the reference frame).
    4. Global CRVAL refine vs *photfilename* only as a fallback when per-chip
       refine is disabled or updates no SCI (avoids a redundant second absolute
       tie to the same catalog).

    Returns
    -------
    pathlib.Path
        Path to the aligned ``*_jhat.fits`` product.
    """
    try:
        import warnings

        # JHAT still imports deprecated tweakwcs.tpwcs; harmless at runtime.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore',
                message=r".*tweakwcs\.tpwcs.*",
            )
            from jhat import st_wcs_align
    except ImportError as exc:
        raise ImportError(
            'align_hst_image requires the jhat package '
            '(install vendored extdeps/jhat or set PYTHONPATH).'
        ) from exc

    install_jhat_pandas_read_table_compat()
    ensure_wfpc2_jhat_patch()

    image_path = Path(image).expanduser().resolve()
    out = Path(outdir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Blank ACS TDD* cards crash JHAT's asdf write. Zero them on a copy
    # so the MAST original stays untouched.
    from st123.datamodels.undefined_cards import stage_fits_without_undefined

    staged_input = stage_fits_without_undefined(image_path, out / '_jhat_input')
    if staged_input != image_path:
        log.info(
            'Staged %s without undefined FITS cards for JHAT',
            image_path.name,
        )
        image_path = staged_input

    if _allow_sci_redirect and not gaia and photfilename:
        try:
            counts = _refcat_in_bounds_counts(image_path, photfilename)
        except Exception as exc:
            log.warning(
                'Could not count refcat sources on %s: %s',
                image_path.name,
                exc,
            )
            counts = []
        sci_order = _refcat_sci_order(counts)
        if sci_order is not None:
            return _align_hst_on_refcat_chip(
                image_path,
                out,
                sci_order=sci_order,
                n_on_chip=int(counts[sci_order]),
                photfilename=str(photfilename),
                verbose=verbose,
                jhat_params=jhat_params,
                refine_refcat=refine_refcat,
                refine_per_chip=refine_per_chip,
            )

    params = dict(jhat_params or {})
    outroot = str(out)
    wcs_align = st_wcs_align()
    # Instance-level histocut caps (not formal run_all kwargs) - set before run.
    for key in (
        'rough_cut_px_min',
        'rough_cut_px_max',
        'd_rotated_Nsigma',
        'gaussian_sigma_px',
        'binsize_px',
    ):
        if key in params:
            setattr(wcs_align, key, params.pop(key))
    if gaia:
        # Prefer the shared field Gaia cache over a fresh cone query.
        refcat = 'Gaia'
        try:
            from st123.stages.alignment.gaia_catalog import (
                default_gaia_cache_dir,
                write_gaia_refcat,
            )

            cache_dir = default_gaia_cache_dir(image_path)
            if cache_dir is not None:
                local_ref = out / f'{image_path.stem}_gaia_refcat.txt'
                write_gaia_refcat(
                    image_path,
                    local_ref,
                    telescope='hst',
                    cache_dir=cache_dir,
                )
                if local_ref.is_file() and local_ref.stat().st_size > 20:
                    refcat = str(local_ref)
                    params.setdefault('refcat_racol', 'ra')
                    params.setdefault('refcat_deccol', 'dec')
                    params.setdefault('refcat_magcol', 'mag')
                    log.info(
                        'JHAT using local Gaia refcat %s (Vizier cache)',
                        local_ref.name,
                    )
        except Exception as exc:
            log.warning('Local Gaia refcat unavailable (%s); JHAT will use TAP', exc)
        run_kwargs = dict(
            outrootdir=outroot,
            telescope='hst',
            refcatname=refcat,
            pmflag=True,
            use_dq=False,
            verbose=verbose,
            **params,
        )
    else:
        if photfilename is None:
            raise ValueError('photfilename is required when gaia=False')
        # File-based refcats need real column names (not JHAT's 'auto' default).
        params.setdefault('refcat_racol', 'ra')
        params.setdefault('refcat_deccol', 'dec')
        params.setdefault('refcat_magcol', 'mag')
        run_kwargs = dict(
            outrootdir=outroot,
            telescope='hst',
            refcatname=str(photfilename),
            use_dq=False,
            verbose=verbose,
            **params,
        )

    mode = 'Gaia' if gaia else f'refcat={Path(photfilename).name}'
    t0 = time.perf_counter()
    log.info('JHAT run_all starting for %s (%s)', image_path.name, mode)
    run_exc: Exception | None = None
    try:
        with capture_output(max_lines=80):
            wcs_align.run_all(str(image_path), **run_kwargs)
    except Exception as exc:
        run_exc = exc

    recovered = _recover_jhat_product(image_path, out)
    log.info(
        'JHAT run_all finished for %s in %.1fs (product=%s%s)',
        image_path.name,
        time.perf_counter() - t0,
        recovered.name if recovered is not None else 'none',
        f'; error={run_exc}' if run_exc is not None else '',
    )
    if recovered is not None:
        # Tweakreg's asdf write can gut WFPC2 SCI group keywords. Rebake as
        # calibrated-raw MEF with only WCS overlaid before any further edits.
        try:
            rebake_hst_jhat_from_calibrated_raw(recovered, image_path)
        except Exception as exc:
            log.warning(
                'JHAT MEF rebake from calibrated raw failed for %s: %s',
                recovered.name,
                exc,
            )
        if propagate_multi_sci:
            try:
                propagate_jhat_wcs_to_all_sci(recovered, image_path)
            except Exception as exc:
                log.warning(
                    'multi-SCI WCS propagation failed for %s: %s',
                    recovered.name,
                    exc,
                )
        try:
            from st123.datamodels.hst import (
                restore_hst_identity_cards,
                restore_hst_lookup_tables,
            )

            restore_hst_identity_cards(recovered, source=image_path)
            restore_hst_lookup_tables(recovered, source=image_path)
        except Exception as exc:
            log.warning(
                'HST identity/lookup restore failed for %s: %s',
                recovered.name,
                exc,
            )
        _post_jhat_refcat_refine(
            recovered,
            photfilename,
            refine_refcat=refine_refcat,
            refine_per_chip=refine_per_chip,
        )
        return recovered

    if run_exc is not None:
        raise run_exc
    raise FileNotFoundError(
        f'JHAT finished but aligned product not found under {out} '
        f'(expected {_jhat_hst_output_path(image_path, out).name})'
    )


def find_jhat_phot(
    image: Path,
    jhat_outdir: Path,
    *,
    search_dirs: list[Path] | None = None,
) -> Path | None:
    """Locate JHAT ``*.phot.txt`` written for *image*.

    Searches *jhat_outdir* and any extra *search_dirs* (e.g. parent ``jhat/``
    when L3 products were written beside science frames).
    """
    name = image.name
    stems: list[str] = []
    for suf in (
        '_jhat.fits',
        '_flc.fits',
        '_flt.fits',
        '_c0m.fits',
        '_drc.fits',
        '_drz.fits',
        '_drw.fits',
        '.fits',
    ):
        if name.endswith(suf):
            stems.append(name[: -len(suf)])
    stems.append(image.stem)
    # coadd_wfc3_f625w_drc -> also try coadd_wfc3_f625w
    extra: list[str] = []
    for stem in stems:
        for tok in ('_drc', '_drz', '_drw', '_jhat'):
            if stem.endswith(tok):
                extra.append(stem[: -len(tok)])
    stems.extend(extra)

    dirs: list[Path] = [Path(jhat_outdir)]
    if search_dirs:
        dirs.extend(Path(d) for d in search_dirs)
    # Also check the parent of outdir (common when L3 phot landed in jhat/).
    parent = Path(jhat_outdir).parent
    if parent not in dirs:
        dirs.append(parent)

    uniq_stems = []
    seen_stem: set[str] = set()
    for stem in stems:
        if not stem or stem in seen_stem:
            continue
        seen_stem.add(stem)
        uniq_stems.append(stem)

    seen_dir: set[str] = set()
    for directory in dirs:
        try:
            dkey = str(directory.resolve())
        except Exception:
            dkey = str(directory)
        if dkey in seen_dir:
            continue
        seen_dir.add(dkey)
        if not directory.is_dir():
            continue
        for stem in uniq_stems:
            for cand in (
                directory / f'{stem}.phot.txt',
                directory / f'{stem}_jhat.phot.txt',
            ):
                if cand.is_file() and cand.stat().st_size > 0:
                    return cand.resolve()
            for m in sorted(directory.glob(f'{stem}*.phot.txt')):
                if m.is_file() and m.stat().st_size > 0:
                    return m.resolve()
    return None


def _parallel_worker_budget(n_jobs: int, workers: int) -> int:
    """Clamp parallel workers to the job count and to free RAM."""
    from st123.utils.resources import cap_workers

    return cap_workers(workers, n_jobs)


def _hst_jhat_frame_worker(job: dict[str, Any]) -> dict[str, Any]:
    """
    Align one HST frame (module-level for :class:`ProcessPoolExecutor`).

    Uses ``spawn``-safe imports inside the worker. Returns the same status
    dict shape as the serial path in :func:`align_hst_raw_dir`.
    """
    # Spawn workers have no StreamHandler; attach the shared log file so
    # per-frame progress is visible (parent also logs on future completion).
    configure_worker_logging()
    t0 = time.perf_counter()
    frame = Path(job['frame'])
    out = Path(job['outdir'])
    idx = int(job['index'])
    n_frames = int(job['n_frames'])
    ref_desc = str(job.get('ref_desc') or '')
    entry: dict[str, Any] = {
        'path': str(frame),
        'status': 'pending',
        'error': None,
        'outpath': None,
    }
    try:
        from st123.utils.helpers import get_filter as _get_filter_for_nb

        frame_filt = ''
        try:
            frame_filt = _get_filter_for_nb(frame)
        except Exception:
            frame_filt = ''
        # Sparse UV: Gaia shift only -- never JHAT/polish onto optical L3.
        if is_hst_uv_sparse_filter(frame_filt):
            log.info(
                'HST UV Gaia [%d/%d] starting %s (filter=%s; skip optical L3)',
                idx,
                n_frames,
                frame.name,
                frame_filt or '?',
            )
            uv = align_hst_uv_to_gaia(frame, out)
            entry['status'] = 'ok' if uv.get('ok') else 'failed'
            entry['outpath'] = uv.get('outpath')
            entry['align_mode'] = str(uv.get('align_mode') or 'UV_GAIA')
            entry['uv_gaia'] = uv
            if not uv.get('ok'):
                entry['error'] = str(uv.get('error') or 'UV Gaia failed')
                raise RuntimeError(entry['error'])
            log.info(
                'HST UV Gaia [%d/%d] ok %s -> %s mode=%s (%.1fs)',
                idx,
                n_frames,
                frame.name,
                Path(str(uv.get('outpath'))).name,
                entry['align_mode'],
                time.perf_counter() - t0,
            )
            return entry
        narrow = is_hst_narrowband_filter(frame_filt)
        frame_params = dict(job.get('jhat_params') or {})
        if narrow:
            merged = dict(HST_JHAT_NARROWBAND_PARAMS)
            merged.update(frame_params)
            frame_params = merged
            log.info(
                'HST JHAT [%d/%d] starting %s (%s; narrowband %s, relaxed params)',
                idx,
                n_frames,
                frame.name,
                ref_desc,
                frame_filt or '?',
            )
        else:
            log.info(
                'HST JHAT [%d/%d] starting %s (%s)',
                idx,
                n_frames,
                frame.name,
                ref_desc,
            )
        outpath = align_hst_image(
            frame,
            out,
            gaia=bool(job.get('use_gaia')),
            photfilename=job.get('photfilename'),
            verbose=bool(job.get('verbose')),
            jhat_params=frame_params or None,
        )
        entry['status'] = 'ok'
        entry['outpath'] = str(outpath)
        if narrow:
            entry['align_mode'] = 'JHAT'
        log.info(
            'HST JHAT [%d/%d] ok %s -> %s (%.1fs)',
            idx,
            n_frames,
            frame.name,
            Path(outpath).name,
            time.perf_counter() - t0,
        )
    except Exception as exc:
        entry['status'] = 'failed'
        entry['error'] = f'{type(exc).__name__}: {exc}'
        err = str(exc)
        soft = (
            'initial cut' in err.lower()
            or 'objects pass' in err.lower()
            or type(exc).__name__ == 'KeyError'
        )
        log_fn = log.warning if soft else log.error
        log_fn(
            'HST JHAT [%d/%d] failed %s after %.1fs: %s',
            idx,
            n_frames,
            frame.name,
            time.perf_counter() - t0,
            exc,
        )
    return entry


# Cross-visit optical tie. Within-filter harmonize splits on visit and
# leaves multi-arcsec pipeline offsets for mosaic; mosaic then keeps them
# under assume_aligned. sn2017bzb WFPC2: F450W frames 1.5" apart, F606W
# 7.8" from F814W, all with 2dhist peaks of 60-160 stars.
HST_OPTICAL_RETIE_MIN_OVERLAP = 0.05
HST_OPTICAL_RETIE_MIN_PEAK = 30
HST_OPTICAL_RETIE_MAX_ARCSEC = 20.0
HST_OPTICAL_RETIE_MIN_APPLY_ARCSEC = 0.05


def measured_sky_overlap_fraction(
    path_a: PathLike, path_b: PathLike
) -> float | None:
    """
    Fractional overlap of two frames, relative to the smaller footprint.

    ``None`` when either footprint cannot be read. A known non-overlap is
    ``0.0`` so callers can skip a slow image-image tie that would lock onto
    chance matches (WFPC2 vs an ACS coadd on a different pointing).
    """
    from st123.datamodels.instrument import as_datamodel
    from st123.utils.helpers import footprint_overlap_fraction

    try:
        poly_a = as_datamodel(path_a).sky_polygon()
        poly_b = as_datamodel(path_b).sky_polygon()
    except Exception:
        return None
    if poly_a is None or poly_b is None:
        return None
    return footprint_overlap_fraction(poly_a, poly_b)


def frame_sky_overlap_fraction(path_a: PathLike, path_b: PathLike) -> float:
    """Fractional overlap of two frames, relative to the smaller footprint."""
    overlap = measured_sky_overlap_fraction(path_a, path_b)
    return 0.0 if overlap is None else overlap


def _optical_filter_name(path: PathLike) -> str:
    """Filter name used to decide the optical-overlap retie (not header mode)."""
    try:
        from st123.utils.helpers import get_filter

        return str(get_filter(path) or '')
    except Exception:
        return ''


def _apply_optical_retie_shift(
    path: Path,
    dra_deg: float,
    ddec_deg: float,
    *,
    apply_fn=None,
) -> None:
    """Shift *path* SCI CRVAL and clear a stale UV_GAIA stamp."""
    if apply_fn is not None:
        apply_fn(path, float(dra_deg), float(ddec_deg))
        return
    with as_datamodel(path).open(mode='update', memmap=False) as hdul:
        apply_sky_translation_to_sci(
            hdul,
            float(dra_deg),
            float(ddec_deg),
            comment='st123: optical overlap retie',
        )
        hdr0 = hdul[0].header
        hdr0['ALGNMODE'] = ('HST_REL', 'optical overlap retie')
        hdr0['ST123UVG'] = (False, 'st123: not a sparse-UV solve')
        hdul.flush()


def _optical_retie_anchor(
    comp: list[int],
    optical: list[Path],
    all_paths: list[Path],
    *,
    measure_fn,
    max_offset_arcsec: float,
) -> int:
    """
    Pick the optical frame the rest of the component is tied to.

    Default is the longest exposure. When the visit also has a sparse-UV
    frame, prefer the optical frame that already sits on that UV WCS.
    Anchoring on a weak JHAT solution instead walks the UV-tied frame off
    the visit (sn2017bzb ifpv05 F438W, 1.85" from F275W).
    """
    fallback = max(comp, key=lambda idx: _frame_exptime(optical[idx]))
    best: tuple[float, float, int] | None = None
    for idx in comp:
        try:
            visit = _hst_visit_key(optical[idx])
        except Exception:
            continue
        uv_refs = []
        for path in all_paths:
            try:
                if _hst_visit_key(path) != visit:
                    continue
                if not is_hst_uv_sparse_filter(_optical_filter_name(path)):
                    continue
            except Exception:
                continue
            uv_refs.append(path)
        if not uv_refs:
            continue
        uv_ref = max(uv_refs, key=_frame_exptime)
        try:
            off = measure_fn(
                optical[idx],
                uv_ref,
                max_offset_arcsec=float(max_offset_arcsec),
                min_peak=8,
            )
        except Exception:
            continue
        if not off.get('ok'):
            continue
        if int(off.get('peak_count') or 0) < 8:
            continue
        abs_as = float(off.get('abs_arcsec') or 0.0)
        # Smaller offset wins. Equal offsets keep the longer exposure.
        key = (abs_as, -_frame_exptime(optical[idx]), idx)
        if best is None or key < best:
            best = key
    if best is None:
        return fallback
    return best[2]


def frame_holds_gaia_wcs(path: str | Path) -> bool:
    """True when *path* already carries an absolute Gaia WCS.

    ``ALGNMODE=UV_GAIA`` / ``GAIASIMP`` frames are the sky anchor. A later
    zero-mean translation must not move their CRVAL, or the mosaic WCS
    places catalog positions off the pixels.
    """
    from astropy.io import fits

    try:
        with fits.open(path, memmap=True) as hdul:
            hdr = hdul[0].header
    except Exception:
        return False
    mode = str(hdr.get('ALGNMODE') or '').upper()
    if mode in ('UV_GAIA', 'GAIASIMP'):
        return True
    return bool(hdr.get('GAIASIMP'))


def solve_joint_sky_translations(
    n: int,
    pairs: Sequence[tuple[int, int, float, float, float]],
    anchors: Sequence[int] | None = None,
) -> list[tuple[float, float]]:
    """
    Translation to add to each frame so every pair moves toward zero.

    ``pairs`` are ``(i, j, dra, ddec, weight)`` with ``dra, ddec`` the
    measured ``p_i - p_j`` in arcsec. The solution obeys
    ``s_i - s_j ~= -(p_i - p_j)``. Inside each connected set, frames with
    no pair stay at zero. A set that contains an index in *anchors* pins
    those frames to zero shift so an absolute Gaia WCS is unchanged.
    A set with no anchor keeps ``sum(s) = 0``.
    """
    import numpy as np

    shifts = [(0.0, 0.0) for _ in range(int(n))]
    usable = [
        (int(i), int(j), float(dra), float(ddec), float(weight))
        for i, j, dra, ddec, weight in pairs
        if int(i) != int(j) and float(weight) > 0.0
        and 0 <= int(i) < int(n) and 0 <= int(j) < int(n)
    ]
    if int(n) < 2 or not usable:
        return shifts

    anchor_set = {
        int(idx)
        for idx in (anchors or ())
        if 0 <= int(idx) < int(n)
    }
    parent = list(range(int(n)))

    def find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def union(left: int, right: int) -> None:
        ra, rb = find(left), find(right)
        if ra != rb:
            parent[rb] = ra

    for i, j, _dra, _ddec, _weight in usable:
        union(i, j)

    grouped: dict[int, list[tuple[int, int, float, float, float]]] = {}
    for rec in usable:
        grouped.setdefault(find(rec[0]), []).append(rec)

    for members in grouped.values():
        idxs = sorted({rec[0] for rec in members} | {rec[1] for rec in members})
        remap = {old: k for k, old in enumerate(idxs)}
        m = len(idxs)
        if m < 2:
            continue
        solved = []
        for axis in (2, 3):
            rows = []
            rhs = []
            for i, j, dra, ddec, weight in members:
                row = np.zeros(m, dtype=float)
                row[remap[i]] = weight
                row[remap[j]] -= weight
                rows.append(row)
                measured = dra if axis == 2 else ddec
                rhs.append(-weight * measured)
            gauge_w = 1.0e6 * max(float(rec[4]) for rec in members)
            pinned = [old for old in idxs if old in anchor_set]
            if pinned:
                for old in pinned:
                    row = np.zeros(m, dtype=float)
                    row[remap[old]] = gauge_w
                    rows.append(row)
                    rhs.append(0.0)
            else:
                gauge = np.ones(m, dtype=float)
                rows.append(gauge * gauge_w)
                rhs.append(0.0)
            matrix = np.vstack(rows)
            target = np.asarray(rhs, dtype=float)
            fit, *_rest = np.linalg.lstsq(matrix, target, rcond=None)
            solved.append(fit)
        for old, k in remap.items():
            shifts[old] = (float(solved[0][k]), float(solved[1][k]))
    return shifts


def joint_translate_hst_frames(
    frames: Sequence[str | Path],
    *,
    min_overlap: float = 0.10,
    min_apply_arcsec: float = 0.001,
) -> dict[str, Any]:
    """
    One translation per frame in every footprint group.

    Groups are the same 10% mutual-overlap sets mosaic uses. Inside a
    group, every pair that actually overlaps contributes, weighted by
    ``n_sources / dispersion**2``. Frames that already hold an absolute
    Gaia WCS stay fixed. Every other frame is shifted onto them, so the
    mosaic sky-to-pixel mapping keeps that Gaia solution. A group with
    no Gaia frame keeps a zero-mean shift.
    """
    import numpy as np

    from st123.utils.helpers import (
        assign_footprint_groups,
        footprint_mutual_overlap_fraction,
    )

    paths = []
    seen: set[str] = set()
    for raw in frames:
        path = Path(raw).expanduser().resolve()
        key = str(path)
        if key in seen or not path.is_file():
            continue
        seen.add(key)
        paths.append(path)
    anchor_idxs = [
        index
        for index, path in enumerate(paths)
        if frame_holds_gaia_wcs(path)
    ]
    report: dict[str, Any] = {
        'ok': True,
        'method': 'joint_translation',
        'n_frames': len(paths),
        'n_anchors': len(anchor_idxs),
        'n_pairs': 0,
        'n_shifted': 0,
        'max_abs_arcsec': 0.0,
        'shifts': [],
        'groups': [],
    }
    n = len(paths)
    if n < 2:
        return report

    coords = [_detect_frame_skycoord(path) for path in paths]
    polygons = []
    for path in paths:
        try:
            polygons.append(as_datamodel(path).sky_polygon())
        except Exception:
            polygons.append(None)

    usable = [
        index
        for index in range(n)
        if coords[index] is not None and polygons[index] is not None
    ]
    labels = assign_footprint_groups(
        [polygons[index] for index in usable],
        min_overlap=float(min_overlap),
    )
    grouped: dict[int, list[int]] = {}
    for local, index in enumerate(usable):
        grouped.setdefault(int(labels[local]), []).append(index)

    pairs: list[tuple[int, int, float, float, float]] = []
    for group_id in sorted(grouped):
        members = grouped[group_id]
        group_pairs: list[tuple[int, int, float, float, float]] = []
        for left, i in enumerate(members):
            for j in members[left + 1 :]:
                try:
                    overlap = float(
                        footprint_mutual_overlap_fraction(polygons[i], polygons[j])
                    )
                except Exception:
                    overlap = 0.0
                if overlap <= 0.0:
                    continue
                samples = _sky_offset_pair_samples(
                    coords[i],
                    coords[j],
                    float(HST_2DHIST_MAX_RADIUS_ARCSEC),
                )
                chosen = select_2dhist_offset(
                    samples['dra'],
                    samples['ddec'],
                    start_arcsec=float(HST_ABS_OFFSET_MAX_ARCSEC),
                    source_index=samples['idx_img'],
                    min_peak=4,
                )
                weight = _joint_pair_weight(chosen)
                if weight is None:
                    continue
                group_pairs.append(
                    (
                        i,
                        j,
                        float(chosen['dra_arcsec']),
                        float(chosen['ddec_arcsec']),
                        float(weight),
                    )
                )
        pairs.extend(group_pairs)
        report['groups'].append(
            {
                'group': int(group_id),
                'n_frames': len(members),
                'n_pairs': len(group_pairs),
            }
        )
        log.info(
            'Joint WCS fit group %d: %d frame(s), %d pair(s)',
            group_id,
            len(members),
            len(group_pairs),
        )
    report['n_pairs'] = len(pairs)
    shifts = solve_joint_sky_translations(n, pairs, anchors=anchor_idxs)
    for index in anchor_idxs:
        shifts[index] = (0.0, 0.0)
    if anchor_idxs:
        log.info(
            'Joint WCS fit holding %d Gaia-anchored frame(s) fixed',
            len(anchor_idxs),
        )
    for index, path in enumerate(paths):
        dra_as, ddec_as = shifts[index]
        abs_as = float(np.hypot(dra_as, ddec_as))
        report['max_abs_arcsec'] = max(report['max_abs_arcsec'], abs_as)
        if abs_as < float(min_apply_arcsec):
            continue
        dec0 = 0.0
        with as_datamodel(path).open(mode='update', memmap=False) as hdul:
            for sci in _sci_hdu_indices(hdul):
                dec0 = float(hdul[sci].header.get('CRVAL2') or dec0)
                break
            cos_dec = float(np.cos(np.radians(dec0)))
            if abs(cos_dec) < 1e-6:
                cos_dec = 1e-6
            apply_sky_translation_to_sci(
                hdul,
                dra_as / (3600.0 * cos_dec),
                ddec_as / 3600.0,
                comment='st123: joint frame translation',
            )
            hdul[0].header['ST123JNT'] = (
                True,
                'st123: joint frame translation',
            )
            hdul[0].header['ST123JRA'] = (
                float(dra_as),
                '[arcsec] joint-fit dRA cos(Dec)',
            )
            hdul[0].header['ST123JDE'] = (
                float(ddec_as),
                '[arcsec] joint-fit dDec',
            )
            hdul.flush()
        report['n_shifted'] += 1
        report['shifts'].append(
            {
                'path': path.name,
                'dra_arcsec': dra_as,
                'ddec_arcsec': ddec_as,
                'abs_arcsec': abs_as,
            }
        )
    log.info(
        'Joint WCS fit: %d frame(s), %d pair(s), shifted %d, max |s|=%.3f"',
        n,
        len(pairs),
        report['n_shifted'],
        report['max_abs_arcsec'],
    )
    return report


def retie_overlapping_optical_frames(
    frames: Sequence[str | Path],
    *,
    min_overlap: float = HST_OPTICAL_RETIE_MIN_OVERLAP,
    min_peak: int = HST_OPTICAL_RETIE_MIN_PEAK,
    max_offset_arcsec: float = HST_OPTICAL_RETIE_MAX_ARCSEC,
    min_apply_arcsec: float = HST_OPTICAL_RETIE_MIN_APPLY_ARCSEC,
    overlap_fn=None,
    measure_fn=None,
    apply_fn=None,
) -> dict[str, Any]:
    """
    Tie overlapping non-UV frames onto the deepest frame in each component.

    A frame is shifted only when it overlaps an already-tied frame by at
    least *min_overlap* and the 2-D histogram peak has at least *min_peak*
    pairs inside *max_offset_arcsec*. Shifts below *min_apply_arcsec* lock
    the frame without rewriting WCS. UV filters stay on their Gaia path.
    Header ``ALGNMODE`` is ignored so a previous UV_GAIA stamp cannot
    exempt a wide optical frame (WFPC2 F450W).
    """
    import numpy as np

    if overlap_fn is None:
        overlap_fn = frame_sky_overlap_fraction
    if measure_fn is None:
        measure_fn = measure_hst_sky_offset_2dhist

    paths = [
        Path(p).expanduser().resolve()
        for p in frames
        if Path(p).is_file()
    ]
    optical: list[Path] = []
    for path in paths:
        if is_hst_uv_sparse_filter(_optical_filter_name(path)):
            continue
        if not _optical_filter_name(path):
            continue
        optical.append(path)

    report: dict[str, Any] = {
        'ok': True,
        'method': 'optical_overlap_retie',
        'n_optical': len(optical),
        'n_components': 0,
        'shifted': [],
        'locked': [],
        'untied': [],
    }
    n = len(optical)
    if n < 2:
        return report

    # Build footprints once; prune pairs with a spatial index when available.
    polys: list[Any] = [None] * n
    for i, path in enumerate(optical):
        try:
            from st123.stages.mosaic.footprints import sky_polygon

            polys[i] = sky_polygon(path)
        except Exception:
            polys[i] = None

    ov = [[0.0] * n for _ in range(n)]
    candidate_pairs: list[tuple[int, int]] = []
    try:
        from shapely import STRtree
        from shapely.geometry import mapping  # noqa: F401

        valid = [(i, polys[i]) for i in range(n) if polys[i] is not None]
        if len(valid) >= 2:
            geoms = [g for _, g in valid]
            tree = STRtree(geoms)
            index_of = {id(g): i for i, g in valid}
            seen_pairs: set[tuple[int, int]] = set()
            for i, geom in valid:
                for hit in tree.query(geom):
                    # shapely 2 returns ndarray indices; 1.x returned geoms.
                    if isinstance(hit, (int, np.integer)):
                        j = valid[int(hit)][0]
                    else:
                        j = index_of.get(id(hit))
                        if j is None:
                            continue
                    if j <= i:
                        continue
                    key = (i, j)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    candidate_pairs.append(key)
        else:
            candidate_pairs = [
                (i, j) for i in range(n) for j in range(i + 1, n)
            ]
    except Exception:
        candidate_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    for i, j in candidate_pairs:
        try:
            frac = float(overlap_fn(optical[i], optical[j]) or 0.0)
        except Exception:
            frac = 0.0
        ov[i][j] = ov[j][i] = frac

    seen: set[int] = set()
    components: list[list[int]] = []
    for i in range(n):
        if i in seen:
            continue
        stack = [i]
        seen.add(i)
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in range(n):
                if nxt not in seen and ov[cur][nxt] >= float(min_overlap):
                    seen.add(nxt)
                    stack.append(nxt)
        components.append(comp)
    report['n_components'] = len(components)

    # Memoize failed (idx, ref) measures until either frame WCS changes.
    fail_memo: set[tuple[int, int, int, int]] = set()
    wcs_ver = [0] * n

    def _tie(comp: list[int]) -> set[int]:
        if len(comp) < 2:
            return set()
        anchor_i = _optical_retie_anchor(
            comp,
            optical,
            paths,
            measure_fn=measure_fn,
            max_offset_arcsec=float(max_offset_arcsec),
        )
        locked = {anchor_i}
        pending = set(comp) - locked
        report['locked'].append(str(optical[anchor_i]))
        guard = 0
        while pending and guard < len(comp) + 2:
            guard += 1
            progress = False
            ranked: list[tuple[float, int, int]] = []
            for idx in pending:
                best_frac, best_ref = max(
                    (ov[idx][ref], ref) for ref in locked
                )
                ranked.append((best_frac, idx, best_ref))
            ranked.sort(reverse=True)
            for frac, idx, ref in ranked:
                if frac < float(min_overlap) or idx not in pending:
                    continue
                memo_key = (idx, ref, wcs_ver[idx], wcs_ver[ref])
                if memo_key in fail_memo:
                    continue
                try:
                    # Histogram bin threshold stays low: a real 5-8" WFPC2
                    # offset is wider than one 0.1" bin. Gate on the
                    # neighborhood peak_count below.
                    off = measure_fn(
                        optical[idx],
                        optical[ref],
                        max_offset_arcsec=float(max_offset_arcsec),
                        min_peak=min(8, int(min_peak)),
                    )
                except Exception as exc:
                    log.warning(
                        'Optical overlap retie measure failed for %s: %s',
                        optical[idx].name,
                        exc,
                    )
                    fail_memo.add(memo_key)
                    continue
                if not off.get('ok'):
                    fail_memo.add(memo_key)
                    continue
                peak = int(off.get('peak_count') or 0)
                if peak < int(min_peak):
                    fail_memo.add(memo_key)
                    continue
                abs_as = float(off.get('abs_arcsec') or 0.0)
                if abs_as > float(max_offset_arcsec):
                    fail_memo.add(memo_key)
                    continue
                applied = False
                if abs_as >= float(min_apply_arcsec):
                    dra = off.get('dra_deg')
                    ddec = off.get('ddec_deg')
                    if dra is None or ddec is None:
                        continue
                    _apply_optical_retie_shift(
                        optical[idx],
                        -float(dra),
                        -float(ddec),
                        apply_fn=apply_fn,
                    )
                    applied = True
                    wcs_ver[idx] += 1
                    report['shifted'].append(
                        {
                            'path': str(optical[idx]),
                            'ref': str(optical[ref]),
                            'abs_arcsec': abs_as,
                            'dra_arcsec': -float(off.get('dra_arcsec') or 0.0),
                            'ddec_arcsec': -float(off.get('ddec_arcsec') or 0.0),
                            'peak_count': peak,
                            'overlap': frac,
                        }
                    )
                    log.info(
                        'Optical overlap retie %s -> %s: applied dRA=%+.3f" '
                        'dDec=%+.3f" (|Delta|=%.3f", peak=%d, overlap=%.3f)',
                        optical[idx].name,
                        optical[ref].name,
                        -float(off.get('dra_arcsec') or 0.0),
                        -float(off.get('ddec_arcsec') or 0.0),
                        abs_as,
                        peak,
                        frac,
                    )
                locked.add(idx)
                pending.discard(idx)
                report['locked'].append(str(optical[idx]))
                progress = True
                if applied:
                    # Footprints are unchanged, but the next measure must
                    # see the updated WCS. Keep walking the ranked list;
                    # later frames remeasure against this frame.
                    pass
            if not progress:
                break
        return pending

    for comp in components:
        pending = _tie(comp)
        # A deep ACS frame can be the anchor while WFPC2 2dhist against it
        # fails. Those frames still overlap each other; tie that subset
        # onto its own deepest frame instead of leaving the visit offset.
        if len(pending) >= 2:
            log.info(
                'Optical overlap retie: %d frame(s) missed the anchor; '
                'tying that subset to itself',
                len(pending),
            )
            pending = _tie(sorted(pending))
        for idx in sorted(pending):
            report['untied'].append(str(optical[idx]))
            log.warning(
                'Optical overlap retie left %s untied '
                '(no %.0f%% overlap with a locked frame, or weak 2dhist)',
                optical[idx].name,
                100.0 * float(min_overlap),
            )
    log.info(
        'Optical overlap retie: shifted %d / %d optical frame(s) '
        'in %d component(s)',
        len(report['shifted']),
        n,
        len(components),
    )
    return report


def align_hst_raw_dir(
    raw_dir: str | Path,
    jhat_outdir: str | Path,
    *,
    patterns: tuple[str, ...] = ('*flc.fits', '*flt.fits', '*c0m.fits'),
    soft_fail: bool = True,
    gaia: bool = True,
    photfilename: str | Path | None = None,
    verbose: bool = False,
    jhat_params: dict | None = None,
    instruments: Sequence[str] | None = None,
    workers: int = 1,
    unanchored_filters: Sequence[str] | None = None,
) -> list[dict]:
    """
    Align all matching science frames under *raw_dir*.

    Skips ``*c1m.fits`` (DQ companions). When *photfilename* is set, frames are
    aligned to that catalog (``gaia`` is ignored). Returns per-file status dicts
    with keys ``path``, ``status``, ``error``, ``outpath``.

    Parameters
    ----------
    instruments : sequence of str or None, optional
        If set, only align frames whose ``INSTRUME`` (via
        :func:`st123.utils.helpers.get_instrument`) matches one of these
        names (case-insensitive; e.g. ``ACS``, ``WFC3`` to skip WFPC2).
    workers : int, optional
        Parallel JHAT worker processes (default 1 = serial). Values ``>1`` use
        a ``spawn`` :class:`~concurrent.futures.ProcessPoolExecutor`.
    unanchored_filters : sequence of str or None, optional
        Filter names whose prelim L3 had Gaia in the FOV but zero detections.
        Those frames use ``d2d_max=5"`` so JHAT can see ~arcsecond pipeline
        offsets that the default 2" cut misses.
    """
    from st123.utils.helpers import get_filter as _get_filter_for_nb
    from st123.utils.helpers import get_instrument

    raw = Path(raw_dir).expanduser().resolve()
    out = Path(jhat_outdir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    ref_phot = Path(photfilename).expanduser().resolve() if photfilename else None
    use_gaia = bool(gaia) and ref_phot is None
    allow = None
    if instruments:
        allow = {str(i).split('_')[0].strip().lower() for i in instruments if str(i).strip()}

    seen: set[str] = set()
    frames: list[Path] = []
    for pat in patterns:
        for path in sorted(raw.glob(pat)):
            name = path.name.lower()
            if name.endswith('c1m.fits'):
                continue
            key = str(path.resolve())
            if key in seen:
                continue
            seen.add(key)
            frames.append(path)

    # Also catch any stray absolute globs if raw_dir was passed oddly.
    if not frames:
        for pat in patterns:
            for path in sorted(Path(p) for p in glob.glob(str(raw / pat))):
                if path.name.lower().endswith('c1m.fits'):
                    continue
                key = str(path.resolve())
                if key in seen:
                    continue
                seen.add(key)
                frames.append(path)

    if allow:
        kept: list[Path] = []
        for path in frames:
            try:
                inst = get_instrument(path).split('_')[0].lower()
            except Exception:
                continue
            if inst in allow:
                kept.append(path)
        log.info(
            'HST instrument filter %s: %d -> %d frame(s)',
            sorted(allow),
            len(frames),
            len(kept),
        )
        frames = kept

    from st123.datamodels.hst import filter_hst_imaging_for_stage

    # Shared imaging ingest: EXPFLAG + grism/prism + WFC3/IR usability.
    frames, quality_dropped = filter_hst_imaging_for_stage(
        frames,
        stage='align',
        require_expflag=True,
        missing_ok=True,
        apply_wfc3_ir=True,
    )
    skipped_expflag: list[dict] = []
    for row in quality_dropped:
        bad = Path(row['path'])
        skipped_expflag.append(
            {
                'path': str(bad),
                # Policy soft-skip -- not an align algorithm failure.
                'status': 'skipped',
                'error': str(row.get('reason') or 'rejected'),
                'outpath': None,
                'align_mode': str(row.get('code') or 'REJECTED_EXPFLAG'),
            }
        )
        # Remove any stale JHAT product so mosaic/dolphot cannot pick it up.
        stale = _jhat_hst_output_path(bad, out)
        if stale.is_file():
            try:
                stale.unlink()
                log.info(
                    'align: removed stale rejected JHAT %s (%s)',
                    stale.name,
                    row.get('code'),
                )
            except OSError as exc:
                log.warning(
                    'align: could not remove stale JHAT %s: %s',
                    stale,
                    exc,
                )

    n_frames = len(frames)
    ref_desc = (
        f'refcat={ref_phot.name}'
        if ref_phot is not None
        else ('Gaia' if use_gaia else 'no-ref')
    )
    n_workers = _parallel_worker_budget(n_frames, workers) if n_frames else 1
    log.info(
        'HST JHAT batch: %d frame(s) under %s -> %s (%s; workers=%d)',
        n_frames,
        raw,
        out,
        ref_desc,
        n_workers,
    )

    jobs: list[dict[str, Any]] = []
    unanchored = {
        str(f).strip().lower() for f in (unanchored_filters or []) if str(f).strip()
    }
    if unanchored:
        log.warning(
            'Unanchored L3 filters %s: JHAT d2d_max=%.1f" (pipeline WCS may '
            'sit outside the default 2" match)',
            sorted(unanchored),
            float(HST_JHAT_UNANCHORED_D2D_MAX),
        )
    for i, frame in enumerate(frames, start=1):
        params = dict(jhat_params or {})
        if unanchored:
            try:
                filt = str(_get_filter_for_nb(frame)).strip().lower()
            except Exception:
                filt = ''
            if filt in unanchored:
                params['d2d_max'] = float(HST_JHAT_UNANCHORED_D2D_MAX)
                params['rough_cut_px_max'] = max(
                    float(params.get('rough_cut_px_max') or 15.0), 25.0
                )
        jobs.append(
            {
                'frame': str(frame.resolve()),
                'outdir': str(out),
                'index': i,
                'n_frames': n_frames,
                'ref_desc': ref_desc,
                'use_gaia': use_gaia,
                'photfilename': str(ref_phot) if ref_phot is not None else None,
                'verbose': bool(verbose),
                'jhat_params': params,
            }
        )

    results: list[dict] = []
    if n_workers <= 1 or n_frames <= 1:
        for job in jobs:
            entry = _hst_jhat_frame_worker(job)
            results.append(entry)
            if entry.get('status') == 'failed' and not soft_fail:
                raise RuntimeError(entry.get('error') or 'JHAT failed')
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed

        # spawn avoids fork+OpenMP/BLAS deadlocks after heavy scientific imports.
        ctx = mp.get_context('spawn')
        ordered: list[dict | None] = [None] * len(jobs)
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
        ) as pool:
            future_map = {
                pool.submit(_hst_jhat_frame_worker, job): i
                for i, job in enumerate(jobs)
            }
            for fut in as_completed(future_map):
                idx = future_map[fut]
                try:
                    ordered[idx] = fut.result()
                except Exception as exc:
                    frame = Path(jobs[idx]['frame'])
                    ordered[idx] = {
                        'path': str(frame),
                        'status': 'failed',
                        'error': f'{type(exc).__name__}: {exc}',
                        'outpath': None,
                    }
                    log.error(
                        'HST JHAT [%d/%d] worker crashed %s: %s',
                        jobs[idx]['index'],
                        n_frames,
                        frame.name,
                        exc,
                    )
                    continue
                entry = ordered[idx] or {}
                done = sum(1 for r in ordered if r is not None)
                if entry.get('status') == 'ok':
                    log.info(
                        'HST JHAT [%d/%d] ok %s (%d/%d done)',
                        jobs[idx]['index'],
                        n_frames,
                        Path(jobs[idx]['frame']).name,
                        done,
                        n_frames,
                    )
                else:
                    log.error(
                        'HST JHAT [%d/%d] failed %s (%d/%d done): %s',
                        jobs[idx]['index'],
                        n_frames,
                        Path(jobs[idx]['frame']).name,
                        done,
                        n_frames,
                        entry.get('error') or 'unknown',
                    )
        results = [r for r in ordered if r is not None]
        if not soft_fail:
            for entry in results:
                if entry.get('status') == 'failed':
                    raise RuntimeError(entry.get('error') or 'JHAT failed')

    # Narrowband mitigation: HST_REL -> L3 iterative refine -> group retie,
    # else PIPELINE copy. Prefer the batch photfilename, then l3_ref/.
    failed_nb = 0
    for r in results:
        if r.get('status') == 'ok' and r.get('outpath'):
            continue
        raw_p = Path(r.get('path') or '')
        if not raw_p.is_file():
            continue
        try:
            if is_hst_narrowband_filter(_get_filter_for_nb(raw_p)):
                failed_nb += 1
        except Exception:
            continue
    if failed_nb:
        nb_refcat = ref_phot if ref_phot is not None and ref_phot.is_file() else None
        if nb_refcat is None:
            nb_refcat = find_hst_l3_refcat(out)
        nb_abs = find_hst_abs_ref_image(out)
        log.info(
            'HST narrowband recovery: %d failed narrowband frame(s) -> '
            'HST_REL / L3 refine / PIPELINE (refcat=%s, abs_ref=%s)',
            failed_nb,
            nb_refcat.name if nb_refcat else 'none',
            nb_abs.name if nb_abs else 'none',
        )
        recover_failed_hst_narrowbands(
            results,
            out,
            pipeline_fallback=True,
            refcat=nb_refcat,
            abs_ref=nb_abs,
        )

    # Visit-relative / pipeline recovery for remaining JHAT failures
    # (0-object cuts, Vizier outages, broadband no-source; issues #11-13, #16).
    n_fail_left = sum(
        1
        for r in results
        if r.get('status') != 'ok' or not r.get('outpath')
    )
    if n_fail_left:
        log.info(
            'HST visit_relative recovery: %d failed frame(s) after JHAT/'
            'narrowband',
            n_fail_left,
        )
        recover_failed_hst_visit_relative(
            results, out, pipeline_fallback=True
        )

    if skipped_expflag:
        results.extend(skipped_expflag)

    # Persist detection caches once before the serial post-JHAT hot paths
    # (harmonize / retie / finalize QA) re-query the same frames repeatedly.
    ok_paths_pre = [
        Path(r['outpath']).resolve()
        for r in results
        if r.get('status') == 'ok' and r.get('outpath')
    ]
    abs_ref_warm = find_hst_abs_ref_image(out)
    if ok_paths_pre or (abs_ref_warm and abs_ref_warm.is_file()):
        from st123.datamodels.detection_cache import (
            ensure_pixel_detections,
            warm_detection_caches,
        )

        # Hub first in the parent (large; avoid concurrent float64 loads).
        if abs_ref_warm is not None and abs_ref_warm.is_file():
            try:
                t_hub = time.perf_counter()
                ensure_pixel_detections(abs_ref_warm, nsig=4.0, zero_mask=True)
                ensure_pixel_detections(
                    abs_ref_warm, nsig=5.0, zero_mask=False
                )
                log.info(
                    'Warmed abs-ref detection cache on %s in %.1fs',
                    abs_ref_warm.name,
                    time.perf_counter() - t_hub,
                )
            except Exception as exc:
                log.warning(
                    'Abs-ref detection cache warm failed for %s: %s',
                    abs_ref_warm.name,
                    exc,
                )
        if ok_paths_pre:
            t_warm = time.perf_counter()
            warm_rep = warm_detection_caches(
                ok_paths_pre,
                workers=max(1, int(workers)),
            )
            log.info(
                'Warmed frame detection caches: %d ok / %d failed '
                '(workers=%d, %.1fs)',
                int(warm_rep.get('n_ok') or 0),
                int(warm_rep.get('n_failed') or 0),
                max(1, int(workers)),
                time.perf_counter() - t_warm,
            )

    # Drop truncated / corrupt JHAT MEFs before harmonize. Primary-header
    # INSTRUME/FILTER still read on these files, so they would otherwise
    # join a filter group and MidRun-fail the stage (sn2020zbv #20).
    for r in results:
        outp = r.get('outpath')
        if r.get('status') != 'ok' or not outp:
            continue
        op = Path(outp)
        if hst_jhat_product_is_readable(op):
            continue
        quarantined = quarantine_unreadable_hst_jhat(op)
        r['status'] = 'failed'
        r['error'] = (
            'unreadable JHAT MEF'
            + (f' (quarantined as {quarantined.name})' if quarantined else '')
        )
        r['outpath'] = None
        log.warning(
            'Marking JHAT product unreadable after align: %s',
            op.name,
        )

    # Relative harmonize within each filter group so coadds are not ghosted
    # by inconsistent per-exposure JHAT solutions.
    n_ok = sum(1 for r in results if r.get('status') == 'ok' and r.get('outpath'))
    if n_ok >= 2:
        log.info(
            '[6/6] within-filter WCS harmonize on %d JHAT product(s) under %s',
            n_ok,
            out,
        )
        try:
            harm_rows = harmonize_hst_jhat_dir(
                out, workers=max(1, int(workers))
            )
            for row in harm_rows:
                status = row.get('status')
                if status == 'ok':
                    continue
                msg = row.get('error') or (
                    (row.get('harmonize') or {}).get('method') or 'harmonize failed'
                )
                if status == 'skipped':
                    log.warning(
                        'Post-align group harmonize skipped for %s/%s: %s',
                        row.get('instrument'),
                        row.get('filter'),
                        msg,
                    )
                    continue
                log.error(
                    'Post-align group harmonize failed for %s/%s: %s',
                    row.get('instrument'),
                    row.get('filter'),
                    msg,
                )
                if not soft_fail:
                    raise RuntimeError(msg)
        except Exception as exc:
            log.error('Post-align group harmonize failed: %s', exc)
            if not soft_fail:
                raise

    # Cross-visit optical tie. Filter harmonize will not compare F606W in
    # one visit to F814W in another, and mosaic leaves that residual under
    # assume_aligned. Do this after harmonize so a bad UV / sibling shift
    # can still be measured and removed.
    ok_paths = [
        Path(r['outpath'])
        for r in results
        if r.get('status') == 'ok' and r.get('outpath')
    ]
    if len(ok_paths) >= 2:
        try:
            retie_overlapping_optical_frames(ok_paths)
        except Exception as exc:
            log.warning('Optical overlap retie failed under %s: %s', out, exc)
            if not soft_fail:
                raise
        try:
            joint_translate_hst_frames(ok_paths)
        except Exception as exc:
            log.warning('Joint WCS fit failed under %s: %s', out, exc)
            if not soft_fail:
                raise

    # Absolute residual polish + JWST-style quality stamps / frame_qa.json.
    try:
        finalize_hst_jhat_dir_quality(
            out,
            results,
            refcat=ref_phot if ref_phot is not None else find_hst_l3_refcat(out),
            abs_ref=find_hst_abs_ref_image(out),
        )
    except Exception as exc:
        log.warning('HST frame quality finalize failed under %s: %s', out, exc)
    return results


def write_hst_alignment_summary(
    results: list[dict],
    summary_path: str | Path,
) -> Path:
    """Write ``alignment_summary.json`` (frame_qa written by finalize)."""
    path = Path(summary_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    n_ok = sum(1 for r in results if r.get('status') == 'ok')
    n_fail = sum(1 for r in results if r.get('status') == 'failed')
    n_skip = sum(1 for r in results if r.get('status') == 'skipped')
    payload = {
        'n_total': len(results),
        'n_ok': n_ok,
        'n_failed': n_fail,
        'n_skipped': n_skip,
        'results': results,
    }
    path.write_text(json.dumps(payload, indent=2, default=str) + '\n')
    # Ensure ASCII summary exists even if finalize already ran.
    outdir = path.parent
    if not (outdir / 'frame_qa.json').is_file():
        try:
            finalize_hst_jhat_dir_quality(outdir, results)
        except Exception as exc:
            log.warning('Could not finalize HST frame_qa under %s: %s', outdir, exc)
    elif not (outdir / 'alignment_summary.txt').is_file():
        rows = []
        for r in results:
            q = r.get('quality') or {}
            rows.append(
                {
                    'path': Path(r.get('outpath') or r.get('path') or '').name,
                    'filter': 'NA',
                    'status': r.get('status'),
                    'n_calibrators': q.get('n_calibrators'),
                    'dispersion_mas': q.get('dispersion_mas'),
                    'internal_max_delta_mas': q.get('internal_max_delta_mas'),
                    'align_mode': q.get('align_mode') or r.get('align_mode') or 'JHAT',
                    'algnref': q.get('algnref'),
                    'aligned_to': q.get('aligned_to'),
                }
            )
        try:
            write_alignment_summary_table(rows, outdir / 'alignment_summary.txt')
        except Exception:
            pass
    return path


def stamp_hst_jhat_quality(
    jhat_path: str | Path,
    *,
    refcat: str | Path | None = None,
    abs_ref: str | Path | None = None,
    align_mode: str = 'JHAT',
    internal_max_arcsec: float | None = None,
    match_radius_arcsec: float = 0.5,
) -> dict[str, Any]:
    """
    Measure abs catalog residual and stamp JWST-style quality headers.

    Prefers *refcat* (L3 phot); falls back to abs_ref image phot when needed.
    """
    jhat = Path(jhat_path).expanduser().resolve()
    report: dict[str, Any] = {
        'path': str(jhat),
        'ok': False,
        'align_mode': align_mode,
        'n_calibrators': None,
        'dispersion_mas': None,
        'internal_max_delta_mas': (
            float(internal_max_arcsec) * 1000.0
            if internal_max_arcsec is not None
            else None
        ),
    }
    if not jhat.is_file():
        report['error'] = 'missing jhat'
        return report

    ref_path = Path(refcat).expanduser().resolve() if refcat else None
    if ref_path is None or not ref_path.is_file():
        # Try sibling phot of abs_ref / l3_ref.
        for cand in (
            jhat.parent / 'l3_ref',
            jhat.parent,
        ):
            if not cand.is_dir():
                continue
            phots = sorted(cand.glob('coadd_*_drc.phot.txt')) + sorted(
                cand.glob('coadd_*_drz.phot.txt')
            )
            if phots:
                ref_path = phots[0]
                break
    aligned_to = str(ref_path) if ref_path and ref_path.is_file() else (
        str(abs_ref) if abs_ref else 'NA'
    )
    original_ref = str(abs_ref) if abs_ref else aligned_to

    residual = {
        'ok': False,
        'n_match': 0,
        'residual_arcsec': None,
        'residual_mean_arcsec': None,
        'residual_std_arcsec': None,
    }
    uv_sparse = _jhat_is_uv_sparse(jhat)
    report['uv_sparse'] = bool(uv_sparse)
    mean_as = None
    med_as = None
    std_as = None
    n_cal = None
    gaia_as = None
    n_gaia = None
    suspect = False

    # Sparse UV: trust UV_GAIA / header Gaia solve; never optical refcat or
    # morphological QA (and skip the slow DAO Gaia all-pairs residual).
    if uv_sparse:
        with as_datamodel(jhat).open(memmap=True) as hdul:
            hdr0 = hdul[0].header
            n_hdr = hdr0.get('ST123UGN', hdr0.get('NGAIAABS'))
            mode = str(hdr0.get('ALGNMODE') or align_mode or '').upper()
        try:
            n_gaia = int(n_hdr) if n_hdr is not None else None
        except (TypeError, ValueError):
            n_gaia = None
        report['n_gaia'] = n_gaia
        report['n_calibrators'] = n_gaia
        report['dispersion_mas'] = 0.0
        report['gaia_residual_arcsec'] = 0.0
        report['catastrophic'] = False
        report['ok'] = True
        report['abs_method'] = 'uv_gaia' if mode in ('UV_GAIA', 'GAIASIMP') else 'uv_pipeline'
        log.info(
            'UV-sparse quality %s: keep %s (n_gaia=%s); skip optical polish QA',
            jhat.name,
            mode or 'UV',
            n_gaia if n_gaia is not None else 'NA',
        )
    else:
        if ref_path is not None and ref_path.is_file():
            residual = measure_hst_narrowband_residual_vs_refcat(
                jhat,
                ref_path,
                match_radius_arcsec=float(match_radius_arcsec),
            )

        mean_as = residual.get('residual_mean_arcsec')
        med_as = residual.get('residual_arcsec')
        std_as = residual.get('residual_std_arcsec')
        n_cal = int(residual.get('n_match') or 0) if residual.get('ok') else None
        if med_as is not None:
            report['dispersion_mas'] = float(med_as) * 1000.0
        report['n_calibrators'] = n_cal
        report['ok'] = bool(residual.get('ok')) and abs_ok_local(
            med_as, n_calibrators=n_cal
        )
        suspect = bool(
            is_catastrophic_alignment(med_as, n_cal)
            or n_cal is None
            or int(n_cal) < 2 * int(FRAME_MIN_MATCH_HEALTHY)
            or (
                med_as is not None
                and float(med_as) > float(FRAME_SPARSE_TOL_ARCSEC)
            )
        )
        gaia_method = None
        if suspect:
            gaia = measure_hst_sky_offset_vs_gaia(
                jhat,
                max_offset_arcsec=float(FRAME_CATASTROPHIC_RECOVER_MAX_ARCSEC),
                min_matches=int(FRAME_MIN_MATCH_HEALTHY),
            )
            if gaia.get('ok'):
                gaia_as = float(gaia.get('abs_arcsec') or 0.0)
                n_gaia = int(gaia.get('peak_count') or gaia.get('n_match') or 0)
                gaia_method = str(gaia.get('method') or 'gaia_match')
                report['gaia_residual_arcsec'] = gaia_as
                report['n_gaia'] = n_gaia
                report['gaia_method'] = gaia_method
                log.info(
                    'Gaia residual %s: %.1f mas (n=%s, method=%s)',
                    jhat.name,
                    1000.0 * gaia_as,
                    n_gaia,
                    gaia_method,
                )
        report['catastrophic'] = is_catastrophic_alignment(
            med_as,
            n_cal,
            # Crowded gaia_match NN is diagnostic only; only 2dhist vetoes.
            gaia_residual_arcsec=gaia_as if (
                gaia_method and '2dhist' in str(gaia_method).lower()
            ) else None,
            n_gaia=n_gaia if (
                gaia_method and '2dhist' in str(gaia_method).lower()
            ) else None,
            gaia_method=gaia_method,
        )
    # Frame QA uses catalog / Gaia only. Galaxy-peak and full-image xcorr are
    # not applicable to most HST fields (blank / HUDF / multi-peak hosts) and
    # must not drive catastrophic flags or abs OK (rule 9).
    report['algnref'] = original_ref
    report['aligned_to'] = aligned_to
    report['residual'] = residual
    if not uv_sparse:
        trusted = trusted_abs_residual_arcsec(report)
        report['abs_method'] = trusted.get('method')
        report['ok'] = abs_ok_local(
            trusted.get('residual_arcsec'),
            n_calibrators=trusted.get('n_calibrators'),
            method=trusted.get('method'),
        )

    stamp_quality_headers(
        jhat,
        align_mode=align_mode,
        original_ref=original_ref,
        aligned_to=aligned_to,
        abs_mean_arcsec=float(mean_as) if mean_as is not None else None,
        abs_median_arcsec=float(med_as) if med_as is not None else None,
        abs_std_arcsec=float(std_as) if std_as is not None else None,
        n_calibrators=n_cal if n_cal is not None else n_gaia,
        internal_max_arcsec=internal_max_arcsec,
        catalog_basename=ref_path.name if ref_path else None,
        catastrophic=bool(report['catastrophic']),
        image_peak_arcsec=report.get('image_peak_arcsec'),
        image_xcorr_arcsec=report.get('image_residual_arcsec'),
        image_xcorr_n_inner=(
            int((report.get('image_xcorr') or {}).get('n_inner') or 0)
            if isinstance(report.get('image_xcorr'), dict)
            else None
        ),
    )
    if med_as is not None:
        log.info(
            'Final dispersion %s: mean=%.1f mas median=%.1f mas n_cal=%s '
            '(internal max=%.1f mas)',
            jhat.name,
            1000.0 * float(mean_as or med_as),
            1000.0 * float(med_as),
            n_cal if n_cal is not None else 'NA',
            1000.0 * float(internal_max_arcsec or 0.0),
        )
    return report


def abs_ok_local(
    residual_arcsec: float | None,
    *,
    n_calibrators: int | None = None,
    method: str | None = None,
) -> bool:
    """Local wrapper so stamp helpers need not import frame_qa.abs_ok by name."""
    from st123.stages.alignment.frame_qa import abs_ok as _abs_ok

    return _abs_ok(
        residual_arcsec, n_calibrators=n_calibrators, method=method
    )


def polish_hst_jhat_abs_residual(
    jhat_path: str | Path,
    refcat: str | Path,
    *,
    tol_arcsec: float = FRAME_ABS_RETIE_TOL_ARCSEC,
    max_apply_arcsec: float = FRAME_ABS_RETIE_MAX_APPLY_ARCSEC,
    min_matches: int = FRAME_MIN_MATCH_HEALTHY,
) -> dict[str, Any]:
    """
    Catalog residual polish onto *refcat* when residual is in (tol, max_apply].

    Mirrors JWST hub abs retie: small coherent CRVAL nudge then re-measure.
    Sparse UV products skip this path (optical refcat morphology mismatch).
    """

    jhat = Path(jhat_path).expanduser().resolve()
    ref = Path(refcat).expanduser().resolve()
    report: dict[str, Any] = {
        'path': str(jhat),
        'applied': False,
        'ok': False,
    }
    if not jhat.is_file() or not ref.is_file():
        report['error'] = 'missing jhat/refcat'
        return report
    if _jhat_is_uv_sparse(jhat):
        report['skipped_uv_sparse'] = True
        report['ok'] = True
        return report
    pre = measure_hst_narrowband_residual_vs_refcat(jhat, ref, match_radius_arcsec=0.5)
    report['pre'] = pre
    if not pre.get('ok'):
        return report
    n = int(pre.get('n_match') or 0)
    shift = float(pre.get('abs_arcsec') or 0.0)
    report['ok'] = shift <= coherent_tol_arcsec(n)
    if n < int(min_matches):
        report['skipped_sparse'] = True
        return report
    if shift <= float(tol_arcsec) or shift > float(max_apply_arcsec):
        return report
    dra_deg = float(pre['dra_deg'])
    ddec_deg = float(pre['ddec_deg'])
    with as_datamodel(jhat).open(mode='update', memmap=False) as hdul:
        apply_sky_translation_to_sci(
            hdul,
            dra_deg,
            ddec_deg,
            comment='st123: abs residual polish vs refcat',
        )
        hdul[0].header['ST123VAB'] = (True, 'st123: abs residual polish')
        hdul[0].header['ALGNMODE'] = ('VISIT_ABS', 'abs residual polish')
        hdul.flush()
    report['applied'] = True
    post = measure_hst_narrowband_residual_vs_refcat(jhat, ref, match_radius_arcsec=0.5)
    report['post'] = post
    post_shift = float(post.get('residual_arcsec') or post.get('abs_arcsec') or shift)
    post_n = int(post.get('n_match') or 0)
    worsened = (
        not post.get('ok')
        or post_shift > shift + 0.005
        or is_catastrophic_alignment(post_shift, post_n)
    )
    if worsened:
        with as_datamodel(jhat).open(mode='update', memmap=False) as hdul:
            apply_sky_translation_to_sci(
                hdul,
                -dra_deg,
                -ddec_deg,
                comment='st123: revert abs residual polish',
            )
            hdul[0].header['ST123VAB'] = (
                False,
                'st123: abs residual polish reverted',
            )
            hdul.flush()
        report['applied'] = False
        report['reverted'] = True
        report['ok'] = shift <= coherent_tol_arcsec(n)
        log.warning(
            'Abs residual polish reverted %s: %.1f -> %.1f mas (n=%s); kept pre',
            jhat.name,
            1000.0 * shift,
            1000.0 * post_shift,
            post_n or n,
        )
        return report
    if post.get('ok'):
        report['ok'] = float(post['residual_arcsec']) <= coherent_tol_arcsec(
            int(post.get('n_match') or 0)
        )
    log.info(
        'Abs residual polish %s: %.1f -> %.1f mas (n=%s)',
        jhat.name,
        1000.0 * shift,
        1000.0 * float((post.get('residual_arcsec') or shift)),
        post.get('n_match') or n,
    )
    return report


def _hst_instrument_key(path: str | Path) -> str:
    """Coarse instrument tag (``acs`` / ``wfc3`` / ``wfpc2`` / ``unk``)."""
    try:
        from st123.utils.helpers import get_instrument

        return get_instrument(path).split('_')[0].lower() or 'unk'
    except Exception:
        name = Path(path).name.lower()
        for tok in ('acs', 'wfc3', 'wfpc2'):
            if tok in name:
                return tok
        return 'unk'


def _pick_healthy_sibling_donor(
    cat: Path,
    goods: Sequence[Path],
) -> Path | None:
    """Prefer same-visit, then same-instrument, then any healthy donor."""
    if not goods:
        return None
    visit = _hst_visit_key(cat)
    same_visit = [g for g in goods if _hst_visit_key(g) == visit]
    if same_visit:
        return max(same_visit, key=_frame_exptime)
    inst = _hst_instrument_key(cat)
    same_inst = [g for g in goods if _hst_instrument_key(g) == inst]
    if same_inst:
        return max(same_inst, key=_frame_exptime)
    return max(list(goods), key=_frame_exptime)


def recover_catastrophic_hst_via_visit_siblings(
    catastrophic: Sequence[str | Path],
    healthy: Sequence[str | Path],
) -> dict[str, Any]:
    """
    Salvage catastrophic JHAT frames by copying a healthy sibling WCS.

    Abs-ref image locks often fail when the hub is a different instrument
    (WFPC2 vs ACS L3) or filter (F658N vs F555W). Prefer a same-visit OK
    peer, then same-instrument, then any healthy frame (clinic / issues
    #9-14, sn1999br WFPC2 visits with no intra-visit OK donor).
    """
    cats = [
        Path(p).expanduser().resolve()
        for p in catastrophic
        if Path(p).is_file() and not _jhat_is_uv_sparse(p)
    ]
    goods = [
        Path(p).expanduser().resolve()
        for p in healthy
        if Path(p).is_file()
    ]
    report: dict[str, Any] = {
        'ok': True,
        'method': 'visit_sibling',
        'n_input': len(cats),
        'recovered': [],
        'failed': [],
    }
    if not cats or not goods:
        report['ok'] = False
        report['error'] = 'no catastrophic or healthy frames'
        return report

    for cat in cats:
        donor = _pick_healthy_sibling_donor(cat, goods)
        # Never rewrite a (non-UV) frame from a UV donor, or vice versa.
        if donor is not None and _jhat_is_uv_sparse(donor):
            report['failed'].append(
                {'path': str(cat), 'error': 'uv_sparse_donor_skipped'}
            )
            continue
        if donor is None:
            report['failed'].append(
                {'path': str(cat), 'error': 'no healthy donor'}
            )
            continue
        donor_raw = _raw_sibling_for_jhat(donor)
        cat_raw = _raw_sibling_for_jhat(cat)
        if donor_raw is None or cat_raw is None:
            report['failed'].append(
                {'path': str(cat), 'error': 'missing raw sibling'}
            )
            continue
        try:
            dra_deg, ddec_deg = _jhat_minus_raw_sky_shift(donor, donor_raw)
        except Exception as exc:
            report['failed'].append(
                {
                    'path': str(cat),
                    'error': f'donor shift failed: {type(exc).__name__}: {exc}',
                }
            )
            continue
        try:
            # Re-seed from raw pipeline WCS, then apply the donor's JHAT shift.
            dest = write_hst_jhat_from_raw(cat_raw, cat.parent)
            restore_pipeline_relative_wcs_with_common_shift(
                [dest], dra_deg=float(dra_deg), ddec_deg=float(ddec_deg)
            )
            write_hst_narrowband_provenance(
                dest,
                align_mode='HST_REL',
                aligned_to=str(donor),
            )
            stamp_quality_headers(
                dest,
                align_mode='HST_REL',
                catastrophic=False,
                quality_flag='RECOVERED_IMAGE',
            )
        except Exception as exc:
            report['failed'].append(
                {
                    'path': str(cat),
                    'error': f'{type(exc).__name__}: {exc}',
                }
            )
            continue
        donor_kind = (
            'same_visit'
            if _hst_visit_key(donor) == _hst_visit_key(cat)
            else (
                'same_instrument'
                if _hst_instrument_key(donor) == _hst_instrument_key(cat)
                else 'any_healthy'
            )
        )
        report['recovered'].append(
            {
                'path': str(dest),
                'donor': str(donor),
                'donor_kind': donor_kind,
                'dra_arcsec': float(dra_deg) * 3600.0,
                'ddec_arcsec': float(ddec_deg) * 3600.0,
            }
        )
        log.info(
            'Visit-sibling salvage %s from donor %s (%s) '
            '(dRA=%+.3f" dDec=%+.3f")',
            dest.name,
            donor.name,
            donor_kind,
            float(dra_deg) * 3600.0,
            float(ddec_deg) * 3600.0,
        )
    report['ok'] = bool(report['recovered'])
    report['n_recovered'] = len(report['recovered'])
    return report


def polish_catastrophic_hst_via_abs_xcorr(
    frames: Sequence[str | Path],
    *,
    abs_ref: str | Path | None = None,
    max_leftover_arcsec: float = FRAME_L3_IMAGE_OFFSET_TOL_ARCSEC,
) -> dict[str, Any]:
    """
    Apply a dense abs-hub image_xcorr residual to clear near-miss locks.

    After visit-abs recovery, WFPC2 frames can sit just above the 200 mas
    catastrophic gate (sn1999br ``u6ea86*`` ~250 mas) while Gaia NN remains
    several arcsec off. A single CRVAL polish from a dense leftover brings
    them under the gate without discarding the exposure.
    """
    live = [
        Path(p).expanduser().resolve()
        for p in frames
        if Path(p).is_file() and not _jhat_is_uv_sparse(p)
    ]
    report: dict[str, Any] = {
        'ok': True,
        'method': 'abs_xcorr_polish',
        'n_input': len(live),
        'recovered': [],
        'failed': [],
    }
    hub = Path(abs_ref).expanduser().resolve() if abs_ref else None
    if hub is None or not hub.is_file() or not live:
        report['ok'] = False
        report['error'] = 'missing abs hub or frames'
        return report

    for path in live:
        xc = measure_hst_sky_offset_image_xcorr(
            path,
            hub,
            max_offset_arcsec=float(max_leftover_arcsec),
        )
        if not xc.get('ok') or xc.get('abs_arcsec') is None:
            report['failed'].append(
                {'path': str(path), 'error': 'no dense abs xcorr'}
            )
            continue
        leftover = float(xc['abs_arcsec'])
        n_inner = int(xc.get('n_inner') or 0)
        if n_inner < int(FRAME_IMAGE_XCORR_MIN_INNER):
            report['failed'].append(
                {
                    'path': str(path),
                    'error': f'sparse xcorr n_inner={n_inner}',
                }
            )
            continue
        if leftover <= float(FRAME_CATASTROPHIC_TOL_ARCSEC):
            # Already inside the gate; nothing to apply.
            report['recovered'].append(
                {
                    'path': str(path),
                    'applied': False,
                    'leftover_arcsec': leftover,
                    'n_inner': n_inner,
                }
            )
            continue
        if leftover > float(max_leftover_arcsec):
            report['failed'].append(
                {
                    'path': str(path),
                    'error': f'leftover {leftover:.3f}" exceeds polish cap',
                }
            )
            continue
        try:
            # Apply on the current JHAT WCS -- do NOT restore pipeline WCS
            # (that would throw away the near-miss JHAT lock and leave only
            # a tiny CRVAL nudge on a several-arcsec pipeline offset).
            with as_datamodel(path).open(mode='update', memmap=False) as hdul:
                apply_sky_translation_to_sci(
                    hdul,
                    -float(xc['dra_deg']),
                    -float(xc['ddec_deg']),
                    comment='st123: abs-xcorr polish of near-miss JHAT',
                )
        except Exception as exc:
            report['failed'].append(
                {
                    'path': str(path),
                    'error': f'{type(exc).__name__}: {exc}',
                }
            )
            continue
        post = measure_hst_sky_offset_image_xcorr(
            path,
            hub,
            max_offset_arcsec=float(max_leftover_arcsec),
            sci_ext=xc.get('sci_ext'),
        )
        post_as = (
            float(post['abs_arcsec'])
            if post.get('ok') and post.get('abs_arcsec') is not None
            else None
        )
        if post_as is None or post_as > float(FRAME_CATASTROPHIC_TOL_ARCSEC):
            report['failed'].append(
                {
                    'path': str(path),
                    'error': (
                        'polish leftover still high: '
                        f'{post_as if post_as is not None else "n/a"}'
                    ),
                    'pre_arcsec': leftover,
                    'post_arcsec': post_as,
                }
            )
            continue
        stamp_quality_headers(
            path,
            align_mode='VISIT_ABS',
            catastrophic=False,
            quality_flag='RECOVERED_IMAGE',
        )
        report['recovered'].append(
            {
                'path': str(path),
                'applied': True,
                'pre_arcsec': leftover,
                'post_arcsec': post_as,
                'n_inner': n_inner,
                'dra_arcsec': float(xc.get('dra_arcsec') or 0.0),
                'ddec_arcsec': float(xc.get('ddec_arcsec') or 0.0),
            }
        )
        log.info(
            'Abs-xcorr polish %s: %.1f mas -> %.1f mas (n_inner=%s)',
            path.name,
            1000.0 * leftover,
            1000.0 * post_as,
            n_inner,
        )
    report['ok'] = bool(report['recovered'])
    report['n_recovered'] = sum(
        1 for row in report['recovered'] if row.get('applied') is not False
    )
    # Count already-under-gate as recovered for bookkeeping.
    report['n_recovered'] = len(report['recovered'])
    return report


def _xcorr_chip_residual(stats: Mapping[str, Any]) -> tuple[float, int]:
    """Worst |shift| among SCI extensions that actually overlap the hub.

    ``measure_hst_sky_offset_image_xcorr`` reports the smallest shift. After
    a trial CRVAL update that chip sits at ~0 by construction, so a one-chip
    sidelobe (eso494-026 F606W, 48" on extension 2) looks confirmed. A real
    translation moves every chip. Return that worst residual.
    """
    cands = [c for c in (stats.get('candidates') or []) if c.get('ok')]
    if not cands and stats.get('ok'):
        cands = [stats]
    strong = [
        c for c in cands
        if int(c.get('n_inner') or c.get('peak_count') or 0)
        >= int(FRAME_IMAGE_XCORR_MIN_INNER)
    ]
    use = strong or cands
    if not use:
        return 1e9, 0
    worst = max(use, key=lambda c: float(c.get('abs_arcsec') or 0.0))
    return (
        float(worst.get('abs_arcsec') or 0.0),
        int(worst.get('n_inner') or worst.get('peak_count') or 0),
    )


def _applied_xcorr_shift_arcsec(cand: Mapping[str, Any]) -> tuple[float, float]:
    """Sky shift (arcsec) that applying *cand* writes onto pipeline CRVAL.

    The candidate stores img-ref. Recovery applies the opposite sign, which
    is the raw -> jhat translation ``_jhat_minus_raw_sky_shift`` measures.
    """
    return (
        -float(cand.get('dra_arcsec') or 0.0),
        -float(cand.get('ddec_arcsec') or 0.0),
    )


def _sky_shift_disagrees(
    dra_a: float,
    ddec_a: float,
    dra_b: float,
    ddec_b: float,
    tol_arcsec: float,
) -> bool:
    delta = (
        (float(dra_a) - float(dra_b)) ** 2
        + (float(ddec_a) - float(ddec_b)) ** 2
    ) ** 0.5
    return delta > float(tol_arcsec)


def _healthy_sibling_rejects_shift(
    cand: Mapping[str, Any],
    healthy: Sequence[Path],
    anchor: Path,
    *,
    tol_arcsec: float = FRAME_VISIT_SHIFT_AGREE_ARCSEC,
) -> bool:
    """True when a same-visit aligned frame was not moved by this shift.

    HST dithers inside a visit are sub-arcsecond. A 47" cross-correlation
    that leaves a healthy sibling at its ~2" JHAT shift is a false lock.
    """
    if not healthy:
        return False
    visit = _hst_visit_key(anchor)
    applied = _applied_xcorr_shift_arcsec(cand)
    for donor in healthy:
        if _hst_visit_key(donor) != visit:
            continue
        raw = _raw_sibling_for_jhat(donor)
        if raw is None:
            continue
        try:
            dra_deg, ddec_deg = _jhat_minus_raw_sky_shift(donor, raw)
        except Exception:
            continue
        if _sky_shift_disagrees(
            applied[0],
            applied[1],
            float(dra_deg) * 3600.0,
            float(ddec_deg) * 3600.0,
            tol_arcsec,
        ):
            return True
    return False


def _large_shift_gaia_confirms(
    cand_abs: float,
    gaia_pipe_as: float | None,
    gaia_post: Mapping[str, Any],
) -> bool:
    """A tens-of-arcsec image shift must move the Gaia residual with it.

    Nearest-neighbour ``gaia_match`` stays near 1" on both the pipeline WCS
    and a 48" sidelobe (eso494-026). A real recovery drops a coherent
    ``gaia_2dhist`` peak by about the shift that was applied.
    """
    if not gaia_post.get('ok') or gaia_post.get('abs_arcsec') is None:
        return False
    g_as = float(gaia_post['abs_arcsec'])
    if float(cand_abs) <= 5.0:
        cap = (
            max(float(gaia_pipe_as) + 1.0, 2.0)
            if gaia_pipe_as is not None
            else 2.0
        )
        return g_as <= cap
    if g_as > 2.0:
        return False
    if '2dhist' not in str(gaia_post.get('method') or '').lower():
        return False
    if gaia_pipe_as is None:
        return True
    return (float(gaia_pipe_as) - g_as) >= 0.5 * float(cand_abs)


def frames_off_visit_sibling(
    results: Sequence[Mapping[str, Any]],
    *,
    tol_arcsec: float = FRAME_VISIT_SHIFT_AGREE_ARCSEC,
) -> tuple[list[Path], list[Path]]:
    """Frames whose CRVAL jump disagrees with a same-visit JHAT solution.

    Catalog scatter under 500 mas cleared u6eai103m after the 47" move, so
    the catastrophic gate never handed it to sibling salvage. Compare the
    raw -> jhat shift directly.
    """
    donors: list[Path] = []
    others: list[Path] = []
    for row in results:
        if row.get('status') != 'ok':
            continue
        path = Path(str(row.get('outpath') or '')).expanduser()
        if not path.is_file() or _jhat_is_uv_sparse(path):
            continue
        path = path.resolve()
        quality = row.get('quality') if isinstance(row.get('quality'), Mapping) else {}
        mode = str(
            row.get('align_mode')
            or (quality or {}).get('align_mode')
            or ''
        )
        if mode == 'JHAT':
            donors.append(path)
        else:
            others.append(path)
    outliers: list[Path] = []
    for path in others:
        visit = _hst_visit_key(path)
        raw = _raw_sibling_for_jhat(path)
        if raw is None:
            continue
        try:
            dra_deg, ddec_deg = _jhat_minus_raw_sky_shift(path, raw)
        except Exception:
            continue
        for donor in donors:
            if _hst_visit_key(donor) != visit:
                continue
            donor_raw = _raw_sibling_for_jhat(donor)
            if donor_raw is None:
                continue
            try:
                s_dra, s_ddec = _jhat_minus_raw_sky_shift(donor, donor_raw)
            except Exception:
                continue
            if _sky_shift_disagrees(
                float(dra_deg) * 3600.0,
                float(ddec_deg) * 3600.0,
                float(s_dra) * 3600.0,
                float(s_ddec) * 3600.0,
                tol_arcsec,
            ):
                outliers.append(path)
                break
    return outliers, donors


def recover_catastrophic_hst_jhat(
    frames: Sequence[str | Path],
    *,
    abs_ref: str | Path | None = None,
    refcat: str | Path | None = None,
    max_offset_arcsec: float = FRAME_CATASTROPHIC_RECOVER_MAX_ARCSEC,
    min_peak: int = FRAME_ABS_RETIE_MIN_PEAK,
    healthy: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """
    Recover a visit whose JHAT solution is a sparse false lock far from Gaia.

    Restores pipeline WCS, measures a galaxy-peak / wide 2-D histogram vs
    the aligned abs hub (else Gaia), applies one common CRVAL shift, then
    refines onto the L3 phot catalog. Used when the true offset sits
    outside JHAT ``d2d_max`` (SN 2014cx F606W is 25" west / 6" north of
    F555W on the shared stamp).
    """
    live = [
        Path(p).expanduser().resolve()
        for p in frames
        if Path(p).is_file()
        and _frame_exptime(p) > 0
        and not _jhat_is_uv_sparse(p)
    ]
    report: dict[str, Any] = {
        'ok': False,
        'applied': False,
        'n_frames': len(live),
        'method': None,
        'abs_arcsec': 0.0,
        'frames': [str(p) for p in live],
    }
    if not live:
        report['error'] = 'no live frames'
        report['skipped_uv_sparse'] = True
        return report
    restore_pipeline_relative_wcs_with_common_shift(
        live, dra_deg=0.0, ddec_deg=0.0
    )
    anchor = max(live, key=_frame_exptime)
    report['anchor'] = str(anchor)
    abs_path = Path(abs_ref).expanduser().resolve() if abs_ref else None
    off: dict[str, Any] = {'ok': False}
    already_applied = False
    xcorr_cands: list[dict[str, Any]] = []
    healthy_paths = [
        Path(p).expanduser().resolve()
        for p in (healthy or [])
        if Path(p).is_file()
    ]
    if abs_path is not None and abs_path.is_file():
        # Pipeline-WCS Gaia residual: used to reject UV-galaxy-on-optical-star
        # false locks (sn2020mmz F275W locked onto the SW ACS star -- image
        # leftover ~0.01" while Gaia jumped 0.6" -> 10.7").
        gaia_pipe = measure_hst_sky_offset_vs_gaia(
            anchor,
            max_offset_arcsec=float(max_offset_arcsec),
            min_matches=max(int(min_peak), 8),
        )
        gaia_pipe_as = (
            float(gaia_pipe['abs_arcsec'])
            if gaia_pipe.get('ok') and gaia_pipe.get('abs_arcsec') is not None
            else None
        )
        xc_pre: dict[str, Any] = {'ok': False}
        best_smooth: dict[str, Any] | None = None

        # Prefer image_xcorr first: multi-hub smooth_peak is expensive
        # (restore + Gaia per peak) and often accepts nucleus-on-star
        # locks when leftover is checked only vs the chosen hub peak
        # (sn2004g F658N: 46" accepted, Gaia 0.9", content still ~34" off).
        xc_pre = measure_hst_sky_offset_image_xcorr(
            anchor,
            abs_path,
            max_offset_arcsec=float(max_offset_arcsec),
        )
        xcorr_cands = [
            c for c in (xc_pre.get('candidates') or []) if c.get('ok')
        ]
        if not xcorr_cands and xc_pre.get('ok'):
            xcorr_cands = [xc_pre]
        log.info(
            'Catastrophic recovery: trying image_xcorr first '
            '(%d candidate(s); pre-Gaia=%s)',
            len(xcorr_cands),
            f'{gaia_pipe_as:.3f}"' if gaia_pipe_as is not None else 'n/a',
        )

        if not off.get('ok'):
            if not xcorr_cands:
                xc = measure_hst_sky_offset_image_xcorr(
                    anchor,
                    abs_path,
                    max_offset_arcsec=float(max_offset_arcsec),
                )
                xcorr_cands = [
                    c for c in (xc.get('candidates') or []) if c.get('ok')
                ]
                if not xcorr_cands and xc.get('ok'):
                    xcorr_cands = [xc]
            # Large offsets are real for some visits, but a one-chip
            # sidelobe is larger than the true shift. Try strong peaks
            # first and require the other chips, Gaia, and any healthy
            # sibling to land on the same translation.
            xcorr_cands = sorted(
                xcorr_cands,
                key=lambda c: (
                    -float(c.get('corr') or 0.0),
                    -int(c.get('n_inner') or c.get('peak_count') or 0),
                    -float(c.get('abs_arcsec') or 0.0),
                ),
            )
            # Match smooth_peak leftover tol (1"); 0.25" was rejecting real
            # ~50" UV recoveries whose post-shift xcorr sat at a few tenths.
            xcorr_left_tol = float(FRAME_L3_IMAGE_OFFSET_TOL_ARCSEC)
            best_left: dict[str, Any] | None = None
            best_left_as = 1e9

            def _confirm_xcorr_lock(
                cand: Mapping[str, Any],
            ) -> tuple[bool, float, str]:
                gaia_post = measure_hst_sky_offset_vs_gaia(
                    anchor,
                    max_offset_arcsec=float(max_offset_arcsec),
                    min_matches=max(int(min_peak), 8),
                )
                g_as = (
                    float(gaia_post['abs_arcsec'])
                    if gaia_post.get('ok') and gaia_post.get('abs_arcsec') is not None
                    else 1e9
                )
                if not _large_shift_gaia_confirms(
                    float(cand.get('abs_arcsec') or 0.0),
                    gaia_pipe_as,
                    gaia_post,
                ):
                    return False, g_as, 'gaia'
                if _healthy_sibling_rejects_shift(
                    cand, healthy_paths, anchor
                ):
                    return False, g_as, 'sibling'
                return True, g_as, 'ok'

            for cand in xcorr_cands:
                restore_pipeline_relative_wcs_with_common_shift(
                    live, dra_deg=0.0, ddec_deg=0.0
                )
                restore_pipeline_relative_wcs_with_common_shift(
                    live,
                    dra_deg=-float(cand['dra_deg']),
                    ddec_deg=-float(cand['ddec_deg']),
                )
                # Do not pin sci_ext: the chip that produced the peak is
                # at ~0 after the trial even when the other chips are not.
                left = measure_hst_sky_offset_image_xcorr(
                    anchor,
                    abs_path,
                    max_offset_arcsec=float(max_offset_arcsec),
                )
                leftover, n_inner_left = _xcorr_chip_residual(left)
                if leftover < best_left_as:
                    best_left_as = leftover
                    best_left = {
                        'cand': cand,
                        'leftover': leftover,
                        'n_inner': n_inner_left,
                    }

                if leftover <= xcorr_left_tol and n_inner_left >= int(
                    FRAME_IMAGE_XCORR_MIN_INNER
                ):
                    locked, gaia_as, why = _confirm_xcorr_lock(cand)
                    if not locked:
                        log.info(
                            'Catastrophic image_xcorr rejected (|Delta|=%.3f" '
                            'leftover=%.3f" Gaia %.3f" reason=%s); '
                            'trying next candidate',
                            float(cand.get('abs_arcsec') or 0.0),
                            leftover,
                            gaia_as,
                            why,
                        )
                        continue
                    off = cand
                    already_applied = True
                    report['method'] = 'image_xcorr'
                    report['probe'] = {
                        'abs_arcsec': cand.get('abs_arcsec'),
                        'peak_count': cand.get('peak_count'),
                        'sci_ext': cand.get('sci_ext'),
                        'dx': cand.get('dx'),
                        'dy': cand.get('dy'),
                        'leftover_arcsec': leftover,
                        'gaia_abs_arcsec': gaia_as,
                    }
                    break
            # Accept the best improvement even when leftover is a bit soft
            # (UV morphology vs optical hub); require clear improvement + Gaia.
            if (
                not off.get('ok')
                and best_left is not None
                and float(best_left['leftover'])
                <= max(xcorr_left_tol, 2.0)
                and float(best_left['cand'].get('abs_arcsec') or 0.0) > 5.0
                and int(best_left.get('n_inner') or 0)
                >= max(50, int(FRAME_IMAGE_XCORR_MIN_INNER) // 4)
            ):
                cand = best_left['cand']
                restore_pipeline_relative_wcs_with_common_shift(
                    live, dra_deg=0.0, ddec_deg=0.0
                )
                restore_pipeline_relative_wcs_with_common_shift(
                    live,
                    dra_deg=-float(cand['dra_deg']),
                    ddec_deg=-float(cand['ddec_deg']),
                )
                gaia_ok, gaia_as, why = _confirm_xcorr_lock(cand)
                if not gaia_ok:
                    log.info(
                        'Catastrophic soft image_xcorr rejected '
                        '(|Delta|=%.3f" reason=%s Gaia %.3f")',
                        float(cand.get('abs_arcsec') or 0.0),
                        why,
                        gaia_as,
                    )
                    restore_pipeline_relative_wcs_with_common_shift(
                        live, dra_deg=0.0, ddec_deg=0.0
                    )
                elif gaia_ok:
                    off = cand
                    already_applied = True
                    report['method'] = 'image_xcorr'
                    report['probe'] = {
                        'abs_arcsec': cand.get('abs_arcsec'),
                        'peak_count': cand.get('peak_count'),
                        'sci_ext': cand.get('sci_ext'),
                        'leftover_arcsec': best_left['leftover'],
                        'soft_leftover': True,
                        'gaia_abs_arcsec': gaia_as,
                    }
                    log.info(
                        'Catastrophic image_xcorr accepted with soft leftover '
                        '%.3f" (pre |Delta|=%.3f", Gaia=%.3f")',
                        float(best_left['leftover']),
                        float(cand.get('abs_arcsec') or 0.0),
                        gaia_as,
                    )
            if not off.get('ok') and xcorr_cands:
                log.info(
                    'Catastrophic image_xcorr candidates failed leftover '
                    '(best=%.3f", tol=%.3f"); falling back',
                    best_left_as if best_left is not None else -1.0,
                    xcorr_left_tol,
                )
                restore_pipeline_relative_wcs_with_common_shift(
                    live, dra_deg=0.0, ddec_deg=0.0
                )

        # Smooth hub-peak pairing only after xcorr failed. Skip narrowband /
        # sparse UV: morphology vs continuum / optical hub is the wrong model.
        from st123.utils.helpers import get_filter as _get_filter_cat

        try:
            anchor_filt = str(_get_filter_cat(anchor) or '')
        except Exception:
            anchor_filt = ''
        skip_smooth = (
            is_hst_narrowband_filter(anchor_filt)
            or is_hst_uv_sparse_filter(anchor_filt)
            or _jhat_is_uv_sparse(anchor)
        )
        if not off.get('ok') and not skip_smooth:
            img_peak = _smoothed_sci_peak_sky(anchor)
            ref_peaks = _smoothed_sci_peaks_sky(abs_path, n_peaks=5)
            best_smooth_gaia = 1e9
            if img_peak is not None and ref_peaks:
                for ref_i, ref_peak in enumerate(ref_peaks):
                    cand = _sky_offset_between_peaks(img_peak, ref_peak)
                    cand_as = float(cand.get('abs_arcsec') or 0.0)
                    if cand_as > float(max_offset_arcsec):
                        continue
                    restore_pipeline_relative_wcs_with_common_shift(
                        live, dra_deg=0.0, ddec_deg=0.0
                    )
                    restore_pipeline_relative_wcs_with_common_shift(
                        live,
                        dra_deg=-float(cand['dra_deg']),
                        ddec_deg=-float(cand['ddec_deg']),
                    )
                    img_after = _smoothed_sci_peak_sky(
                        anchor, sci_ext=cand.get('sci_ext')
                    )
                    leftover = 1e9
                    if img_after is not None:
                        left = _sky_offset_between_peaks(img_after, ref_peak)
                        leftover = float(left.get('abs_arcsec') or 1e9)
                    if leftover > float(FRAME_L3_IMAGE_OFFSET_TOL_ARCSEC):
                        continue
                    # Full-frame xcorr vs hub -- leftover vs chosen peak alone
                    # accepts nucleus-on-star (sn2004g F658N peak[3]).
                    xc_chk = measure_hst_sky_offset_image_xcorr(
                        anchor,
                        abs_path,
                        max_offset_arcsec=float(max_offset_arcsec),
                        sci_ext=cand.get('sci_ext'),
                    )
                    xc_left = (
                        float(xc_chk['abs_arcsec'])
                        if xc_chk.get('ok')
                        and xc_chk.get('abs_arcsec') is not None
                        else 1e9
                    )
                    xc_inner = int(xc_chk.get('n_inner') or 0) if xc_chk.get('ok') else 0
                    if (
                        xc_left > float(FRAME_L3_IMAGE_OFFSET_TOL_ARCSEC)
                        or xc_inner < int(FRAME_IMAGE_XCORR_MIN_INNER)
                    ):
                        log.info(
                            'Catastrophic smooth peak[%d] rejected '
                            '(peak leftover=%.3f" but xcorr leftover='
                            '%.3f" n_inner=%d)',
                            ref_i,
                            leftover,
                            xc_left,
                            xc_inner,
                        )
                        continue
                    gaia_post = measure_hst_sky_offset_vs_gaia(
                        anchor,
                        max_offset_arcsec=float(max_offset_arcsec),
                        min_matches=max(int(min_peak), 8),
                    )
                    gaia_as = (
                        float(gaia_post['abs_arcsec'])
                        if gaia_post.get('ok')
                        and gaia_post.get('abs_arcsec') is not None
                        else 1e9
                    )
                    pipe_cap = (
                        max(float(gaia_pipe_as) + 1.0, 2.0)
                        if gaia_pipe_as is not None
                        else 2.0
                    )
                    if gaia_as > pipe_cap:
                        log.info(
                            'Catastrophic smooth peak[%d] rejected '
                            '(leftover=%.3f" but Gaia %.3f" > cap %.3f"; '
                            'pre-Gaia=%s)',
                            ref_i,
                            leftover,
                            gaia_as,
                            pipe_cap,
                            f'{gaia_pipe_as:.3f}"'
                            if gaia_pipe_as is not None
                            else 'n/a',
                        )
                        continue
                    if gaia_as < best_smooth_gaia or (
                        abs(gaia_as - best_smooth_gaia) < 0.05
                        and best_smooth is not None
                        and cand_as < float(best_smooth.get('abs_arcsec') or 1e9)
                    ):
                        best_smooth_gaia = gaia_as
                        best_smooth = dict(cand)
                        best_smooth['leftover_arcsec'] = leftover
                        best_smooth['xcorr_leftover_arcsec'] = xc_left
                        best_smooth['gaia_abs_arcsec'] = gaia_as
                        best_smooth['ref_peak_index'] = ref_i
                restore_pipeline_relative_wcs_with_common_shift(
                    live, dra_deg=0.0, ddec_deg=0.0
                )
            if best_smooth is not None:
                restore_pipeline_relative_wcs_with_common_shift(
                    live,
                    dra_deg=-float(best_smooth['dra_deg']),
                    ddec_deg=-float(best_smooth['ddec_deg']),
                )
                off = best_smooth
                already_applied = True
                report['method'] = 'smooth_peak'
                report['probe'] = {
                    'abs_arcsec': best_smooth.get('abs_arcsec'),
                    'dra_arcsec': best_smooth.get('dra_arcsec'),
                    'ddec_arcsec': best_smooth.get('ddec_arcsec'),
                    'sci_ext': best_smooth.get('sci_ext'),
                    'leftover_arcsec': best_smooth.get('leftover_arcsec'),
                    'xcorr_leftover_arcsec': best_smooth.get(
                        'xcorr_leftover_arcsec'
                    ),
                    'gaia_abs_arcsec': best_smooth.get('gaia_abs_arcsec'),
                    'ref_peak_index': best_smooth.get('ref_peak_index'),
                }
                log.info(
                    'Catastrophic smooth_peak accepted vs hub peak[%s] '
                    '(|Delta|=%.3f", peak_left=%.3f", xcorr_left=%.3f", '
                    'Gaia=%.3f")',
                    best_smooth.get('ref_peak_index'),
                    float(best_smooth.get('abs_arcsec') or 0.0),
                    float(best_smooth.get('leftover_arcsec') or 0.0),
                    float(best_smooth.get('xcorr_leftover_arcsec') or 0.0),
                    float(best_smooth.get('gaia_abs_arcsec') or 0.0),
                )
        elif not off.get('ok') and skip_smooth:
            log.info(
                'Catastrophic smooth_peak skipped for narrowband %s '
                '(%s); prefer xcorr/2dhist/Gaia',
                anchor_filt or 'NA',
                anchor.name,
            )

        # Pre-image residual: used to reject tautological near-zero 2dhist
        # when galaxy/xcorr already proved a tens-of-arcsec offset.
        pre_image_as = 0.0
        for src in (
            best_smooth,
            xc_pre if xc_pre.get('ok') else None,
            *(xcorr_cands[:1] if xcorr_cands else ()),
        ):
            if not src:
                continue
            try:
                pre_image_as = max(pre_image_as, float(src.get('abs_arcsec') or 0.0))
            except (TypeError, ValueError):
                pass
        if not off.get('ok'):
            off = measure_hst_sky_offset_2dhist(
                anchor,
                abs_path,
                max_offset_arcsec=float(max_offset_arcsec),
                bin_arcsec=0.15,
                nbright=800,
                min_peak=int(min_peak),
                exclude_zero_arcsec=0.5,
            )
            if off.get('ok'):
                hist_as = float(off.get('abs_arcsec') or 0.0)
                # sn2020mmz: after failed ~50" image recovery, 2dhist locked
                # at 0.24" (peak=101) and left UV still 54" off the hub.
                if pre_image_as > 5.0 and hist_as < 1.0:
                    log.info(
                        'Catastrophic 2dhist %.3f" ignored (pre-image '
                        '|Delta|=%.3f"); keeping search open for Gaia',
                        hist_as,
                        pre_image_as,
                    )
                    off = {'ok': False}
                else:
                    report['method'] = 'abs_ref_2dhist'
                    report['probe'] = {
                        'abs_arcsec': off.get('abs_arcsec'),
                        'peak_count': off.get('peak_count'),
                        'peak_mode': off.get('peak_mode'),
                    }
    if not off.get('ok'):
        off = measure_hst_sky_offset_vs_gaia(
            anchor,
            max_offset_arcsec=float(max_offset_arcsec),
            min_matches=max(int(min_peak), 12),
        )
        if off.get('ok'):
            report['method'] = str(off.get('method') or 'gaia_match')
            report['probe'] = {
                'abs_arcsec': off.get('abs_arcsec'),
                'n_match': off.get('n_match'),
                'peak_count': off.get('peak_count'),
                'peak_mode': off.get('peak_mode'),
            }
    if not off.get('ok'):
        report['error'] = 'no wide offset peak vs abs_ref or Gaia'
        log.warning(
            'Catastrophic recovery failed for %s: no 2dhist/Gaia peak '
            'inside %.1f"',
            anchor.name,
            float(max_offset_arcsec),
        )
        return report
    # A prelim L3 hub built from the same visit yields a tautological
    # 0" xcorr leftover while pipeline WCS is still arcseconds off Gaia
    # (ngc1350 WFPC2/F606W ~17"). Prefer the Gaia visit shift.
    if (
        report.get('method') in ('image_xcorr', 'smooth_peak')
        and float(off.get('abs_arcsec') or 0.0)
        <= float(FRAME_CATASTROPHIC_TOL_ARCSEC)
    ):
        gaia = measure_hst_sky_offset_vs_gaia(
            anchor,
            max_offset_arcsec=float(max_offset_arcsec),
            min_matches=max(int(min_peak), 12),
        )
        if gaia.get('ok') and float(gaia.get('abs_arcsec') or 0.0) > 1.0:
            restore_pipeline_relative_wcs_with_common_shift(
                live, dra_deg=0.0, ddec_deg=0.0
            )
            off = gaia
            already_applied = False
            report['method'] = 'gaia_after_self_lock'
            report['probe'] = {
                'abs_arcsec': gaia.get('abs_arcsec'),
                'n_match': gaia.get('n_match'),
                'peak_count': gaia.get('peak_count'),
                'peak_mode': gaia.get('peak_mode'),
            }
            log.info(
                'Self-hub image lock; applying Gaia visit shift %.3f" (%s)',
                float(gaia.get('abs_arcsec') or 0.0),
                anchor.name,
            )
    abs_as = float(off.get('abs_arcsec') or 0.0)
    report['abs_arcsec'] = abs_as
    report['dra_arcsec'] = float(off.get('dra_arcsec') or 0.0)
    report['ddec_arcsec'] = float(off.get('ddec_arcsec') or 0.0)
    if abs_as > float(max_offset_arcsec):
        report['error'] = 'offset exceeds recover cap'
        report['skipped_large'] = True
        return report
    peak = int(off.get('peak_count') or off.get('n_match') or 0)
    if report.get('method') not in ('image_xcorr', 'smooth_peak') and peak < int(
        min_peak
    ):
        report['error'] = 'weak recover peak'
        report['skipped_weak_peak'] = True
        return report
    if not already_applied:
        restore_pipeline_relative_wcs_with_common_shift(
            live,
            dra_deg=-float(off['dra_deg']),
            ddec_deg=-float(off['ddec_deg']),
        )
    report['applied'] = True
    log.info(
        'Catastrophic recovery %s (%s): applied opposite of dRA=%+.3f" '
        'dDec=%+.3f" (|Delta|=%.3f", peak=%s) on %d frame(s)',
        anchor.name,
        report.get('method'),
        off.get('dra_arcsec'),
        off.get('ddec_arcsec'),
        abs_as,
        peak,
        len(live),
    )
    ref_path = Path(refcat).expanduser().resolve() if refcat else None
    if ref_path is not None and ref_path.is_file():
        for path in live:
            # Gaia already removed the arcsecond offset; keep phot refine
            # inside 2" so a sparse NN lock cannot walk the visit again.
            refine_hst_narrowband_to_refcat(
                path,
                ref_path,
                stages=(
                    (2.0, 0.60),
                    (0.5, 0.35),
                    (0.25, 0.25),
                    (0.15, 0.20),
                ),
                min_matches=8,
            )
    report['ok'] = True
    return report


def _quality_is_catastrophic(
    quality: Mapping[str, Any] | None,
    *,
    peer_n_calibrators: int | None = None,
) -> bool:
    """True when stamp quality (catalog / Gaia 2dhist) is a wrong lock."""
    q = quality or {}
    # Soft-keeps that must not be re-litigated via peer/catalog gates.
    method = str(q.get('abs_method') or q.get('align_mode') or '').lower()
    if q.get('catastrophic') is False and (
        q.get('uv_sparse')
        or method
        in (
            'uv_gaia',
            'uv_pipeline',
            'visit_sibling',
            'abs_xcorr_polish',
            'hst_rel',
        )
    ):
        return False
    # Morphology (galaxy-peak / image-xcorr) does not clear or set
    # catastrophic -- rule 9 / catalog-only abs QA.
    if q.get('catastrophic') is True:
        return True
    disp = q.get('dispersion_mas')
    res_as = None if disp is None else float(disp) / 1000.0
    gaia_method = q.get('gaia_method')
    gaia_as = q.get('gaia_residual_arcsec')
    n_gaia = q.get('n_gaia')
    if not (gaia_method and '2dhist' in str(gaia_method).lower()):
        gaia_as = None
        n_gaia = None
    return is_catastrophic_alignment(
        res_as,
        q.get('n_calibrators'),
        peer_n_calibrators=peer_n_calibrators,
        gaia_residual_arcsec=gaia_as,
        n_gaia=n_gaia,
        gaia_method=gaia_method,
    )


def finalize_hst_jhat_dir_quality(
    jhat_dir: str | Path,
    results: list[dict],
    *,
    refcat: str | Path | None = None,
    abs_ref: str | Path | None = None,
) -> dict[str, Any]:
    """
    Post-harmonize abs polish + stamp quality headers + write frame_qa.

    Returns the aggregated ``frame_qa`` report.
    """
    from collections import defaultdict

    from st123.utils.helpers import get_filter, get_instrument

    out = Path(jhat_dir).expanduser().resolve()
    ref_phot = Path(refcat).expanduser().resolve() if refcat else find_hst_l3_refcat(out)
    hub = Path(abs_ref).expanduser().resolve() if abs_ref else find_hst_abs_ref_image(out)

    ok_paths: list[Path] = []
    for r in results:
        if r.get('status') == 'ok' and r.get('outpath'):
            p = Path(r['outpath'])
            if p.is_file():
                ok_paths.append(p.resolve())

    # Internal max |Delta| per instrument+filter group.
    groups: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for p in ok_paths:
        try:
            inst = get_instrument(p).split('_')[0].lower()
            filt = str(get_filter(p)).lower()
        except Exception:
            inst, filt = 'hst', 'unknown'
        groups[(inst, filt)].append(p)

    internal_by_path: dict[Path, float] = {}
    for (_inst, _filt), paths in groups.items():
        if len(paths) < 2:
            for p in paths:
                internal_by_path[p] = 0.0
            continue
        qa = validate_hst_group_internal_alignment(paths)
        max_as = float(qa.get('max_abs_arcsec') or 0.0)
        for p in paths:
            internal_by_path[p] = max_as

    # Optional catalog polish then stamp. Sparse UV never polishes onto optical L3.
    frame_rows: list[dict[str, Any]] = []
    if ref_phot is not None and ref_phot.is_file():
        for p in ok_paths:
            if _jhat_is_uv_sparse(p):
                log.info(
                    'Skipping abs residual polish for UV-sparse %s',
                    p.name,
                )
                continue
            polish_hst_jhat_abs_residual(p, ref_phot)

    for r in results:
        p = Path(r.get('outpath') or '')
        if r.get('status') != 'ok' or not p.is_file():
            frame_rows.append(
                {
                    'path': str(r.get('path') or p),
                    'filter': 'NA',
                    'status': str(r.get('status') or 'failed'),
                    # Use None (not 'NA') so build_frame_qa / peer medians
                    # never hit int('NA') -- issue #16 finalize crash.
                    'n_calibrators': None,
                    'dispersion_mas': None,
                    'internal_max_delta_mas': None,
                    'align_mode': 'FAILED',
                    'algnref': None,
                    'aligned_to': None,
                    'mission': 'hst',
                }
            )
            continue
        mode = str(r.get('align_mode') or 'JHAT')
        stamped = stamp_hst_jhat_quality(
            p,
            refcat=ref_phot,
            abs_ref=hub,
            align_mode=mode,
            internal_max_arcsec=internal_by_path.get(p.resolve()),
        )
        r['quality'] = stamped
        try:
            filt = str(get_filter(p)).lower()
        except Exception:
            filt = 'NA'
        frame_rows.append(
            {
                'path': p.name,
                'filter': filt,
                'status': 'ok',
                'n_calibrators': stamped.get('n_calibrators'),
                'dispersion_mas': stamped.get('dispersion_mas'),
                'internal_max_delta_mas': stamped.get('internal_max_delta_mas'),
                'align_mode': stamped.get('align_mode') or mode,
                'algnref': stamped.get('algnref'),
                'aligned_to': stamped.get('aligned_to'),
                'mission': 'hst',
                'image_peak_arcsec': stamped.get('image_peak_arcsec'),
                'image_residual_arcsec': stamped.get('image_residual_arcsec'),
                'image_xcorr': stamped.get('image_xcorr'),
            }
        )

    peer_n = median_healthy_n_calibrators(
        r.get('n_calibrators') if isinstance(r.get('n_calibrators'), int) else None
        for r in frame_rows
    )
    row_by_name = {str(r.get('path')): r for r in frame_rows}

    cat_by_visit: dict[str, list[Path]] = defaultdict(list)
    cat_results: list[dict] = []
    for r in results:
        if r.get('status') != 'ok':
            continue
        q = r.get('quality') or {}
        if not _quality_is_catastrophic(q, peer_n_calibrators=peer_n):
            continue
        outpath = Path(r.get('outpath') or '').expanduser().resolve()
        if not outpath.is_file():
            continue
        # UV Gaia / pipeline products: do not run optical image-lock recovery.
        if _jhat_is_uv_sparse(outpath) or q.get('uv_sparse'):
            log.info(
                'Skipping catastrophic optical recovery for UV-sparse %s',
                outpath.name,
            )
            continue
        cat_by_visit[_hst_visit_key(outpath)].append(outpath)
        cat_results.append(r)

    if cat_by_visit:
        log.warning(
            'Attempting catastrophic WCS recovery on %d visit group(s) '
            '(%d frame(s)); true offset may sit outside JHAT d2d_max',
            len(cat_by_visit),
            sum(len(v) for v in cat_by_visit.values()),
        )
        cat_resolved = {
            p.resolve() for group in cat_by_visit.values() for p in group
        }
        healthy_now = [p for p in ok_paths if p.resolve() not in cat_resolved]
        for visit, paths in cat_by_visit.items():
            recov = recover_catastrophic_hst_jhat(
                paths,
                abs_ref=hub,
                refcat=ref_phot,
                healthy=healthy_now,
            )
            log.info(
                'Catastrophic recovery visit=%s applied=%s method=%s '
                '|Delta|=%.3f" ok=%s',
                visit,
                recov.get('applied'),
                recov.get('method'),
                float(recov.get('abs_arcsec') or 0.0),
                recov.get('ok'),
            )
            if not recov.get('applied'):
                continue
            for r in cat_results:
                p = Path(r.get('outpath') or '').expanduser().resolve()
                if p not in paths:
                    continue
                stamped = stamp_hst_jhat_quality(
                    p,
                    refcat=ref_phot,
                    abs_ref=hub,
                    align_mode='VISIT_ABS',
                    internal_max_arcsec=internal_by_path.get(p.resolve()),
                )
                r['quality'] = stamped
                r['recover'] = recov
                row = row_by_name.get(p.name)
                if row is not None:
                    row['n_calibrators'] = stamped.get('n_calibrators')
                    row['dispersion_mas'] = stamped.get('dispersion_mas')
                    row['align_mode'] = 'VISIT_ABS'
                    row['image_peak_arcsec'] = stamped.get('image_peak_arcsec')
                    row['image_residual_arcsec'] = stamped.get(
                        'image_residual_arcsec'
                    )
                    row['image_xcorr'] = stamped.get('image_xcorr')
        peer_n = median_healthy_n_calibrators(
            r.get('n_calibrators')
            if isinstance(r.get('n_calibrators'), int)
            else None
            for r in frame_rows
        )

    # Abs-ref recovery can still leave WFPC2 / NB frames catastrophic when the
    # hub is a different instrument. Copy same-visit OK sibling WCS (#9-14).
    still_cat: list[Path] = []
    still_cat_results: list[dict] = []
    healthy_paths: list[Path] = []
    for r in results:
        if r.get('status') != 'ok':
            continue
        p = Path(r.get('outpath') or '').expanduser().resolve()
        if not p.is_file():
            continue
        q = r.get('quality') or {}
        if _quality_is_catastrophic(q, peer_n_calibrators=peer_n):
            still_cat.append(p)
            still_cat_results.append(r)
        else:
            healthy_paths.append(p)
    # Near-miss polish BEFORE sibling rewrite: dense abs-hub xcorr just
    # above the 200 mas gate (sn1999br WFPC2 after visit-abs recovery).
    # Applying the leftover CRVAL shift preserves the JHAT solution;
    # cross-visit sibling rewrite can undo a good near-miss lock.
    still_cat = []
    still_cat_results = []
    for r in results:
        if r.get('status') != 'ok':
            continue
        p = Path(r.get('outpath') or '').expanduser().resolve()
        if not p.is_file():
            continue
        q = r.get('quality') or {}
        if _jhat_is_uv_sparse(p) or q.get('uv_sparse'):
            continue
        if _quality_is_catastrophic(q, peer_n_calibrators=peer_n):
            still_cat.append(p)
            still_cat_results.append(r)
    if still_cat and hub is not None and Path(hub).is_file():
        polish = polish_catastrophic_hst_via_abs_xcorr(
            still_cat, abs_ref=hub
        )
        log.info(
            'Abs-xcorr catastrophic polish: recovered %d / %d',
            int(polish.get('n_recovered') or 0),
            len(still_cat),
        )
        polished_names = {
            Path(x['path']).name for x in (polish.get('recovered') or [])
        }
        for r in still_cat_results:
            p = Path(r.get('outpath') or '').expanduser().resolve()
            if p.name not in polished_names:
                continue
            stamped = stamp_hst_jhat_quality(
                p,
                refcat=ref_phot,
                abs_ref=hub,
                align_mode='VISIT_ABS',
                internal_max_arcsec=internal_by_path.get(p.resolve()),
            )
            stamped['catastrophic'] = False
            stamped['ok'] = True
            stamped['abs_method'] = 'abs_xcorr_polish'
            r['quality'] = stamped
            r['recover'] = polish
            r['align_mode'] = 'VISIT_ABS'
            row = row_by_name.get(p.name)
            if row is not None:
                row['n_calibrators'] = stamped.get('n_calibrators')
                row['dispersion_mas'] = stamped.get('dispersion_mas')
                row['align_mode'] = 'VISIT_ABS'
                row['image_peak_arcsec'] = stamped.get('image_peak_arcsec')
                row['image_residual_arcsec'] = stamped.get(
                    'image_residual_arcsec'
                )
                row['image_xcorr'] = stamped.get('image_xcorr')
                row['status'] = 'ok'
        peer_n = median_healthy_n_calibrators(
            r.get('n_calibrators')
            if isinstance(r.get('n_calibrators'), int)
            else None
            for r in frame_rows
        )

    still_cat = []
    still_cat_results = []
    healthy_paths = []
    for r in results:
        if r.get('status') != 'ok':
            continue
        p = Path(r.get('outpath') or '').expanduser().resolve()
        if not p.is_file():
            continue
        q = r.get('quality') or {}
        if _jhat_is_uv_sparse(p) or q.get('uv_sparse'):
            continue
        if _quality_is_catastrophic(q, peer_n_calibrators=peer_n):
            still_cat.append(p)
            still_cat_results.append(r)
        else:
            healthy_paths.append(p)
    if still_cat and healthy_paths:
        sib = recover_catastrophic_hst_via_visit_siblings(
            still_cat, healthy_paths
        )
        log.info(
            'Visit-sibling catastrophic salvage: recovered %d / %d',
            int(sib.get('n_recovered') or 0),
            len(still_cat),
        )
        recovered_names = {
            Path(x['path']).name for x in (sib.get('recovered') or [])
        }
        for r in still_cat_results:
            p = Path(r.get('outpath') or '').expanduser().resolve()
            if p.name not in recovered_names:
                continue
            stamped = stamp_hst_jhat_quality(
                p,
                refcat=ref_phot,
                abs_ref=hub,
                align_mode='HST_REL',
                internal_max_arcsec=internal_by_path.get(p.resolve()),
            )
            # Sibling lock is trusted even when abs-ref phot still looks sparse.
            stamped['catastrophic'] = False
            stamped['ok'] = True
            stamped['abs_method'] = 'visit_sibling'
            r['quality'] = stamped
            r['recover'] = sib
            r['align_mode'] = 'HST_REL'
            row = row_by_name.get(p.name)
            if row is not None:
                row['n_calibrators'] = stamped.get('n_calibrators')
                row['dispersion_mas'] = stamped.get('dispersion_mas')
                row['align_mode'] = 'HST_REL'
                row['image_peak_arcsec'] = stamped.get('image_peak_arcsec')
                row['image_residual_arcsec'] = stamped.get(
                    'image_residual_arcsec'
                )
                row['image_xcorr'] = stamped.get('image_xcorr')
                row['status'] = 'ok'
        peer_n = median_healthy_n_calibrators(
            r.get('n_calibrators')
            if isinstance(r.get('n_calibrators'), int)
            else None
            for r in frame_rows
        )

    # A frame can clear the 500 mas catalog gate and still sit tens of
    # arcsec from a same-visit JHAT solution (eso494-026 u6eai103m).
    outliers, shift_donors = frames_off_visit_sibling(results)
    if outliers and shift_donors:
        pulled = recover_catastrophic_hst_via_visit_siblings(
            outliers, shift_donors
        )
        log.info(
            'Visit-shift check: rewrote %d frame(s) that disagreed with '
            'a same-visit JHAT solution by more than %.1f"',
            int(pulled.get('n_recovered') or 0),
            float(FRAME_VISIT_SHIFT_AGREE_ARCSEC),
        )
        pulled_names = {
            Path(x['path']).name for x in (pulled.get('recovered') or [])
        }
        for r in results:
            p = Path(r.get('outpath') or '').expanduser()
            if not p.is_file() or p.name not in pulled_names:
                continue
            p = p.resolve()
            stamped = stamp_hst_jhat_quality(
                p,
                refcat=ref_phot,
                abs_ref=hub,
                align_mode='HST_REL',
                internal_max_arcsec=internal_by_path.get(p),
            )
            stamped['catastrophic'] = False
            stamped['ok'] = True
            stamped['abs_method'] = 'visit_sibling'
            r['quality'] = stamped
            r['recover'] = pulled
            r['align_mode'] = 'HST_REL'
            r['status'] = 'ok'
            row = row_by_name.get(p.name)
            if row is not None:
                row['n_calibrators'] = stamped.get('n_calibrators')
                row['dispersion_mas'] = stamped.get('dispersion_mas')
                row['align_mode'] = 'HST_REL'
                row['status'] = 'ok'
        peer_n = median_healthy_n_calibrators(
            r.get('n_calibrators')
            if isinstance(r.get('n_calibrators'), int)
            else None
            for r in frame_rows
        )

    for r in results:
        if r.get('status') != 'ok':
            continue
        q = r.get('quality') or {}
        if not _quality_is_catastrophic(q, peer_n_calibrators=peer_n):
            continue
        disp = q.get('dispersion_mas')
        n_cal = q.get('n_calibrators')
        gaia_as = q.get('gaia_residual_arcsec')
        q['ok'] = False
        q['catastrophic'] = True
        r['quality'] = q
        r['status'] = 'failed'
        r['error'] = (
            'catastrophic alignment residual: '
            f'{float(disp) if disp is not None else float("nan"):.1f} mas, '
            f'n_cal={n_cal if n_cal is not None else "NA"}'
            + (
                f', Gaia={1000.0 * float(gaia_as):.1f} mas'
                if gaia_as is not None
                else ''
            )
        )
        outpath = Path(r.get('outpath') or '')
        log.error('Rejecting %s: %s', outpath.name or r.get('path'), r['error'])
        if outpath.is_file():
            stamp_quality_headers(outpath, align_mode=str(q.get('align_mode') or 'JHAT'), catastrophic=True)
        row = row_by_name.get(outpath.name)
        if row is not None:
            row['status'] = 'failed'

    # Recovery can split a pair that agreed before the shift. Recompute
    # so the summary is the post-recovery separation, not the pre-shift one.
    fresh_groups: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for r in results:
        if r.get('status') != 'ok':
            continue
        p = Path(r.get('outpath') or '').expanduser()
        if not p.is_file():
            continue
        p = p.resolve()
        try:
            inst = get_instrument(p).split('_')[0].lower()
            filt = str(get_filter(p)).lower()
        except Exception:
            inst, filt = 'hst', 'unknown'
        fresh_groups[(inst, filt)].append(p)
    for paths in fresh_groups.values():
        if len(paths) < 2:
            max_as = 0.0
        else:
            try:
                fresh = validate_hst_group_internal_alignment(paths)
                max_as = float(fresh.get('max_abs_arcsec') or 0.0)
            except Exception:
                continue
        for p in paths:
            row = row_by_name.get(p.name)
            if row is not None:
                row['internal_max_delta_mas'] = max_as * 1000.0

    abs_vals = [
        float(r['dispersion_mas'])
        for r in frame_rows
        if isinstance(r.get('dispersion_mas'), (int, float))
    ]
    int_vals = [
        float(r['internal_max_delta_mas'])
        for r in frame_rows
        if isinstance(r.get('internal_max_delta_mas'), (int, float))
    ]
    n_cals = [
        int(r['n_calibrators'])
        for r in frame_rows
        if isinstance(r.get('n_calibrators'), int)
    ]
    qa = build_frame_qa(
        mission='hst',
        hub_id=hub.name if hub else None,
        align_mode='JHAT',
        abs_ref=str(hub) if hub else (str(ref_phot) if ref_phot else None),
        residual_mas=max(abs_vals) if abs_vals else None,
        n_calibrators=min(n_cals) if n_cals else None,
        abs_method='catalog_residual',
        max_delta_mas=max(int_vals) if int_vals else None,
        frames=frame_rows,
    )
    write_frame_qa(out, qa)
    write_alignment_summary_table(frame_rows, out / 'alignment_summary.txt')
    warn_if_frame_qa_soft(qa, log=log, context=out.name)
    return qa
