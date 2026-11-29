"""HST science-product datamodel (EXPFLAG / residual gates, header sanitize)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Sequence

from st123.datamodels.instrument import (
    InstrumentDataModel,
    PathLike,
    as_datamodel,
    log_rejected_frames,
    path_of,
)

logger = logging.getLogger(__name__)

# MAST / OPUS exposure quality. Blank / missing treated as good (legacy products).
GOOD_HST_EXPFLAGS = frozenset({None, '', 'NORMAL'})

# HST science product suffixes that carry EXPFLAG (and JHAT copies of them).
HST_SCIENCE_SUFFIXES = (
    '_flc.fits',
    '_flt.fits',
    '_c0m.fits',
    '_jhat.fits',
)

# AstroDrizzle / calwf3 sidecars that must never enter a science frame list.
HST_CALIBRATION_NAME_MARKERS = (
    'staticmask',
    '_sci_blt.fits',
    '_median.fits',
    '_crmask.fits',
    '_single_sci.fits',
    '_single_wht.fits',
)

# Catastrophic absolute residual ceiling (arcsec). ``ST123INT`` is a *group*
# pairwise stamp and must not be used to reject individual frames -- a single
# bad visit can pollute every frame's ST123INT (e.g. F160W after iejn02).
DEFAULT_MAX_ABS_ARCSEC = 0.50
# Prefer leaving internal gating off.
DEFAULT_MAX_INTERNAL_ARCSEC = None

# WFC3/IR flt quality gate (malformed MEFs / tiny EXPTIME poison DOLPHOT).
WFC3_IR_MIN_NEXTEND = 5
WFC3_IR_MIN_EXPTIME_SEC = 10.0
WFC3_IR_MIN_EXPTIME_FRAC = 0.05

# Slitless spectroscopy: skip for imaging-only align / mosaic / dolphot.
# Aperture tokens (GRISM1024, IR-GRISM512, UVIS-GRISM, PRISM, ...).
# Optical-element names for ACS G800L, WFC3/UVIS G280, WFC3/IR G102/G141.
HST_SPECTROSCOPIC_FILTERS = frozenset(
    {
        'G102',
        'G141',
        'G280',
        'G800L',
        'PRISM',
    }
)

__all__ = [
    'DEFAULT_MAX_ABS_ARCSEC',
    'DEFAULT_MAX_INTERNAL_ARCSEC',
    'GOOD_HST_EXPFLAGS',
    'HSTDataModel',
    'HST_SCIENCE_SUFFIXES',
    'HST_CALIBRATION_NAME_MARKERS',
    'HST_SPECTROSCOPIC_FILTERS',
    'WFC3_IR_MIN_EXPTIME_FRAC',
    'WFC3_IR_MIN_EXPTIME_SEC',
    'WFC3_IR_MIN_NEXTEND',
    'filter_good_hst_frames',
    'filter_hst_imaging_for_stage',
    'filter_non_imaging_hst_frames',
    'filter_unusable_wfc3_ir_frames',
    'hst_non_imaging_reason',
    'is_good_hst_alignment',
    'is_good_hst_expflag',
    'is_hst_imaging_frame',
    'is_hst_science_path',
    'is_hst_spectroscopic_aperture',
    'is_hst_spectroscopic_filter',
    'is_rejected_coadd',
    'is_usable_hst_coadd',
    'is_usable_wfc3_ir_flt',
    'log_rejected_hst_frames',
    'pick_best_hst_coadd',
    'prune_bad_hst_expflag',
    'rank_hst_coadd',
    'read_expflag',
    'hst_lookup_tables_resolvable',
    'restore_hst_identity_cards',
    'restore_hst_lookup_tables',
    'wfc3_ir_unusable_reason',
]

_LOOKUP_TABLE_NAMES = frozenset({'D2IMARR', 'WCSDVARR'})


# Cards DOLPHOT mask tools and drizzle need on the primary header after JHAT.
_HST_IDENTITY_CARDS = (
    'INSTRUME',
    'TELESCOP',
    'DETECTOR',
    'FILTER',
    'FILTNAM1',
    'PHOTMODE',
)
# Classic IPPPSSOOT roots: u=WFPC2, j=ACS, i=WFC3.
_IPPPSSOOT_INST = {
    'u': 'WFPC2',
    'j': 'ACS',
    'i': 'WFC3',
}
_IPPPSSOOT_RE = re.compile(r'^([uji])[a-z0-9]{8}', re.I)


def infer_hst_instrument_from_name(path: PathLike) -> str | None:
    """Guess ``ACS`` / ``WFC3`` / ``WFPC2`` from a filename when headers are empty."""
    name = Path(path).name.lower()
    if 'wfpc2' in name:
        return 'WFPC2'
    if 'acs' in name:
        return 'ACS'
    if 'wfc3' in name:
        return 'WFC3'
    match = _IPPPSSOOT_RE.match(name)
    if match:
        return _IPPPSSOOT_INST[match.group(1).lower()]
    return None


def is_rejected_coadd(path: PathLike) -> bool:
    """True when a mosaic product was sidelined as ``*.rejected.fits``."""
    return 'rejected' in Path(path).name.lower()


def is_usable_hst_coadd(path: PathLike) -> bool:
    """True for an on-disk HST/JWST coadd that photometry may use as img0."""
    p = Path(path)
    name = p.name.lower()
    if is_rejected_coadd(p) or not p.is_file():
        return False
    return name.endswith(('_drc.fits', '_drz.fits', '_i2d.fits'))


def rank_hst_coadd(path: PathLike) -> tuple[int, int, str]:
    """Sort key: WFC3 then ACS then WFPC2, then :attr:`HSTDataModel.BEST_REFERENCE_FILTERS`."""
    name = Path(path).name.lower()
    if 'wfc3' in name:
        inst_rank = 0
    elif 'acs' in name:
        inst_rank = 1
    elif 'wfpc2' in name:
        inst_rank = 2
    else:
        inst_rank = 3
    filt_rank = len(HSTDataModel.BEST_REFERENCE_FILTERS)
    for i, filt in enumerate(HSTDataModel.BEST_REFERENCE_FILTERS):
        if f'_{filt}_' in name:
            filt_rank = i
            break
    return (inst_rank, filt_rank, name)


def pick_best_hst_coadd(paths: Sequence[PathLike]) -> Path | None:
    """Return the preferred non-rejected coadd, or ``None`` when none are usable."""
    usable = [Path(p) for p in paths if is_usable_hst_coadd(p)]
    if not usable:
        return None
    return sorted(usable, key=rank_hst_coadd)[0]


def _identity_cards_from(path: PathLike) -> dict[str, object]:
    cards: dict[str, object] = {}
    try:
        with as_datamodel(path).open(memmap=True) as hdul:
            hdr = hdul[0].header
            for key in _HST_IDENTITY_CARDS:
                val = hdr.get(key)
                if val is not None and str(val).strip():
                    cards[key] = val
    except Exception:
        pass
    return cards


def restore_hst_identity_cards(
    path: PathLike,
    source: PathLike | None = None,
) -> dict[str, object]:
    """
    Copy missing ``INSTRUME`` / ``TELESCOP`` / ``DETECTOR`` (and filter) cards.

    JHAT / tweakreg products often drop the primary identity cards that
    ``wfpc2mask`` / ``wfc3mask`` / ``acsmask`` require. *source* is typically
    the calibrated raw that JHAT aligned. When cards are still missing,
    ``INSTRUME`` is inferred from the IPPPSSOOT / filename and ``TELESCOP``
    defaults to ``HST``.
    """
    dest = Path(path)
    src_cards = _identity_cards_from(source) if source is not None else {}
    inferred = infer_hst_instrument_from_name(source if source is not None else dest)
    if inferred is None:
        inferred = infer_hst_instrument_from_name(dest)
    applied: dict[str, object] = {}
    try:
        with as_datamodel(dest).open(mode='update', memmap=False) as hdul:
            hdr = hdul[0].header
            for key in _HST_IDENTITY_CARDS:
                if str(hdr.get(key) or '').strip():
                    continue
                if key in src_cards:
                    hdr[key] = src_cards[key]
                    applied[key] = src_cards[key]
            if not str(hdr.get('INSTRUME') or '').strip() and inferred:
                hdr['INSTRUME'] = inferred
                applied['INSTRUME'] = inferred
            if not str(hdr.get('TELESCOP') or '').strip():
                hdr['TELESCOP'] = 'HST'
                applied['TELESCOP'] = 'HST'
            if applied:
                hdul.flush()
    except Exception as exc:
        logger.warning('Could not restore HST identity cards on %s: %s', dest.name, exc)
        return {}
    if applied:
        logger.info('Restored HST identity cards on %s: %s', dest.name, applied)
    return applied


def _required_lookup_extvers(hdul) -> dict[str, set[int]]:
    """EXTVERs referenced by SCI ``D2IM*.EXTVER`` / ``DP*.EXTVER`` cards."""
    req: dict[str, set[int]] = {'D2IMARR': set(), 'WCSDVARR': set()}
    for hdu in hdul:
        if getattr(hdu, 'name', None) != 'SCI':
            continue
        hdr = hdu.header
        for key in hdr:
            if not key.endswith('.EXTVER'):
                continue
            try:
                ver = int(float(hdr[key]))
            except (TypeError, ValueError):
                continue
            if key.startswith('D2IM'):
                req['D2IMARR'].add(ver)
            elif key.startswith('DP'):
                req['WCSDVARR'].add(ver)
    return req


def _present_lookup_extvers(hdul) -> dict[str, set[int]]:
    """Integer EXTVERs present for ``D2IMARR`` / ``WCSDVARR`` (skip missing)."""
    out: dict[str, set[int]] = {'D2IMARR': set(), 'WCSDVARR': set()}
    for hdu in hdul:
        name = getattr(hdu, 'name', None)
        if name not in _LOOKUP_TABLE_NAMES:
            continue
        ver = hdu.header.get('EXTVER')
        if ver is None:
            continue
        try:
            out[name].add(int(float(ver)))
        except (TypeError, ValueError):
            continue
    return out


def hst_lookup_tables_resolvable(hdul) -> bool:
    """True when every SCI-referenced D2IM/WCSDVARR EXTVER exists on *hdul*."""
    present = _present_lookup_extvers(hdul)
    for name, vers in _required_lookup_extvers(hdul).items():
        if vers - present.get(name, set()):
            return False
    return True


def restore_hst_lookup_tables(
    path: PathLike,
    source: PathLike,
) -> int:
    """
    Restore ``D2IMARR`` / ``WCSDVARR`` HDUs from *source* when *path* is broken.

    Some JHAT writes collapse distortion lookup tables into a single EXTVER-less
    HDU while SCI headers still point at EXTVER 1..4. ``astropy.wcs.WCS(...,
    fobj=hdul)`` then raises ``KeyError: Extension ('D2IMARR', 3.0) not found``
    and visit harmonize fails. Copying the calibrated raw's lookup tables
    restores a resolvable MEF without changing SCI CRVAL/CD.
    """
    import numpy as np
    from astropy.io import fits

    dest = Path(path).expanduser().resolve()
    src = Path(source).expanduser().resolve()
    if not dest.is_file() or not src.is_file():
        return 0

    with as_datamodel(dest).open(memmap=True) as dest_hdul:
        if hst_lookup_tables_resolvable(dest_hdul):
            return 0
        needed = _required_lookup_extvers(dest_hdul)

    with as_datamodel(src).open(memmap=True) as src_hdul:
        snaps: list = []
        for hdu in src_hdul:
            name = getattr(hdu, 'name', None)
            if name not in _LOOKUP_TABLE_NAMES:
                continue
            snaps.append(
                fits.ImageHDU(
                    data=(
                        None
                        if hdu.data is None
                        else np.array(hdu.data, copy=True)
                    ),
                    header=hdu.header.copy(),
                    name=name,
                )
            )
        if not snaps:
            # Dest references tables but source has none -- cannot repair.
            if any(needed.values()):
                logger.warning(
                    'Cannot restore lookup tables for %s: source %s has none',
                    dest.name,
                    src.name,
                )
            return 0

    with as_datamodel(dest).open(mode='update', memmap=False, sanitize=False) as hdul:
        idxs = [
            i
            for i, hdu in enumerate(hdul)
            if getattr(hdu, 'name', None) in _LOOKUP_TABLE_NAMES
        ]
        for i in reversed(idxs):
            del hdul[i]
        for snap in snaps:
            hdul.append(snap.copy())
        hdul[0].header['ST123D2I'] = (
            True,
            'st123: restored D2IMARR/WCSDVARR from raw source',
        )
        hdul.flush()
        ok = hst_lookup_tables_resolvable(hdul)

    if ok:
        logger.info(
            'Restored %d lookup-table HDU(s) on %s from %s',
            len(snaps),
            dest.name,
            src.name,
        )
        return len(snaps)
    logger.warning(
        'Lookup-table restore on %s from %s still unresolved',
        dest.name,
        src.name,
    )
    return 0


def _float_keyword_arcsec(model: InstrumentDataModel, key: str) -> float | None:
    val = model.keyword(key)
    if val is None:
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    if out != out:
        return None
    return out


def read_expflag(image) -> str | None:
    """
    Return primary ``EXPFLAG`` as an uppercased string, or ``None`` if absent.

    Non-FITS / unreadable paths return ``None`` (treated as good when
    ``missing_ok`` is True).
    """
    raw = as_datamodel(image).keyword('EXPFLAG')
    if raw is None:
        return None
    text = str(raw).strip()
    return text.upper() if text else None


class HSTDataModel(InstrumentDataModel):
    """HST calibrated or JHAT product: ``EXPFLAG`` gates and WCS-card sanitize."""

    telescope = 'HST'
    science_suffixes = HST_SCIENCE_SUFFIXES
    L3_EXTENSION: str = 'drc'
    INSTRUMENTS: tuple[str, ...] = ('ACS', 'WFC3', 'WFPC2')
    DEFAULT_MAST_FILTERS: tuple[str, ...] | None = None
    BEST_REFERENCE_FILTERS: tuple[str, ...] = (
        'f625w',
        'f606w',
        'f555w',
        'f814w',
        'f350lp',
        'f110w',
        'f105w',
        'f336w',
    )
    MAST_PRODUCT_RULES: tuple[tuple[str, str], ...] = (
        ('c0m.fits', 'WFPC2'),
        ('c1m.fits', 'WFPC2'),
        ('c0m.fits', 'PC/WFC'),
        ('c1m.fits', 'PC/WFC'),
        ('flc.fits', 'ACS/WFC'),
        ('flt.fits', 'ACS/HRC'),
        ('flt.fits', 'ACS/SBC'),
        ('flc.fits', 'WFC3/UVIS'),
        ('flt.fits', 'WFC3/IR'),
    )
    CR_DQ_BIT: int = 4096
    # CALACS / calwf3 hot-pixel flag. Included in ACS/UVIS DRIZ_BITS so 1-2
    # frame stacks do not punch a hole at every hot pixel.
    HOT_DQ_BIT: int = 16
    # Drizzled coadd DQ (not CALACS input bits). SCI may be filled for
    # cosmetics; photometry should ignore any nonzero L3 DQ.
    L3_DQ_NO_DATA: int = 1
    L3_DQ_INPAINT: int = 2
    L3_DQ_UNRELIABLE: int = 4
    L3_INPAINT_MAX_PIX: int = 2048
    # Drizzle kernel spill: treat low-weight fringe as uncovered so SCI is
    # forced to constant sky (subarray / sparse footprints otherwise leave a
    # noisy band along the illuminated rows). Only fringe that touches true
    # uncovered exterior is absorbed -- never interior low-WHT science.
    L3_WEIGHT_FRINGE_FRAC: float = 0.05
    L3_EXTERIOR_GROW_PIX: int = 1
    # Post-drizzle 3x3 MAD hot-clip is OFF by default: on galaxy cores it
    # flags tens of thousands of real pixels, zeros WHT, and (with sky
    # force) paints sky speckles into the bright source.
    L3_HOT_CLIP: bool = False
    DRIZZLE_DEFAULTS: dict = {
        'final_pixfrac': 0.8,
        'driz_sep_pixfrac': 0.8,
        'combine_maskpt': 0.2,
        'combine_nsigma': '4 3',
        'driz_cr_snr': '3.5 3.0',
        'driz_cr_grow': 1,
        'driz_cr_scale': '1.2 0.7',
        'num_cores': 4,
    }
    DOLPHOT_BASE_PARAMS: dict[str, str] = {
        'FitSky': '2',
        'SigPSF': '5.0',
        'FlagMask': '7',
        'SecondPass': '5',
        'PSFPhotIt': '2',
        'ApCor': '1',
        'FSat': '0.999',
        'NoiseMult': '0.1',
        'RCombine': '1.5',
        'CombineChi': '0',
        'MaxIT': '25',
        'InterpPSFlib': '1',
        'SigFindMult': '0.85',
        'PSFPhot': '1',
        'Force1': '1',
        'SkySig': '2.25',
        'SkipSky': '1',
        'UseWCS': '2',
        'PSFres': '0',
        'PosStep': '0.25',
        'NIRCAMvega': '0',
        'Align': '0',
        'aligntol': '0',
        'Rotate': '0',
        'AlignStep': '1',
        'AlignIter': '2',
        'ACSuseCTE': '0',
        'WFC3useCTE': '0',
        'WFPC2useCTE': '1',
        'RCentroid': '2',
    }

    @classmethod
    def drizzle_bits(cls, kind: str) -> int:
        """AstroDrizzle ``final_bits`` / ``driz_sep_bits`` for an image kind."""
        from st123.datamodels.hst.acs import ACSDataModel
        from st123.datamodels.hst.wfc3_ir import WFC3IRDataModel
        from st123.datamodels.hst.wfc3_uvis import WFC3UVISDataModel
        from st123.datamodels.hst.wfpc2 import WFPC2DataModel

        table = {
            'acs': ACSDataModel.DRIZ_BITS,
            'wfc3': WFC3UVISDataModel.DRIZ_BITS,
            'wfc3_uvis': WFC3UVISDataModel.DRIZ_BITS,
            'wfc3_ir': WFC3IRDataModel.DRIZ_BITS,
            'wfpc2': WFPC2DataModel.DRIZ_BITS,
        }
        return int(table.get(str(kind or '').lower(), 0))

    @classmethod
    def crpars_for(cls, instrument: str) -> dict[str, float]:
        """astroscrappy CR parameters for ``acs`` / ``wfc3`` / ``wfpc2``."""
        from st123.datamodels.hst.acs import ACSDataModel
        from st123.datamodels.hst.wfc3_uvis import WFC3UVISDataModel
        from st123.datamodels.hst.wfpc2 import WFPC2DataModel

        key = instrument.split('_')[0].lower()
        table = {
            'acs': ACSDataModel.CRPARS,
            'wfc3': WFC3UVISDataModel.CRPARS,
            'wfpc2': WFPC2DataModel.CRPARS,
        }
        if key not in table:
            raise ValueError(
                f'No CRPARS for instrument={instrument!r}; '
                f'expected one of {sorted(table)}'
            )
        return dict(table[key])

    @classmethod
    def matches_science_filename(cls, path: PathLike) -> bool:
        """True when *path* looks like an HST science MEF (not DQ / drizzle cal)."""
        name = Path(path).name.lower()
        if name.endswith('c1m.fits') or name.endswith('.sky.fits'):
            return False
        if any(marker in name for marker in HST_CALIBRATION_NAME_MARKERS):
            return False
        return any(name.endswith(suf) for suf in HST_SCIENCE_SUFFIXES)

    def is_science_product(self) -> bool:
        return self.matches_science_filename(self.path)

    @property
    def image_kind(self) -> str:
        inst = (self.instrument or '').upper()
        phot = f' {self.photmode} '
        if inst == 'ACS' or self.photmode.startswith('ACS') or ',ACS' in self.photmode:
            return 'acs'
        if inst == 'WFPC2' or self.photmode.startswith('WFPC2') or 'WFPC2,' in self.photmode:
            return 'wfpc2'
        if inst == 'WFC3' or self.photmode.startswith('WFC3'):
            if self._looks_ir():
                return 'wfc3_ir'
            return 'wfc3'
        aper = self.aperture
        if aper.startswith('UVIS'):
            return 'wfc3'
        if aper.startswith('IR'):
            return 'wfc3_ir'
        if aper.startswith('WFC') or aper.startswith('HRC'):
            return 'acs'
        if ' ACS' in phot or phot.strip().startswith('ACS'):
            return 'acs'
        return ''

    def _looks_ir(self) -> bool:
        det = (self.detector or '').upper()
        aper = (self.aperture or '').upper()
        phot = (self.photmode or '').upper()
        if det == 'IR' or det.startswith('IR'):
            return True
        if aper.startswith('IR'):
            return True
        if 'WFC3' in phot and ' IR' in f' {phot}':
            return True
        return False

    def read_expflag(self) -> str | None:
        raw = self.keyword('EXPFLAG')
        if raw is None:
            return None
        text = str(raw).strip()
        return text.upper() if text else None

    def is_good_exposure(self, *, missing_ok: bool = True) -> bool:
        if not self.matches_science_filename(self.path):
            return True
        flag = self.read_expflag()
        if flag is None:
            return bool(missing_ok)
        return flag in GOOD_HST_EXPFLAGS

    def is_imaging(self) -> bool:
        """False for grism / prism apertures or spectroscopic optical elements."""
        if not self.matches_science_filename(self.path):
            return True
        return hst_non_imaging_reason(self.path) is None

    def is_good_alignment(
        self,
        *,
        max_internal_arcsec: float | None = DEFAULT_MAX_INTERNAL_ARCSEC,
        max_abs_arcsec: float | None = DEFAULT_MAX_ABS_ARCSEC,
        missing_ok: bool = True,
    ) -> bool:
        if not self.matches_science_filename(self.path):
            return True
        if max_internal_arcsec is not None:
            st_int = _float_keyword_arcsec(self, 'ST123INT')
            if st_int is None:
                if not missing_ok:
                    return False
            elif float(st_int) > float(max_internal_arcsec):
                return False
        if max_abs_arcsec is not None:
            disp = _float_keyword_arcsec(self, 'JWDISPM')
            if disp is None:
                if not missing_ok:
                    return False
            elif float(disp) > float(max_abs_arcsec):
                return False
        return True

    def reject_detail(self) -> str:
        extra = []
        flag = self.read_expflag()
        st_int = _float_keyword_arcsec(self, 'ST123INT')
        disp = _float_keyword_arcsec(self, 'JWDISPM')
        if flag is not None:
            extra.append(f'EXPFLAG={flag}')
        if st_int is not None:
            extra.append(f'ST123INT={st_int:.4f}"')
        if disp is not None:
            extra.append(f'JWDISPM={disp:.4f}"')
        return ', '.join(extra)


def is_hst_science_path(path: PathLike) -> bool:
    """True when *path* looks like an HST science MEF (not DQ-only ``c1m``)."""
    return HSTDataModel.matches_science_filename(path)


def is_good_hst_expflag(
    image,
    *,
    missing_ok: bool = True,
) -> bool:
    """
    True when *image* is acceptable under the EXPFLAG gate.

    Non-HST science products always return True. Missing ``EXPFLAG`` is
    accepted when *missing_ok* is True (default).
    """
    return as_datamodel(image).is_good_exposure(missing_ok=missing_ok)


def is_good_hst_alignment(
    image,
    *,
    max_internal_arcsec: float | None = DEFAULT_MAX_INTERNAL_ARCSEC,
    max_abs_arcsec: float | None = DEFAULT_MAX_ABS_ARCSEC,
    missing_ok: bool = True,
) -> bool:
    """True when stamped JHAT residuals are within optional ceilings."""
    return as_datamodel(image).is_good_alignment(
        max_internal_arcsec=max_internal_arcsec,
        max_abs_arcsec=max_abs_arcsec,
        missing_ok=missing_ok,
    )


def filter_good_hst_frames(
    paths: Sequence[PathLike],
    *,
    missing_ok: bool = True,
    require_expflag: bool = True,
    max_internal_arcsec: float | None = None,
    max_abs_arcsec: float | None = None,
) -> tuple[list[Path], list[Path]]:
    """
    Split *paths* into ``(kept, rejected)`` under EXPFLAG / optional residual gates.

    Non-HST filenames always stay in *kept*. Alignment ceilings default to off
    (``None``).
    """
    kept: list[Path] = []
    rejected: list[Path] = []
    for raw in paths:
        p = path_of(raw)
        model = as_datamodel(raw)
        if require_expflag and not model.is_good_exposure(missing_ok=missing_ok):
            rejected.append(p)
            continue
        if (
            max_internal_arcsec is not None or max_abs_arcsec is not None
        ) and not model.is_good_alignment(
            max_internal_arcsec=max_internal_arcsec,
            max_abs_arcsec=max_abs_arcsec,
            missing_ok=missing_ok,
        ):
            rejected.append(p)
            continue
        kept.append(p)
    return kept, rejected


def is_hst_spectroscopic_aperture(aperture: object) -> bool:
    """True when *aperture* names a grism / prism (any HST instrument)."""
    text = str(aperture or '').strip().upper()
    if not text:
        return False
    # Tokens: GRISM1024, IR-GRISM512, UVIS-GRISM, WFCENTER-PRISM, PRISM, ...
    for token in re.split(r'[^A-Z0-9]+', text):
        if not token:
            continue
        if token.startswith('GRISM') or token.startswith('PRISM'):
            return True
    return False


def is_hst_spectroscopic_filter(name: object) -> bool:
    """True for ACS/WFC3 slitless-spectroscopy optical elements."""
    text = str(name or '').strip().upper()
    if not text:
        return False
    if text in HST_SPECTROSCOPIC_FILTERS:
        return True
    # Defensive: G### / G###L style grism names not in the frozenset yet.
    if re.fullmatch(r'G\d{2,4}[A-Z]?', text):
        return True
    return False


def _hst_header_filter_tokens(hdr) -> list[str]:
    """Collect optical-element name tokens from a primary / SCI header."""
    out: list[str] = []
    for key in (
        'FILTER',
        'FILTER1',
        'FILTER2',
        'FILTNAM1',
        'FILTNAM2',
        'OPT_ELEM',
    ):
        raw = hdr.get(key)
        if raw is None:
            continue
        text = str(raw).strip().upper()
        if not text or text in {'CLEAR', 'CLEAR1', 'CLEAR2', 'NONE', 'N/A'}:
            continue
        # Numeric WFPC2 FILTER1 codes are not element names.
        try:
            float(text)
            continue
        except ValueError:
            pass
        out.append(text)
    phot = str(hdr.get('PHOTMODE') or '').upper()
    if phot:
        for match in re.finditer(r'\b(G\d{2,4}[A-Z]?|PRISM)\b', phot):
            out.append(match.group(1))
    return out


def hst_non_imaging_reason(path: PathLike) -> str | None:
    """
    Return a reason when *path* is slitless spectroscopy, else ``None``.

    Imaging-only stages skip:
    - any ``APERTURE`` containing a ``GRISM*`` / ``PRISM*`` token (including
      short direct companions taken through ``GRISM1024``), and
    - frames whose optical element is a grism / prism (``G102``, ``G141``,
      ``G280``, ``G800L``, ...), even on an imaging aperture.

    Non-HST science products always return ``None``.
    """
    p = path_of(path)
    if not is_hst_science_path(p):
        return None
    try:
        with as_datamodel(p).open(memmap=True, sanitize=False) as hdul:
            hdr0 = hdul[0].header
            aper = str(hdr0.get('APERTURE') or '').strip()
            if is_hst_spectroscopic_aperture(aper):
                return f'APERTURE={aper or "UNKNOWN"} (grism/prism)'
            obstype = str(hdr0.get('OBSTYPE') or '').strip().upper()
            if obstype in {'SPECTROSCOPIC', 'SPECTRUM', 'GRISM', 'PRISM'}:
                return f'OBSTYPE={obstype}'
            tokens = _hst_header_filter_tokens(hdr0)
            if 'SCI' in hdul:
                tokens.extend(_hst_header_filter_tokens(hdul['SCI'].header))
            for tok in tokens:
                if is_hst_spectroscopic_filter(tok):
                    return f'FILTER={tok} (spectroscopic)'
    except Exception as exc:
        # Unreadable products are not treated as spectroscopy here.
        logger.debug('hst_non_imaging_reason(%s): %s', p.name, exc)
        return None
    return None


def is_hst_imaging_frame(path: PathLike) -> bool:
    """True when *path* is acceptable imaging (or not an HST science product)."""
    return hst_non_imaging_reason(path) is None


def filter_non_imaging_hst_frames(
    paths: Sequence[PathLike],
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """
    Drop HST grism / prism frames from *paths*.

    Returns ``(kept, dropped)`` where *dropped* is ``(path, reason)`` pairs.
    Non-HST paths are always kept.
    """
    kept: list[Path] = []
    dropped: list[tuple[Path, str]] = []
    for raw in paths:
        p = path_of(raw)
        reason = hst_non_imaging_reason(p)
        if reason is None:
            kept.append(p)
        else:
            dropped.append((p, reason))
    return kept, dropped


def filter_hst_imaging_for_stage(
    paths: Sequence[PathLike],
    *,
    stage: str,
    require_expflag: bool = True,
    missing_ok: bool = True,
    max_internal_arcsec: float | None = None,
    max_abs_arcsec: float | None = None,
    apply_wfc3_ir: bool = True,
    log: bool = True,
) -> tuple[list[Path], list[dict]]:
    """
    Shared HST imaging ingest gate for download/link/align/mosaic/dolphot.

    Applies, in order:
    1. EXPFLAG / optional residual stamps
    2. grism / prism apertures and spectroscopic filters
    3. WFC3/IR MEF / EXPTIME usability (when *apply_wfc3_ir*)

    Returns ``(kept, dropped)`` where each *dropped* record has ``path``,
    ``reason``, and ``code`` (``REJECTED_EXPFLAG``, ``REJECTED_SPECTROSCOPY``,
    or ``REJECTED_WFC3_IR``). Non-HST paths are always kept.
    """
    kept, exp_rejected = filter_good_hst_frames(
        paths,
        require_expflag=require_expflag,
        missing_ok=missing_ok,
        max_internal_arcsec=max_internal_arcsec,
        max_abs_arcsec=max_abs_arcsec,
    )
    dropped: list[dict] = []
    for bad in exp_rejected:
        flag = read_expflag(bad) or 'UNKNOWN'
        dropped.append(
            {
                'path': path_of(bad),
                'reason': (
                    f'EXPFLAG={flag}; excluded from imaging stages'
                ),
                'code': 'REJECTED_EXPFLAG',
            }
        )
    if log and exp_rejected:
        log_rejected_hst_frames(exp_rejected, stage=stage)
        logger.warning(
            '%s: dropped %d bad-EXPFLAG HST frame(s); %d remain',
            stage,
            len(exp_rejected),
            len(kept),
        )

    kept, spec_dropped = filter_non_imaging_hst_frames(kept)
    for bad, reason in spec_dropped:
        dropped.append(
            {
                'path': path_of(bad),
                'reason': f'non-imaging HST: {reason}',
                'code': 'REJECTED_SPECTROSCOPY',
            }
        )
    if log and spec_dropped:
        logger.warning(
            '%s: dropped %d HST spectroscopy frame(s); %d remain',
            stage,
            len(spec_dropped),
            len(kept),
        )

    if apply_wfc3_ir:
        kept, ir_dropped = filter_unusable_wfc3_ir_frames(kept)
        for bad, reason in ir_dropped:
            dropped.append(
                {
                    'path': path_of(bad),
                    'reason': f'unusable WFC3/IR: {reason}',
                    'code': 'REJECTED_WFC3_IR',
                }
            )
        if log and ir_dropped:
            logger.warning(
                '%s: dropped %d unusable WFC3/IR frame(s); %d remain',
                stage,
                len(ir_dropped),
                len(kept),
            )
    return kept, dropped


def _looks_like_wfc3_ir_flt(path: Path) -> bool:
    """True for WFC3/IR science flt / jhat products (not UVIS flc)."""
    name = path.name.lower()
    if not (name.endswith('_flt.fits') or name.endswith('_jhat.fits')):
        return False
    if '_flc' in name:
        return False
    try:
        with as_datamodel(path).open(memmap=True) as hdul:
            hdr = hdul[0].header
            inst = str(hdr.get('INSTRUME') or '').upper()
            det = str(hdr.get('DETECTOR') or '').upper()
            if inst and 'WFC3' not in inst:
                return False
            if det == 'IR':
                return True
            if det and det != 'IR':
                return False
            # WFC3 with no DETECTOR: *_flt is the IR product convention.
            return name.endswith('_flt.fits')
    except Exception:
        # Fall back to name heuristic for unreadable stubs in unit tests.
        return name.endswith('_flt.fits') and 'uvis' not in name


def wfc3_ir_unusable_reason(
    path: PathLike,
    *,
    min_nextend: int = WFC3_IR_MIN_NEXTEND,
    min_exptime: float = WFC3_IR_MIN_EXPTIME_SEC,
    filter_median_exptime: float | None = None,
    min_exptime_frac: float = WFC3_IR_MIN_EXPTIME_FRAC,
) -> str | None:
    """
    Return a short reason when a WFC3/IR flt is unusable, else ``None``.

    Non-IR paths always return ``None`` (not filtered here).
    """
    p = path_of(path)
    if not _looks_like_wfc3_ir_flt(p):
        return None
    try:
        with as_datamodel(p).open(memmap=True) as hdul:
            hdr0 = hdul[0].header
            nextend = hdr0.get('NEXTEND')
            if nextend is not None and int(nextend) < int(min_nextend):
                return f'NEXTEND={nextend} < {min_nextend}'
            if nextend is None and len(hdul) < int(min_nextend):
                return f'n_ext={len(hdul)} < {min_nextend}'
            names = {
                str(hdu.name or '').upper()
                for hdu in hdul
                if getattr(hdu, 'name', None)
            }
            has_samp = any(n == 'SAMP' or n.startswith('SAMP') for n in names)
            has_time = any(n == 'TIME' or n.startswith('TIME') for n in names)
            has_sci = any(n == 'SCI' or n.startswith('SCI') for n in names)
            if not (has_samp and has_time and has_sci):
                missing = []
                if not has_samp:
                    missing.append('SAMP')
                if not has_time:
                    missing.append('TIME')
                if not has_sci:
                    missing.append('SCI')
                return 'missing extension(s): ' + ','.join(missing)
            exptime = hdr0.get('EXPTIME')
            if exptime is None:
                for hdu in hdul:
                    if str(getattr(hdu, 'name', '') or '').upper().startswith(
                        'SCI'
                    ):
                        exptime = hdu.header.get('EXPTIME')
                        if exptime is not None:
                            break
            if exptime is not None:
                et = float(exptime)
                floor = float(min_exptime)
                if filter_median_exptime is not None:
                    floor = max(
                        floor,
                        float(min_exptime_frac) * float(filter_median_exptime),
                    )
                if et < floor:
                    return f'EXPTIME={et:.3g}s < {floor:.3g}s'
    except Exception as exc:
        return f'unreadable: {exc}'
    return None


def is_usable_wfc3_ir_flt(path: PathLike, **kwargs) -> bool:
    """True when *path* is not a bad WFC3/IR flt (non-IR always True)."""
    return wfc3_ir_unusable_reason(path, **kwargs) is None


def filter_unusable_wfc3_ir_frames(
    paths: Sequence[PathLike],
    *,
    min_nextend: int = WFC3_IR_MIN_NEXTEND,
    min_exptime: float = WFC3_IR_MIN_EXPTIME_SEC,
    min_exptime_frac: float = WFC3_IR_MIN_EXPTIME_FRAC,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """
    Drop malformed / tiny-EXPTIME WFC3/IR flt frames from *paths*.

    Returns ``(kept, dropped)`` where *dropped* is ``(path, reason)`` pairs.
    Non-IR frames are always kept. Relative EXPTIME uses the median among
    IR candidates in *paths* (when at least two have readable EXPTIME).
    """
    resolved = [path_of(p) for p in paths]
    ir_paths = [p for p in resolved if _looks_like_wfc3_ir_flt(p)]
    median_exptime: float | None = None
    if len(ir_paths) >= 2:
        exps: list[float] = []
        for p in ir_paths:
            try:
                with as_datamodel(p).open(memmap=True) as hdul:
                    et = hdul[0].header.get('EXPTIME')
                    if et is not None and float(et) > 0:
                        exps.append(float(et))
            except Exception:
                continue
        if exps:
            exps.sort()
            median_exptime = float(exps[len(exps) // 2])
    kept: list[Path] = []
    dropped: list[tuple[Path, str]] = []
    for p in resolved:
        reason = wfc3_ir_unusable_reason(
            p,
            min_nextend=min_nextend,
            min_exptime=min_exptime,
            filter_median_exptime=median_exptime,
            min_exptime_frac=min_exptime_frac,
        )
        if reason is None:
            kept.append(p)
        else:
            dropped.append((p, reason))
            logger.warning(
                'Rejecting unusable WFC3/IR frame %s (%s)',
                p.name,
                reason,
            )
    return kept, dropped


def log_rejected_hst_frames(
    rejected: Sequence[PathLike],
    *,
    stage: str,
) -> None:
    """Log each rejected path with EXPFLAG / residual keywords when present."""
    log_rejected_frames(rejected, stage=stage)


def prune_bad_hst_expflag(
    root: PathLike,
    *,
    remove: bool = True,
    patterns: tuple[str, ...] = (
        '*_flc.fits',
        '*_flt.fits',
        '*_c0m.fits',
        '*_jhat.fits',
    ),
) -> list[str]:
    """
    Scan *root* for HST science products with bad ``EXPFLAG``.

    When *remove* is True, unlink matching files (and dangling symlinks).
    Returns the rejected path strings.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        return []
    rejected: list[str] = []
    seen: set[Path] = set()
    for pat in patterns:
        for path in root_path.rglob(pat):
            key = path.resolve() if path.exists() else path
            if key in seen:
                continue
            seen.add(key)
            if not is_hst_science_path(path):
                continue
            if is_good_hst_expflag(path, missing_ok=True):
                continue
            rejected.append(str(path))
            log_rejected_hst_frames([path], stage='prune')
            if remove:
                try:
                    path.unlink()
                except OSError as exc:
                    logger.warning('could not remove %s: %s', path, exc)
    return rejected
