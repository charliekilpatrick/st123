"""Overarching on-disk science-product datamodel.

:class:`InstrumentDataModel` is the common handle for a FITS path. Telescope
and instrument subclasses override only what differs (JWST array sanitize,
HST ``EXPFLAG``). Factory :func:`open_datamodel` returns the most specific
class that matches the file.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from astropy.io import fits
from astropy.time import Time

logger = logging.getLogger(__name__)

PathLike = str | Path

__all__ = [
    'DataModelLike',
    'InstrumentDataModel',
    'as_datamodel',
    'as_datamodels',
    'classify_image_kind',
    'filter_good_frames',
    'filter_paths_for_stage',
    'materialize_fits_wcs_keywords',
    'open_datamodel',
    'path_of',
]


def _obsgeo_lbh_from_xyz(xyz: Sequence[float]) -> tuple[float, float, float] | None:
    """
    Geodetic OBSGEO-L/B/H that wcslib/Astropy obsfix would write from XYZ.

    EarthLocation WGS84 lon/lat/height differs by a few meters, which still
    triggers ``FITSFixedWarning`` obsfix. Use a tiny dummy WCS so later
    ``WCS(header)`` sees a consistent 6-vector.
    """
    import warnings

    from astropy.wcs import FITSFixedWarning, WCS

    tmp = fits.Header(
        {
            'NAXIS': 2,
            'NAXIS1': 2,
            'NAXIS2': 2,
            'CRPIX1': 1.0,
            'CRPIX2': 1.0,
            'CRVAL1': 0.0,
            'CRVAL2': 0.0,
            'CDELT1': 1.0,
            'CDELT2': 1.0,
            'CTYPE1': 'RA---TAN',
            'CTYPE2': 'DEC--TAN',
            'CUNIT1': 'deg',
            'CUNIT2': 'deg',
            'OBSGEO-X': float(xyz[0]),
            'OBSGEO-Y': float(xyz[1]),
            'OBSGEO-Z': float(xyz[2]),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FITSFixedWarning)
        wcs_obj = WCS(tmp, relax=True, naxis=2)
    og = getattr(getattr(wcs_obj, 'wcs', None), 'obsgeo', None)
    if og is None or len(og) < 6:
        return None
    lon, lat, alt = float(og[3]), float(og[4]), float(og[5])
    if not all(np.isfinite(v) for v in (lon, lat, alt)):
        return None
    return lon, lat, alt


def materialize_fits_wcs_keywords(header: fits.Header) -> dict[str, Any]:
    """
    Write derived DATE-* / OBSGEO-L/B/H cards that Astropy otherwise invents.

    JWST SCI headers often store ``MJD-*`` and ``OBSGEO-[XYZ]``. Opening a WCS
    then emits ``FITSFixedWarning`` ``datfix`` / ``obsfix`` on every read.
    Materializing the derived keywords once with wcslib-consistent L/B/H
    silences those warnings without changing the sky WCS.

    Returns a small report of cards written.
    """
    written: dict[str, Any] = {'date': [], 'obsgeo': []}

    for mjd_key, date_key in (
        ('MJD-BEG', 'DATE-BEG'),
        ('MJD-AVG', 'DATE-AVG'),
        ('MJD-END', 'DATE-END'),
    ):
        if mjd_key not in header:
            continue
        if date_key in header and header.get(date_key):
            continue
        try:
            mjd = float(header[mjd_key])
            if not np.isfinite(mjd):
                continue
            header[date_key] = (
                Time(mjd, format='mjd', scale='utc').isot,
                f'converted from {mjd_key} by st123',
            )
            written['date'].append(date_key)
        except Exception:
            continue

    if all(k in header for k in ('OBSGEO-X', 'OBSGEO-Y', 'OBSGEO-Z')):
        try:
            xyz = [
                float(header['OBSGEO-X']),
                float(header['OBSGEO-Y']),
                float(header['OBSGEO-Z']),
            ]
            if all(np.isfinite(v) for v in xyz) and any(v != 0.0 for v in xyz):
                lbh = _obsgeo_lbh_from_xyz(xyz)
                if lbh is not None:
                    lon, lat, alt = lbh
                    current = []
                    for key in ('OBSGEO-L', 'OBSGEO-B', 'OBSGEO-H'):
                        if key not in header or header.get(key) is None:
                            current.append(None)
                        else:
                            current.append(float(header[key]))
                    # Replace missing cards or WGS84 values that still obsfix.
                    mismatch = (
                        any(v is None for v in current)
                        or abs(current[0] - lon) > 1.0e-8
                        or abs(current[1] - lat) > 1.0e-8
                        or abs(current[2] - alt) > 0.05
                    )
                    if mismatch:
                        header['OBSGEO-L'] = (
                            lon,
                            '[deg] lon from OBSGEO-XYZ (st123)',
                        )
                        header['OBSGEO-B'] = (
                            lat,
                            '[deg] lat from OBSGEO-XYZ (st123)',
                        )
                        header['OBSGEO-H'] = (
                            alt,
                            '[m] height from OBSGEO-XYZ (st123)',
                        )
                        written['obsgeo'] = ['OBSGEO-L', 'OBSGEO-B', 'OBSGEO-H']
        except Exception:
            pass

    return written


def _filename_chip(path: PathLike) -> str | None:
    """Detector token from a JWST / Roman-style filename (``nrcb1``, ``wfi06``)."""
    tokens = Path(path).name.split('_')
    for token in tokens:
        if 'nrc' in token.lower():
            return token
    for token in tokens:
        low = token.lower()
        if low.startswith('wfi') and len(low) >= 5 and low[3:5].isdigit():
            return token
    for token in tokens:
        if 'mirimage' in token.lower():
            return token
    return None


@dataclass(frozen=True)
class FileIdentity:
    """Header / filename cues used to pick a datamodel class."""

    telescope: str = ''
    instrument: str = ''
    detector: str = ''
    aperture: str = ''
    photmode: str = ''


def read_file_identity(path: PathLike) -> FileIdentity:
    """Read telescope / instrument / detector cues without constructing a model."""
    p = Path(path)
    telescope = ''
    instrument = ''
    detector = ''
    aperture = ''
    photmode = ''
    if p.is_file():
        try:
            with fits.open(p, memmap=True) as hdul:
                for hdu in hdul:
                    hdr = hdu.header
                    if not telescope:
                        telescope = str(hdr.get('TELESCOP') or '').strip().upper()
                    if not instrument:
                        inst = hdr.get('INSTRUME') or hdr.get('INSTRUMENT')
                        if inst is not None and str(inst).strip():
                            instrument = str(inst).strip().upper()
                    if not detector:
                        det = hdr.get('DETECTOR')
                        if det is not None and str(det).strip():
                            detector = str(det).strip().upper()
                    if not photmode:
                        photmode = str(hdr.get('PHOTMODE') or '').strip().upper()
                if hdul:
                    aperture = str(hdul[0].header.get('APERTURE') or '').strip().upper()
                    if not photmode:
                        photmode = str(
                            hdul[0].header.get('PHOTMODE') or ''
                        ).strip().upper()
                if not instrument and photmode:
                    token = photmode.replace(',', ' ').split()[0]
                    if token:
                        instrument = token.upper()
                if not instrument:
                    if aperture.startswith('UVIS') or aperture.startswith('IR'):
                        instrument = 'WFC3'
                    elif aperture.startswith('WFC') or aperture.startswith('HRC'):
                        instrument = 'ACS'
        except Exception:
            pass
    if not telescope or not instrument:
        name = p.name.lower()
        if name.endswith('.asdf') or '_wfi' in name or name.startswith('r00'):
            telescope = telescope or 'ROMAN'
            instrument = instrument or 'WFI'
        elif 'euclid' in name or '_vis_' in name or 'nisp' in name or 'nir_' in name:
            telescope = telescope or 'EUCLID'
            if 'nisp' in name or 'nir_' in name:
                instrument = instrument or 'NISP'
            elif '_vis' in name or 'vis_' in name:
                instrument = instrument or 'VIS'
    return FileIdentity(
        telescope=telescope,
        instrument=instrument,
        detector=detector,
        aperture=aperture,
        photmode=photmode,
    )


def _select_class(path: PathLike, ident: FileIdentity) -> type[InstrumentDataModel]:
    """Return the most specific datamodel class for *ident* / filename."""
    from st123.datamodels.euclid.nir import EuclidNIRDataModel
    from st123.datamodels.euclid.vis import EuclidVISDataModel
    from st123.datamodels.hst.acs_hrc import ACSHRCDataModel
    from st123.datamodels.hst.acs_wfc import ACSWFCDataModel
    from st123.datamodels.hst.hst import HSTDataModel
    from st123.datamodels.hst.wfc3_ir import WFC3IRDataModel
    from st123.datamodels.hst.wfc3_uvis import WFC3UVISDataModel
    from st123.datamodels.hst.wfpc2 import WFPC2DataModel
    from st123.datamodels.jwst.jwst import JWSTDataModel
    from st123.datamodels.jwst.miri import MIRIDataModel
    from st123.datamodels.jwst.nircam import NIRCamDataModel
    from st123.datamodels.roman.wfi import RomanWFIDataModel

    name = Path(path).name.lower()
    inst = ident.instrument
    tele = ident.telescope
    det = ident.detector
    aper = ident.aperture
    phot = ident.photmode

    chip = _filename_chip(path)
    chip_l = chip.lower() if chip else ''

    if RomanWFIDataModel.matches(inst) or RomanWFIDataModel.matches(tele) or RomanWFIDataModel.matches(path):
        return RomanWFIDataModel
    if tele in ('ROMAN', 'RST') or '_wfi' in name:
        return RomanWFIDataModel
    if name.endswith('.asdf') and (name.startswith('r') or 'wfi' in name):
        return RomanWFIDataModel

    # Prefer explicit TELESCOP/INSTRUME before filename heuristics so HST
    # paths under dirs named ``*visit*`` are not claimed by Euclid VIS.
    if tele == 'EUCLID' or EuclidVISDataModel.matches(inst) or EuclidNIRDataModel.matches(inst):
        if 'NISP' in inst or 'NIR' in inst or EuclidNIRDataModel.matches(inst):
            return EuclidNIRDataModel
        return EuclidVISDataModel
    if tele not in ('HST', 'JWST', 'ROMAN', 'RST') and (
        EuclidVISDataModel.matches(path) or EuclidNIRDataModel.matches(path)
    ):
        if EuclidNIRDataModel.matches(path):
            return EuclidNIRDataModel
        return EuclidVISDataModel

    if inst == 'NIRCAM' or 'nrc' in chip_l:
        return NIRCamDataModel
    if inst == 'MIRI' or 'mir' in chip_l or 'mirimage' in name or '/miri/' in str(path).lower():
        return MIRIDataModel
    if inst in ('NIRISS', 'NIRSPEC'):
        return JWSTDataModel

    if inst == 'WFPC2' or name.endswith(('c0m.fits', 'c1m.fits')):
        return WFPC2DataModel
    if inst == 'ACS':
        if (
            det == 'HRC'
            or det.startswith('HRC')
            or aper.startswith('HRC')
            or 'HRC' in phot
        ):
            return ACSHRCDataModel
        if det == 'SBC' or aper.startswith('SBC') or 'SBC' in phot:
            return HSTDataModel
        if (
            det.startswith('WFC')
            or aper.startswith('WFC')
            or 'ACS/WFC' in phot
            or name.endswith('_flc.fits')
        ):
            return ACSWFCDataModel
        if name.endswith('_flt.fits'):
            return ACSHRCDataModel
        return HSTDataModel
    if inst == 'WFC3':
        if WFC3IRDataModel.identity_is_ir(ident, name):
            return WFC3IRDataModel
        return WFC3UVISDataModel
    if inst not in ('ACS', 'WFPC2', 'NIRCAM', 'MIRI') and WFC3IRDataModel.identity_is_ir(
        ident, name
    ):
        return WFC3IRDataModel

    if tele == 'JWST':
        return JWSTDataModel
    if tele == 'HST' or name.endswith(('_flc.fits', '_flt.fits', '_c0m.fits', '_jhat.fits')):
        return HSTDataModel
    return InstrumentDataModel


# Forced L3 coadd: coadd_{group}_{ref}_{instrument}_{filter}_{extension}.fits
# Optional visit token: coadd_{group}_{ref}_{instrument}_{filter}_{visit}_{extension}.fits
_L3_COADD_RE = re.compile(
    r'^coadd_(?P<group>[^_]+)_(?P<ref>[^_]+)_(?P<instrument>[^_]+)_'
    r'(?P<filter>[a-z0-9]+)(?:_(?P<visit>[^_]+))?_'
    r'(?P<extension>i2d|drc|drz)\.fits$',
    re.IGNORECASE,
)
_L3_COADD_LEGACY_JWST_RE = re.compile(
    r'^coadd_(?P<group>[^_]+)_(?P<ref>[^_]+)_(?P<filter>[a-z0-9]+)_i2d\.fits$',
    re.IGNORECASE,
)


def open_datamodel(path: PathLike) -> InstrumentDataModel:
    """Construct the most specific datamodel for *path*."""
    ident = read_file_identity(path)
    cls = _select_class(path, ident)
    return cls.from_path(path, identity=ident)


def as_datamodel(image: InstrumentDataModel | PathLike) -> InstrumentDataModel:
    """Return *image* if it is already a datamodel, otherwise :func:`open_datamodel`."""
    if isinstance(image, InstrumentDataModel):
        return image
    return open_datamodel(image)


def as_datamodels(
    images: Iterable[InstrumentDataModel | PathLike],
) -> list[InstrumentDataModel]:
    """Coerce each entry of *images* with :func:`as_datamodel`."""
    return [as_datamodel(image) for image in images]


def path_of(image: InstrumentDataModel | PathLike) -> Path:
    """On-disk science path for a datamodel or path-like value."""
    if isinstance(image, InstrumentDataModel):
        return Path(image.path)
    return Path(image)


def classify_image_kind(image: InstrumentDataModel | PathLike) -> str:
    """
    Classify a FITS frame for per-image DOLPHOT parameters.

    Filename chip tokens (``nrcb1``, ``nrcblong``, ``mirimage``) win over
    headers, matching historic DOLPHOT prep behavior.

    Returns
    -------
    str
        One of ``'short'`` / ``'long'`` (NIRCam), ``'miri'``, ``'acs'``,
        ``'wfc3'``, ``'wfc3_ir'``, ``'wfpc2'``, ``'vis'``, ``'nisp'``, or
        ``'wfi'``.

    Raises
    ------
    ValueError
        If the frame cannot be classified from the filename or FITS headers.
    """
    path = path_of(image)
    name = path.name.lower()
    chip = _filename_chip(path)
    if chip:
        chip_l = chip.lower()
        if 'mir' in chip_l:
            return 'miri'
        if chip_l.startswith('wfi'):
            return 'wfi'
        if 'long' in chip_l:
            return 'long'
        if 'nrc' in chip_l:
            return 'short'
    if 'mirimage' in name or '/miri/' in str(path).lower():
        return 'miri'
    if '_wfi' in name or (
        name.endswith('.asdf') and (name.startswith('r') or 'wfi' in name)
    ):
        return 'wfi'
    if 'nisp' in name:
        return 'nisp'
    if '_vis_' in name or '/vis/' in str(path).lower():
        return 'vis'
    model = image if isinstance(image, InstrumentDataModel) else open_datamodel(path)
    kind = model.image_kind
    if kind:
        return kind
    raise ValueError(f'Cannot classify DOLPHOT image kind for {path}')


def _is_readout_science_hdu(hdu) -> bool:
    """True for a science image chip, not ERR/DQ/RMS or a Euclid ``*.DQ``."""
    name = str(getattr(hdu, 'name', '') or '').upper()
    if not (name == 'SCI' or name.endswith('.SCI') or name.endswith('_SCI')):
        return False
    data = getattr(hdu, 'data', None)
    if data is not None and getattr(data, 'ndim', 0) >= 2:
        shape = data.shape[-2:]
        return int(shape[0]) > 1 and int(shape[1]) > 1
    header = getattr(hdu, 'header', None)
    if header is None:
        return False
    try:
        naxis = int(header.get('NAXIS') or 0)
        n1 = int(header.get('NAXIS1') or 0)
        n2 = int(header.get('NAXIS2') or 0)
    except (TypeError, ValueError):
        return False
    return naxis >= 2 and n1 > 1 and n2 > 1


def _chip_wcs_polygon(hdu, hdul):
    """Celestial footprint of one readout, or None when the WCS is not sky."""
    import warnings

    from astropy.wcs import FITSFixedWarning, WCS
    from shapely.geometry import Polygon

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FITSFixedWarning)
            try:
                wcs = WCS(hdu.header, fobj=hdul, naxis=2, relax=True)
            except Exception:
                wcs = WCS(hdu.header, naxis=2, relax=True)
    except Exception:
        return None
    if not bool(getattr(wcs, 'has_celestial', False)):
        return None
    try:
        corners = np.asarray(wcs.calc_footprint(center=False), dtype=float)
    except Exception:
        return None
    if corners.shape[0] < 3 or not np.all(np.isfinite(corners)):
        return None
    try:
        polygon = Polygon(corners)
    except Exception:
        return None
    if polygon.is_empty or float(polygon.area) <= 0.0:
        return None
    return polygon


class InstrumentDataModel:
    """
    Path-centric science FITS handle.

    Mosaic, align, and dolphot-prep work on files. Vendor JWST/HST datamodels
    remain available when a step needs them. :meth:`sanitize` enforces the
    st123 array/header contract in place.
    """

    telescope: str = ''
    instrument: str = ''
    detector: str = ''
    # Header-style filter names (uppercase). Subclasses list their bandpasses.
    FILTERS: tuple[str, ...] = ()
    FILTER_HEADER_KEYS: tuple[str, ...] = ('FILTER',)
    # Preferred filter-name suffixes when picking a reference image.
    BEST_FILTER_TYPES: tuple[str, ...] = ('lp', 'w', 'x', 'm', 'n')
    DOLPHOT_BASE_PARAMS: dict[str, str] = {}
    DOLPHOT_IMAGE_PARAMS: dict[str, str] = {}
    CALCSKY_PARAMS: dict[str, float] = {}
    # Pivot / center wavelength (microns) keyed by uppercase FILTER name.
    FILTER_WAVELENGTH_UM: dict[str, float] = {}
    # Forced L3 product name:
    #   coadd_{group}_{ref}_{instrument}_{filter}_{extension}.fits
    L3_COADD_TEMPLATE: str = (
        'coadd_{group}_{ref}_{instrument}_{filter}_{extension}.fits'
    )
    L3_EXTENSION: str = 'i2d'
    # Default on-disk L2/L3 image compression (CompImageHDU / cfitsio).
    # All image HDUs use Rice. Lossless float GZIP preserves exterior sky but
    # SAOImageDS9 / Fitsy++ hangs on large multi-tile GZIP float CompImageHDUs
    # (illegal bytepix dialog). Quantized Rice is ds9-safe; uncovered SCI must
    # be exact zeros before compress so exterior stays a single constant
    # (non-zero sky pedestals get re-leveled into the sparse-footprint band).
    # Validated by tests/test_ds9_fits.py.
    L2_COMPRESS: bool = True
    L3_COMPRESS: bool = True
    L3_COMPRESSION_TYPE: str = 'RICE_1'
    L3_QUANTIZE_LEVEL: float = 16.0
    L3_SCI_COMPRESSION_TYPE: str = 'RICE_1'
    L3_SCI_QUANTIZE_LEVEL: float = 16.0
    L3_TILE_SHAPE: tuple[int, int] = (256, 256)

    def __init__(
        self,
        path: PathLike,
        *,
        telescope: str = '',
        instrument: str = '',
        detector: str = '',
        aperture: str = '',
        photmode: str = '',
    ) -> None:
        self.path = Path(path)
        self.telescope = (telescope or type(self).telescope).upper()
        self.instrument = (instrument or type(self).instrument).upper()
        self.detector = (detector or type(self).detector).upper()
        self.aperture = (aperture or '').upper()
        self.photmode = (photmode or '').upper()
        self._sanitized = False

    @classmethod
    def all_filters(cls) -> frozenset[str]:
        """Uppercase filter names on this class and every loaded subclass."""
        names = set(cls.FILTERS)
        for sub in cls.__subclasses__():
            names |= sub.all_filters()
        return frozenset(names)

    @staticmethod
    def _strip_compimage_header_cards(hdr: fits.Header) -> fits.Header:
        """Drop Z*/tile compression cards so a plain ImageHDU stays valid."""
        out = hdr.copy()
        drop_exact = {
            'ZIMAGE', 'ZCMPTYPE', 'ZBITPIX', 'ZNAXIS', 'ZTILE1', 'ZTILE2',
            'ZTILE3', 'ZQUANTIZ', 'ZDITHER0', 'ZSIMPLE', 'ZEXTEND', 'ZBLOCKED',
            'ZTENSION', 'ZPCOUNT', 'ZGCOUNT', 'ZNAME', 'ZVERS',
        }
        for key in list(out.keys()):
            ku = str(key).upper()
            if ku in drop_exact or ku.startswith('ZNAXIS') or ku.startswith('ZTILE'):
                try:
                    del out[key]
                except KeyError:
                    pass
        return out

    @classmethod
    def compress_image_hdu(
        cls,
        hdu: fits.ImageHDU | fits.PrimaryHDU | fits.CompImageHDU,
        *,
        compression_type: str | None = None,
        quantize_level: float | None = None,
        tile_shape: tuple[int, int] | None = None,
    ) -> fits.CompImageHDU | fits.ImageHDU:
        """
        Wrap a 2-D image HDU as :class:`~astropy.io.fits.CompImageHDU`.

        Tables / empty primaries are not valid inputs.

        SCI defaults to :attr:`L3_SCI_COMPRESSION_TYPE` (Rice). When that is
        ``NONE`` / ``PLAIN`` / empty, SCI is returned as a plain
        :class:`~astropy.io.fits.ImageHDU`. Large lossless float GZIP
        CompImageHDUs hang SAOImageDS9 / Fitsy++; keep SCI on Rice and zero
        uncovered pixels before compress (see :meth:`zero_uncovered_sci_for_compress`).
        """
        # Expand already-compressed HDUs so force-recompress can change
        # codec / quantize / tile settings (CompImageHDU would otherwise be
        # returned unchanged and keep the old on-disk encoding).
        if isinstance(hdu, fits.CompImageHDU):
            name0 = str(getattr(hdu, 'name', '') or '').strip() or 'SCI'
            hdu = fits.ImageHDU(
                data=np.asarray(hdu.data),
                header=cls._strip_compimage_header_cards(hdu.header),
                name=name0,
            )
        data = hdu.data
        if data is None or getattr(data, 'ndim', 0) < 2:
            raise ValueError('compress_image_hdu requires a 2-D image array')
        name = str(getattr(hdu, 'name', '') or '').strip() or None
        is_sci = (name or '').upper() == 'SCI'
        if compression_type is None:
            ctype = (
                str(cls.L3_SCI_COMPRESSION_TYPE)
                if is_sci
                else str(cls.L3_COMPRESSION_TYPE)
            )
        else:
            ctype = str(compression_type)
        ctype_u = ctype.strip().upper()
        if ctype_u in {'', 'NONE', 'PLAIN', 'UNCOMPRESSED', 'IMAGE'}:
            name0 = name or 'SCI'
            return fits.ImageHDU(
                data=np.asarray(data),
                header=cls._strip_compimage_header_cards(hdu.header),
                name=name0,
            )
        if quantize_level is None:
            qlevel = (
                float(cls.L3_SCI_QUANTIZE_LEVEL)
                if is_sci
                else float(cls.L3_QUANTIZE_LEVEL)
            )
        else:
            qlevel = float(quantize_level)
        tile = tile_shape if tile_shape is not None else tuple(cls.L3_TILE_SHAPE)
        # Clamp tiles to the array. ZTILE larger than NAXIS makes a single-tile
        # GZIP float CompImageHDU that SAOImageDS9 / Fitsy++ hangs on (illegal
        # bytepix dialog). Never request a tile bigger than the image.
        arr = np.asarray(data)
        ny = int(arr.shape[-2])
        nx = int(arr.shape[-1])
        tile_y = max(1, min(int(tile[0]), ny))
        tile_x = max(1, min(int(tile[1]), nx))
        hdr = cls._strip_compimage_header_cards(hdu.header)
        kwargs: dict[str, Any] = {
            'data': arr,
            'header': hdr,
            'compression_type': ctype,
            'tile_shape': (tile_y, tile_x),
        }
        if name:
            kwargs['name'] = name
        # Quantization applies to floating-point arrays only.
        if np.issubdtype(arr.dtype, np.floating):
            kwargs['quantize_level'] = float(qlevel)
        return fits.CompImageHDU(**kwargs)

    @classmethod
    def hdul_with_compressed_images(
        cls,
        hdul: fits.HDUList,
        *,
        compression_type: str | None = None,
        quantize_level: float | None = None,
    ) -> fits.HDUList:
        """
        Return a copy of *hdul* with image extensions prepared for L3 write.

        SCI defaults to Rice like other images (see :meth:`compress_image_hdu`).
        The primary HDU stays a :class:`~astropy.io.fits.PrimaryHDU` (data
        moved to an image extension when the primary holds a 2-D array).
        BinTable / ASCII table extensions are copied through unchanged.
        """
        out = fits.HDUList()
        for idx, hdu in enumerate(hdul):
            data = getattr(hdu, 'data', None)
            is_image = (
                data is not None
                and hasattr(data, 'ndim')
                and int(data.ndim) >= 2
                and not isinstance(hdu, (fits.BinTableHDU, fits.TableHDU))
            )
            if idx == 0 and isinstance(hdu, fits.PrimaryHDU):
                if is_image:
                    # FITS requires a real primary; park pixels in an image HDU.
                    prim = fits.PrimaryHDU(header=hdu.header.copy())
                    for key in ('NAXIS', 'NAXIS1', 'NAXIS2', 'NAXIS3', 'BITPIX', 'BSCALE', 'BZERO'):
                        if key in prim.header:
                            try:
                                del prim.header[key]
                            except KeyError:
                                pass
                    out.append(prim)
                    name = str(getattr(hdu, 'name', '') or '').strip() or 'SCI'
                    tmp = fits.ImageHDU(
                        data=np.asarray(data),
                        header=cls._strip_compimage_header_cards(hdu.header),
                        name=name,
                    )
                    out.append(
                        cls.compress_image_hdu(
                            tmp,
                            compression_type=compression_type,
                            quantize_level=quantize_level,
                        )
                    )
                else:
                    out.append(fits.PrimaryHDU(header=hdu.header.copy()))
                continue
            if is_image:
                out.append(
                    cls.compress_image_hdu(
                        hdu,
                        compression_type=compression_type,
                        quantize_level=quantize_level,
                    )
                )
            else:
                out.append(hdu.copy())
        return out

    @classmethod
    def zero_uncovered_sci_for_compress(cls, hdul: fits.HDUList) -> fits.HDUList:
        """
        Set true-exterior SCI pixels to 0.0 before CompImageHDU Rice write.

        Quantized Rice re-levels a non-zero constant exterior on illuminated
        rows (the sparse-footprint band). Exact zeros survive Rice and stay
        SAOImageDS9-parseable. ``ST123CSY`` retains the sky used at fill time.

        Cosmetic fills that keep ``WHT=0`` (DQ inpaint bit 2 on bright-source
        holes; unreliable bit 4 on WFPC2 single-coverage edges) must retain
        their SCI -- zeroing them reintroduces dark speckles in galaxy cores.
        """
        try:
            sci_hdu = hdul['SCI']
        except Exception:
            return hdul
        if sci_hdu is None or getattr(sci_hdu, 'data', None) is None:
            return hdul
        wht = None
        try:
            wht_hdu = hdul['WHT']
            if wht_hdu is not None and getattr(wht_hdu, 'data', None) is not None:
                wht = np.asarray(wht_hdu.data)
        except Exception:
            wht = None
        sci = np.asarray(sci_hdu.data)
        if wht is None or wht.shape != sci.shape:
            return hdul
        uncovered = ~np.isfinite(wht) | (wht <= 0)
        # Preserve SCI for DQ-marked cosmetic / retained uncovered pixels.
        try:
            from st123.datamodels.hst.hst import HSTDataModel

            dq_hdu = hdul['DQ']
            if dq_hdu is not None and getattr(dq_hdu, 'data', None) is not None:
                dq = np.asarray(dq_hdu.data)
                if dq.shape == sci.shape:
                    protect = int(HSTDataModel.L3_DQ_INPAINT) | int(
                        HSTDataModel.L3_DQ_UNRELIABLE
                    )
                    uncovered = uncovered & ((dq.astype(np.int32) & protect) == 0)
        except Exception:
            pass
        if not np.any(uncovered):
            return hdul
        # Copy SCI so callers keep their in-memory sky-filled view if shared.
        out_sci = np.array(sci, dtype=np.float32, copy=True)
        out_sci[uncovered] = np.float32(0.0)
        name = str(getattr(sci_hdu, 'name', '') or 'SCI')
        new_sci = fits.ImageHDU(
            data=out_sci,
            header=cls._strip_compimage_header_cards(sci_hdu.header),
            name=name,
        )
        out = fits.HDUList()
        for hdu in hdul:
            if hdu is sci_hdu:
                out.append(new_sci)
            else:
                out.append(hdu)
        return out

    @classmethod
    def write_l3_fits(
        cls,
        path: PathLike,
        hdul: fits.HDUList,
        *,
        overwrite: bool = True,
        compress: bool | None = None,
        compression_type: str | None = None,
        quantize_level: float | None = None,
    ) -> Path:
        """
        Write an L3 coadd MEF, compressing image HDUs by default.

        Parameters
        ----------
        path :
            Output FITS path.
        hdul :
            In-memory HDU list (AstroDrizzle / JWST coadd product).
        compress :
            Override :attr:`L3_COMPRESS`. When True, image extensions are
            stored as :class:`~astropy.io.fits.CompImageHDU` (SCI uses
            :attr:`L3_SCI_COMPRESSION_TYPE`, default Rice).
        """
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        do_compress = cls.L3_COMPRESS if compress is None else bool(compress)
        if do_compress:
            # Exact-zero uncovered SCI so Rice does not paint the sparse band.
            hdul = cls.zero_uncovered_sci_for_compress(hdul)
        to_write = (
            cls.hdul_with_compressed_images(
                hdul,
                compression_type=compression_type,
                quantize_level=quantize_level,
            )
            if do_compress
            else hdul
        )
        if do_compress and len(to_write) > 0:
            prim = to_write[0].header
            prim['ST123CMP'] = (
                True,
                'L3 image HDUs written as CompImageHDU',
            )
            ctype = str(compression_type or cls.L3_COMPRESSION_TYPE)
            prim['ST123CMT'] = (ctype, 'cfitsio compression type (non-SCI default)')
            # ST123SCC -- not ST123SCI (that card is the JHAT SCI index).
            prim['ST123SCC'] = (
                str(cls.L3_SCI_COMPRESSION_TYPE),
                'SCI codec (RICE_1=ds9-safe)',
            )
            prim['ST123SCQ'] = (
                float(cls.L3_SCI_QUANTIZE_LEVEL),
                'SCI quantize_level',
            )
        tmp = out.with_suffix(out.suffix + '.tmp')
        try:
            to_write.writeto(tmp, overwrite=True)
            tmp.replace(out)
        finally:
            if tmp.is_file() and tmp != out:
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return out

    @classmethod
    def write_l2_fits(
        cls,
        path: PathLike,
        hdul: fits.HDUList,
        *,
        overwrite: bool = True,
        compress: bool | None = None,
        compression_type: str | None = None,
        quantize_level: float | None = None,
    ) -> Path:
        """
        Write an L2 MEF (JHAT / calibrated frame) with the same CompImage
        codecs as L3 (lossless GZIP SCI + Rice auxiliaries by default).

        Working JHAT products that JHAT/tweakreg must rewrite in place may
        stay uncompressed; delivery / archive L2 copies use this path so
        SAOImageDS9 can open them (see tests/test_ds9_fits.py).
        """
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        do_compress = cls.L2_COMPRESS if compress is None else bool(compress)
        # Reuse the L3 writer body; stamp L2 provenance cards after.
        written = cls.write_l3_fits(
            out,
            hdul,
            overwrite=overwrite,
            compress=do_compress,
            compression_type=compression_type,
            quantize_level=quantize_level,
        )
        if do_compress:
            with fits.open(written, mode='update', memmap=False) as opened:
                prim = opened[0].header
                prim['ST123CMP'] = (
                    True,
                    'L2 image HDUs written as CompImageHDU',
                )
                prim['ST123LVL'] = ('L2', 'st123: compressed product level')
                opened.flush()
        return written

    @classmethod
    def compress_l3_file(
        cls,
        path: PathLike,
        *,
        compression_type: str | None = None,
        quantize_level: float | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        Rewrite an on-disk L3 coadd with compressed image extensions.

        Skips when the file is already compressed unless *force* is True.
        Returns a summary dict with ``path``, ``before_mb``, ``after_mb``.
        """
        p = Path(path).expanduser().resolve()
        before = p.stat().st_size
        with fits.open(p, memmap=False) as hdul:
            already = any(isinstance(h, fits.CompImageHDU) for h in hdul)
            # Rewrite when SCI codec does not match the configured default
            # (e.g. legacy plain / Rice SCI -> lossless GZIP).
            sci_needs_rewrite = False
            want = str(cls.L3_SCI_COMPRESSION_TYPE).strip().upper()
            try:
                sci_hdu = hdul['SCI']
            except KeyError:
                sci_hdu = None
            if want in {'', 'NONE', 'PLAIN', 'UNCOMPRESSED', 'IMAGE'}:
                if isinstance(sci_hdu, fits.CompImageHDU):
                    sci_needs_rewrite = True
            elif sci_hdu is not None:
                have = ''
                if isinstance(sci_hdu, fits.CompImageHDU):
                    have = str(getattr(sci_hdu, 'compression_type', '') or '').upper()
                if have != want:
                    sci_needs_rewrite = True
            if already and not force and not sci_needs_rewrite:
                return {
                    'path': str(p),
                    'before_mb': before / 1.0e6,
                    'after_mb': before / 1.0e6,
                    'skipped': True,
                    'reason': 'already_compressed',
                }
            cls.write_l3_fits(
                p,
                hdul,
                overwrite=True,
                compress=True,
                compression_type=compression_type,
                quantize_level=quantize_level,
            )
        after = p.stat().st_size
        logger.info(
            'Compressed L3 %s: %.1f MB -> %.1f MB (%.1fx)',
            p.name,
            before / 1.0e6,
            after / 1.0e6,
            (before / after) if after else float('inf'),
        )
        return {
            'path': str(p),
            'before_mb': before / 1.0e6,
            'after_mb': after / 1.0e6,
            'skipped': False,
            'ratio': (before / after) if after else None,
        }

    @staticmethod
    def _header_without_compression_cards(header: fits.Header) -> fits.Header:
        """
        Copy *header* without cfitsio tile-compression / BINTABLE cards.

        :class:`~astropy.io.fits.CompImageHDU` stores pixels as a binary
        table; those ``T*`` / ``Z*`` cards must not ride onto a plain
        :class:`~astropy.io.fits.ImageHDU` or DOLPHOT PRIMARY image.
        """
        skip_exact = {
            'XTENSION',
            'BITPIX',
            'NAXIS',
            'NAXIS1',
            'NAXIS2',
            'NAXIS3',
            'PCOUNT',
            'GCOUNT',
            'TFIELDS',
            'THEAP',
            'ZIMAGE',
            'ZCMPTYPE',
            'ZBITPIX',
            'ZNAXIS',
            'ZTILE1',
            'ZTILE2',
            'ZTILE3',
            'ZQUANTIZ',
            'ZDITHER0',
            'ZBLANK',
            'ZSCALE',
            'ZZERO',
            'ZSIMPLE',
            'ZTENSION',
            'ZPCOUNT',
            'ZGCOUNT',
            'ZEXTEND',
            'CHECKSUM',
            'DATASUM',
        }
        out = fits.Header()
        for key, val in header.items():
            ku = str(key).upper()
            if ku in skip_exact:
                continue
            if ku.startswith(
                (
                    'TTYPE',
                    'TFORM',
                    'TUNIT',
                    'TDIM',
                    'TNULL',
                    'TDISP',
                    'TBCOL',
                    'ZNAXIS',
                    'ZTILE',
                    'ZNAME',
                    'ZVAL',
                )
            ):
                continue
            try:
                out[key] = val
            except Exception:
                continue
        return out

    @classmethod
    def hdul_with_uncompressed_images(cls, hdul: fits.HDUList) -> fits.HDUList:
        """
        Return a copy of *hdul* with every :class:`~astropy.io.fits.CompImageHDU`
        expanded to a plain :class:`~astropy.io.fits.ImageHDU` (or PRIMARY).

        Tables and already-uncompressed image HDUs are copied through. Used
        before DOLPHOT C tools (``*mask``, ``calcsky``) which cannot parse
        tile-compressed BINTABLE image extensions.
        """
        out = fits.HDUList()
        for idx, hdu in enumerate(hdul):
            if isinstance(hdu, fits.CompImageHDU):
                data = np.asarray(hdu.data)
                hdr = cls._header_without_compression_cards(hdu.header)
                name = str(getattr(hdu, 'name', '') or '').strip()
                if idx == 0:
                    out.append(fits.PrimaryHDU(data=data, header=hdr))
                else:
                    kwargs: dict[str, Any] = {
                        'data': data,
                        'header': hdr,
                    }
                    if name:
                        kwargs['name'] = name
                    out.append(fits.ImageHDU(**kwargs))
                continue
            if idx == 0 and isinstance(hdu, fits.PrimaryHDU):
                data = None if hdu.data is None else np.asarray(hdu.data)
                out.append(
                    fits.PrimaryHDU(data=data, header=hdu.header.copy())
                )
                continue
            out.append(hdu.copy())
        return out

    @classmethod
    def decompress_l3_file(cls, path: PathLike) -> dict[str, Any]:
        """
        Expand on-disk CompImageHDU L3 extensions to plain ImageHDUs.

        No-op when the file has no compressed image extensions. Returns a
        summary with ``path``, ``before_mb``, ``after_mb``, and ``skipped``.
        """
        p = Path(path).expanduser().resolve()
        before = p.stat().st_size
        with fits.open(p, memmap=False) as hdul:
            if not any(isinstance(h, fits.CompImageHDU) for h in hdul):
                return {
                    'path': str(p),
                    'before_mb': before / 1.0e6,
                    'after_mb': before / 1.0e6,
                    'skipped': True,
                    'reason': 'not_compressed',
                }
            out = cls.hdul_with_uncompressed_images(hdul)
        prim = out[0].header
        for key in ('ST123CMP', 'ST123CMT'):
            if key in prim:
                del prim[key]
        tmp = p.with_suffix(p.suffix + '.decomp.tmp')
        try:
            out.writeto(tmp, overwrite=True)
            tmp.replace(p)
        finally:
            if tmp.is_file() and tmp != p:
                try:
                    tmp.unlink()
                except OSError:
                    pass
        after = p.stat().st_size
        logger.info(
            'Decompressed L3 %s for DOLPHOT: %.1f MB -> %.1f MB',
            p.name,
            before / 1.0e6,
            after / 1.0e6,
        )
        return {
            'path': str(p),
            'before_mb': before / 1.0e6,
            'after_mb': after / 1.0e6,
            'skipped': False,
        }

    @classmethod
    def l3_instrument_token(cls) -> str:
        """Lowercase instrument token used in L3 coadd names (``nircam``, ``wfc3``)."""
        raw = (cls.instrument or '').strip().lower().replace(' ', '').split('_')[0]
        if raw in {'nrc', 'nircam'}:
            return 'nircam'
        if not raw:
            raise ValueError(
                f'{cls.__name__} has no instrument token for L3 coadd names'
            )
        return raw

    @classmethod
    def l3_coadd_basename(
        cls,
        group: int | str,
        ref: int | str,
        filter_name: str,
        *,
        extension: str | None = None,
        visit: str | None = None,
    ) -> str:
        """
        Forced L3 product basename.

        Pattern (always)::

            coadd_{group}_{ref}_{instrument}_{filter}_{extension}.fits

        Optional *visit* inserts one extra token before the extension (HST
        per-visit drizzle only). *extension* defaults to :attr:`L3_EXTENSION`
        (``i2d`` / ``drc`` / ``drz``).
        """
        inst = cls.l3_instrument_token()
        filt = str(filter_name).lower().replace(' ', '')
        if not filt:
            raise ValueError('L3 coadd name requires a filter')
        ext = str(extension or cls.L3_EXTENSION).lower().replace('.fits', '').lstrip('_')
        if not ext:
            raise ValueError(f'{cls.__name__} has empty L3_EXTENSION')
        if visit:
            vid = str(visit).lower().replace(' ', '')
            return f'coadd_{group}_{ref}_{inst}_{filt}_{vid}_{ext}.fits'
        return cls.L3_COADD_TEMPLATE.format(
            group=group,
            ref=ref,
            instrument=inst,
            filter=filt,
            extension=ext,
        )

    @classmethod
    def l3_coadd_glob(
        cls,
        *,
        group: str = '*',
        ref: str = '*',
        filter_name: str = '*',
        extension: str | None = None,
    ) -> str:
        """Glob for this instrument's L3 coadds (same token order as the basename)."""
        inst = cls.l3_instrument_token()
        ext = str(extension or cls.L3_EXTENSION).lower().replace('.fits', '').lstrip('_')
        filt = (
            '*'
            if filter_name == '*'
            else str(filter_name).lower().replace(' ', '')
        )
        return cls.L3_COADD_TEMPLATE.format(
            group=group,
            ref=ref,
            instrument=inst,
            filter=filt,
            extension=ext,
        )

    @classmethod
    def parse_l3_coadd_name(cls, name: str) -> dict[str, str | None] | None:
        """
        Parse an L3 coadd basename into group / ref / instrument / filter / ext.

        Understands the forced template and legacy JWST names that omitted
        the instrument token (``coadd_{group}_{ref}_{filter}_i2d.fits``).
        """
        text = Path(name).name
        match = _L3_COADD_RE.match(text)
        if match:
            out = {
                key: (val.lower() if val else None)
                for key, val in match.groupdict().items()
            }
            return out
        match = _L3_COADD_LEGACY_JWST_RE.match(text)
        if match:
            return {
                'group': match.group('group').lower(),
                'ref': match.group('ref').lower(),
                'instrument': None,
                'filter': match.group('filter').lower(),
                'visit': None,
                'extension': 'i2d',
            }
        return None

    @classmethod
    def class_for_l3(
        cls,
        instrument: str | None = None,
        *,
        filter_name: str | None = None,
        detector: str | None = None,
        path: PathLike | None = None,
    ) -> type[InstrumentDataModel]:
        """Return the datamodel class that owns L3 names for *instrument*."""
        from st123.datamodels.euclid.nir import EuclidNIRDataModel
        from st123.datamodels.euclid.vis import EuclidVISDataModel
        from st123.datamodels.hst.acs import ACSDataModel
        from st123.datamodels.hst.wfc3_ir import WFC3IRDataModel
        from st123.datamodels.hst.wfc3_uvis import WFC3UVISDataModel
        from st123.datamodels.hst.wfpc2 import WFPC2DataModel
        from st123.datamodels.jwst.miri import MIRIDataModel
        from st123.datamodels.jwst.nircam import NIRCamDataModel
        from st123.datamodels.roman.wfi import RomanWFIDataModel

        if path is not None:
            return type(open_datamodel(path))

        inst = str(instrument or '').strip()
        det = str(detector or '').strip().upper()
        filt = str(filter_name or '').strip().upper()
        inst_u = inst.upper().replace(' ', '')

        if MIRIDataModel.matches(inst):
            return MIRIDataModel
        if NIRCamDataModel.matches(inst):
            return NIRCamDataModel
        if 'WFPC2' in inst_u:
            return WFPC2DataModel
        if inst_u.split('/')[0].split('_')[0] == 'ACS':
            return ACSDataModel
        if 'WFC3' in inst_u:
            if det == 'IR' or det.startswith('IR') or (
                filt and filt in WFC3IRDataModel.FILTERS
            ):
                return WFC3IRDataModel
            return WFC3UVISDataModel
        if RomanWFIDataModel.matches(inst):
            return RomanWFIDataModel
        if EuclidNIRDataModel.matches(inst):
            return EuclidNIRDataModel
        if EuclidVISDataModel.matches(inst) or inst_u in {'EUCLID', 'VIS'}:
            return EuclidVISDataModel

        if filt:
            if filt in MIRIDataModel.FILTERS:
                return MIRIDataModel
            if filt in NIRCamDataModel.FILTERS:
                return NIRCamDataModel
            if filt in WFC3IRDataModel.FILTERS and filt not in WFC3UVISDataModel.FILTERS:
                return WFC3IRDataModel

        raise ValueError(
            f'Cannot resolve L3 datamodel for instrument={instrument!r} '
            f'filter={filter_name!r}'
        )

    @classmethod
    def from_path(
        cls,
        path: PathLike,
        identity: FileIdentity | None = None,
    ) -> InstrumentDataModel:
        """Build a handle from a FITS path.

        Calling this on :class:`InstrumentDataModel` dispatches through
        :func:`open_datamodel`. Concrete subclasses construct themselves.
        """
        if cls is InstrumentDataModel and identity is None:
            return open_datamodel(path)
        ident = identity if identity is not None else read_file_identity(path)
        return cls(
            path,
            telescope=ident.telescope or cls.telescope,
            instrument=ident.instrument or cls.instrument,
            detector=ident.detector or cls.detector,
            aperture=ident.aperture,
            photmode=ident.photmode,
        )

    @property
    def is_jwst(self) -> bool:
        return self.telescope == 'JWST' or type(self).telescope == 'JWST'

    @property
    def is_hst(self) -> bool:
        return self.telescope == 'HST' or type(self).telescope == 'HST'

    @property
    def is_euclid(self) -> bool:
        return self.telescope == 'EUCLID' or type(self).telescope == 'EUCLID'

    @property
    def is_roman(self) -> bool:
        return self.telescope == 'ROMAN' or type(self).telescope == 'ROMAN'

    @property
    def image_kind(self) -> str:
        """DOLPHOT per-image kind, or ``''`` when unknown at this class."""
        return ''

    def is_science_product(self) -> bool:
        """True when *path* looks like a science MEF for this instrument."""
        return self.path.suffix.lower() in {'.fits', '.fit'} and not self.path.name.lower().endswith(
            '.sky.fits'
        )

    def is_imaging(self) -> bool:
        """True for imaging products (False for grism / prism spectroscopy)."""
        return True

    def is_good_exposure(self, *, missing_ok: bool = True) -> bool:
        """Exposure-quality gate. Default: accept (JWST has no ``EXPFLAG``)."""
        return True

    def is_good_alignment(
        self,
        *,
        max_internal_arcsec: float | None = None,
        max_abs_arcsec: float | None = None,
        missing_ok: bool = True,
    ) -> bool:
        """Optional residual-quality gate. Default: accept."""
        return True

    def is_good(
        self,
        *,
        missing_ok: bool = True,
        require_expflag: bool = True,
        max_internal_arcsec: float | None = None,
        max_abs_arcsec: float | None = None,
    ) -> bool:
        """Combined exposure + optional alignment gate used by stages."""
        if require_expflag and not self.is_good_exposure(missing_ok=missing_ok):
            return False
        if (
            max_internal_arcsec is not None or max_abs_arcsec is not None
        ) and not self.is_good_alignment(
            max_internal_arcsec=max_internal_arcsec,
            max_abs_arcsec=max_abs_arcsec,
            missing_ok=missing_ok,
        ):
            return False
        return True

    def reject_detail(self) -> str:
        """Short quality-keyword summary for log lines, or ``''``."""
        return ''

    def open(
        self,
        *,
        mode: str = 'readonly',
        memmap: bool = False,
        sanitize: bool = True,
    ) -> fits.HDUList:
        """
        Open this product's science FITS (same contract as ``fits.open``).

        When *sanitize* is True (default), :meth:`sanitize` runs first so the
        on-disk SCI/ERR/DQ/WCS contract is in place. Use as a context manager
        or close the returned handle.
        """
        if sanitize:
            self.sanitize()
        return fits.open(self.path, mode=mode, memmap=memmap)

    def ensure_pixel_detections(
        self,
        *,
        nsig: float = 4.0,
        fwhm: float = 2.5,
        zero_mask: bool = True,
    ) -> dict[str, Any]:
        """
        Permanent DAOStarFinder pixel cache on this FITS product.

        Writes a param-keyed ``ST123D*`` BinTable once; later calls only
        read. Shared by HST / JWST / Euclid align paths.
        """
        from st123.datamodels.detection_cache import ensure_pixel_detections

        return ensure_pixel_detections(
            self.path, nsig=nsig, fwhm=fwhm, zero_mask=zero_mask
        )

    def sky_detections(
        self,
        *,
        nbright: int = 400,
        nsig: float = 4.0,
        fwhm: float = 2.5,
        zero_mask: bool = True,
        sci_order: int | None = None,
    ):
        """SkyCoord from the permanent detection cache (current SCI WCS)."""
        from st123.datamodels.detection_cache import skycoord_from_cache

        return skycoord_from_cache(
            self.path,
            nbright=nbright,
            nsig=nsig,
            fwhm=fwhm,
            zero_mask=zero_mask,
            sci_order=sci_order,
        )

    def has_pixel_detections(
        self,
        *,
        nsig: float = 4.0,
        fwhm: float = 2.5,
        zero_mask: bool = True,
    ) -> bool:
        """True when a matching permanent detection extension exists."""
        from st123.datamodels.detection_cache import has_pixel_detections

        return has_pixel_detections(
            self.path, nsig=nsig, fwhm=fwhm, zero_mask=zero_mask
        )

    def header(self, ext: int | str = 0) -> fits.Header:
        """Copy of the header at *ext* (sanitize runs on open)."""
        with self.open() as hdul:
            return hdul[ext].header.copy()

    def _sci_hdu(self, hdul: fits.HDUList) -> fits.ImageHDU | fits.PrimaryHDU:
        if 'SCI' in hdul:
            return hdul['SCI']
        for hdu in hdul:
            data = getattr(hdu, 'data', None)
            if data is not None and getattr(data, 'ndim', 0) >= 2:
                return hdu
        if hdul:
            return hdul[0]
        raise KeyError(f'No image HDU in {self.path}')

    def keyword(self, key: str, default: Any = None, *, ext: int | str | None = None) -> Any:
        """
        Read a header keyword from this datamodel.

        When *ext* is None, search the primary then every extension (same
        spirit as ``fits.getval``). Missing keys return *default*.
        """
        try:
            with self.open() as hdul:
                if not hdul:
                    return default
                if ext is not None:
                    hdr = hdul[ext].header
                    return hdr[key] if key in hdr else default
                for hdu in hdul:
                    if key in hdu.header:
                        return hdu.header[key]
        except Exception:
            return default
        return default

    def _looks_like_filter_name(self, value: object) -> bool:
        text = str(value).strip()
        if not text or text.lower() in {'none', 'n/a', 'clear', 'clear1', 'clear2'}:
            return False
        try:
            float(text)
            return False
        except ValueError:
            return True

    def _filter_from_photmode(self, photmode: object) -> str | None:
        text = str(photmode or '')
        match = re.search(r'\b(F\d{3,}[A-Z0-9]*)\b', text, flags=re.IGNORECASE)
        return match.group(1).lower() if match else None

    @property
    def filter_name(self) -> str:
        """Lowercase science bandpass (``FILTNAM1`` / ``FILTER`` / ``FILTER1``+``FILTER2`` / ``PHOTMODE``).

        NIRCam overrides this to prefer a photometric ``PUPIL`` wheel
        element over a blocking ``FILTER`` keyword.
        """
        with self.open() as hdul:
            if not hdul:
                raise KeyError(f'No filter keyword found in {self.path}')
            for key in ('FILTNAM1', 'FILTER'):
                for hdu in hdul:
                    if key not in hdu.header:
                        continue
                    val = hdu.header[key]
                    if self._looks_like_filter_name(val):
                        return str(val).strip().lower()
            f1 = None
            for hdu in hdul:
                if 'FILTER1' in hdu.header:
                    f1 = str(hdu.header['FILTER1'])
                    break
            if f1 is not None:
                filt = f1
                if 'clear' in filt.lower():
                    for hdu in hdul:
                        if 'FILTER2' in hdu.header:
                            filt = str(hdu.header['FILTER2'])
                            break
                if self._looks_like_filter_name(filt):
                    return filt.strip().lower()
            for hdu in hdul:
                filt = self._filter_from_photmode(hdu.header.get('PHOTMODE'))
                if filt:
                    return filt
        raise KeyError(f'No filter keyword found in {self.path}')

    @property
    def instrument_name(self) -> str:
        """Lowercase instrument id from headers, else class identity."""
        val = self.keyword('INSTRUME')
        if val is not None and str(val).strip():
            return str(val).strip().lower()
        val = self.keyword('INSTRUMENT')
        if val is not None and str(val).strip():
            return str(val).strip().lower()
        if self.photmode:
            token = self.photmode.replace(',', ' ').split()[0]
            if token:
                return token.lower()
        aper = (self.aperture or '').upper()
        if aper.startswith('UVIS') or aper.startswith('IR'):
            return 'wfc3'
        if aper.startswith('WFC') or aper.startswith('HRC'):
            return 'acs'
        if self.instrument:
            return self.instrument.lower()
        raise KeyError(f'No instrument keyword found in {self.path}')

    @property
    def module_name(self) -> str:
        """JWST module (``a`` / ``b`` / ``miri``) or ``unknown``."""
        module = self.keyword('MODULE')
        if module is not None and str(module).strip():
            return str(module).strip().lower()
        detector = str(self.detector or self.keyword('DETECTOR') or '').strip().upper()
        if detector.startswith('NRC') and len(detector) > 3:
            return detector[3].lower()
        inst = (self.instrument or '').lower()
        if not inst:
            raw = self.keyword('INSTRUME')
            inst = str(raw).strip().lower() if raw else ''
        if 'miri' in inst or detector.startswith('MIR'):
            return 'miri'
        chip = _filename_chip(self.path)
        if chip:
            chip_l = chip.lower()
            if chip_l.startswith('nrc') and len(chip_l) > 3:
                return chip_l[3]
            if 'mir' in chip_l:
                return 'miri'
        return 'unknown'

    @property
    def chip(self) -> int | str:
        """``CCDCHIP`` or ``DETECTOR``; ``1`` when neither is present."""
        found = None
        try:
            with self.open() as hdul:
                for hdu in hdul:
                    if 'CCDCHIP' in hdu.header:
                        found = 1 if found is not None else hdu.header['CCDCHIP']
                    elif 'DETECTOR' in hdu.header:
                        found = 1 if found is not None else hdu.header['DETECTOR']
        except Exception:
            found = None
        return found if found is not None else 1

    @property
    def filename_chip(self) -> str | None:
        """Detector token from the file name (``nrcb1``, ``mirimage``)."""
        return _filename_chip(self.path)

    def sci_data(self) -> np.ndarray | None:
        """Science array, or ``None`` when missing."""
        try:
            with self.open() as hdul:
                return np.asarray(self._sci_hdu(hdul).data)
        except Exception:
            return None

    def sci_wcs(self, *, naxis: int = 2):
        """Astropy WCS for the science extension (SIP / TAN / header distortion)."""
        import warnings

        from astropy.wcs import FITSFixedWarning, WCS

        with self.open() as hdul:
            hdu = self._sci_hdu(hdul)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', FITSFixedWarning)
                try:
                    return WCS(hdu.header, fobj=hdul, naxis=naxis, relax=True)
                except Exception:
                    return WCS(hdu.header, naxis=naxis, relax=True)

    def zeropoint(
        self,
        *,
        chip: int | str | None = None,
        zptype: str = 'abmag',
    ) -> float | None:
        """Photometric zero point from ``PHOTFLAM`` / ``PHOTPLAM``."""
        ccdchip = self.chip if chip is None else chip
        inst = (self.instrument or '').lower()
        with self.open() as hdul:
            sci = [
                h for h in hdul
                if 'PHOTPLAM' in h.header and 'PHOTFLAM' in h.header
            ]
            use_hdu = None
            if len(sci) == 1:
                use_hdu = sci[0]
            elif len(sci) > 1:
                for h in sci:
                    if 'acs' in inst or 'wfc3' in inst:
                        if h.header.get('CCDCHIP') == ccdchip:
                            use_hdu = h
                            break
                    elif h.header.get('DETECTOR') == ccdchip:
                        use_hdu = h
                        break
            if use_hdu is None:
                return None
            photplam = float(use_hdu.header['PHOTPLAM'])
            photflam = float(use_hdu.header['PHOTFLAM'])
        if 'ab' in zptype:
            from st123.utils.helpers import ab_zeropoint_from_photflam

            return ab_zeropoint_from_photflam(photflam, photplam)
        if 'st' in zptype:
            return -2.5 * np.log10(photflam) - 21.1
        return None

    @staticmethod
    def _wavelength_um_from_header(header: fits.Header) -> float | None:
        """Pivot / effective wavelength in microns from one header."""
        for key in ('PHOTPLAM', 'WAVELEN', 'RESTWAV', 'WAVECENT'):
            if key not in header:
                continue
            try:
                wave = float(header[key])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(wave) or wave <= 0.0:
                continue
            # PHOTPLAM is Angstroms on HST and JWST science frames. Other
            # cards use Angstroms when the value is large, else microns.
            if key == 'PHOTPLAM' or wave > 100.0:
                return wave / 1.0e4
            return wave
        return None

    @property
    def wavelength_um(self) -> float:
        """
        Pivot / effective wavelength in microns from photometric headers.

        Prefers ``PHOTPLAM`` on the science extension (Angstroms on HST and
        JWST imaging). Falls back to ``WAVELEN`` / ``RESTWAV`` / ``WAVECENT``,
        then :attr:`FILTER_WAVELENGTH_UM` on the instrument class. Missing or
        unusable values return ``inf`` so callers can rank unknown frames last.
        """
        try:
            with self.open() as hdul:
                ordered: list[Any] = []
                try:
                    ordered.append(self._sci_hdu(hdul))
                except Exception:
                    pass
                for hdu in hdul:
                    if hdu not in ordered:
                        ordered.append(hdu)
                for hdu in ordered:
                    hdr = getattr(hdu, 'header', None)
                    if hdr is None:
                        continue
                    wave = self._wavelength_um_from_header(hdr)
                    if wave is not None:
                        return float(wave)
        except Exception:
            pass
        table_wave = self._wavelength_um_from_filter_table()
        if table_wave is not None:
            return table_wave
        return float('inf')

    def _wavelength_um_from_filter_table(self) -> float | None:
        """Fallback pivot wavelength from :attr:`FILTER_WAVELENGTH_UM`."""
        table = type(self).FILTER_WAVELENGTH_UM
        if not table:
            return None
        name = ''
        try:
            name = str(self.filter_name or '').upper()
        except Exception:
            name = ''
        if not name:
            return None
        if name in table:
            return float(table[name])
        token = name.split('_', 1)[-1] if name.startswith('NIR_') else name
        if token in table:
            return float(table[token])
        return None

    def is_full_frame(self) -> bool:
        """Instrument-specific full-frame check; base is False."""
        return False

    @property
    def exptime(self) -> float | None:
        """Effective exposure time (``EFFEXPTM`` / ``EXPTIME`` / ``TEXPTIME``)."""
        for key in ('EFFEXPTM', 'EXPTIME', 'TEXPTIME'):
            val = self.keyword(key)
            if val is None:
                continue
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
        return None

    @property
    def visit_id(self) -> str:
        """JWST ``VISIT_ID``, HST ``ROOTNAME`` visit stem, else ``ASN_ID`` / filename."""
        for key in ('VISIT_ID', 'ROOTNAME', 'ASN_ID'):
            val = self.keyword(key)
            if val is None or str(val).strip() == '':
                continue
            token = str(val).strip()
            if key == 'ROOTNAME' and len(token) >= 6:
                return token[:6].lower()
            return token
        return self.path.name[:6].lower()

    @property
    def obs_datetime(self) -> str:
        """Observation time as ``DATE-OBS`` T ``TIME-OBS``, else ``EXPSTART`` UTC."""
        date_obs = self.keyword('DATE-OBS')
        time_obs = self.keyword('TIME-OBS')
        if date_obs is not None and time_obs is not None:
            return f'{date_obs}T{time_obs}'
        expstart = self.keyword('EXPSTART')
        if expstart is not None:
            return Time(expstart, format='mjd').datetime.strftime(
                '%Y-%m-%dT%H:%M:%S'
            )
        raise ValueError(
            f'Cannot determine observation time from headers of {self.path}'
        )

    @property
    def mjd(self) -> float | None:
        """
        Representative observation MJD.

        Prefers ``MJD-AVG``, then ``MJD-OBS`` / ``EXPSTART`` / ``MJD-BEG``.
        Values ``<= 0`` are ignored (DOLPHOT ``.info`` often writes 0 for
        JWST). Falls back to :attr:`obs_datetime`.
        """
        for key in ('MJD-AVG', 'MJD-OBS', 'EXPSTART', 'MJD-BEG'):
            val = self.keyword(key)
            if val is None or str(val).strip() == '':
                continue
            try:
                mjd = float(val)
            except (TypeError, ValueError):
                continue
            if np.isfinite(mjd) and mjd > 0.0:
                return mjd
        try:
            return float(Time(self.obs_datetime).mjd)
        except Exception:
            return None

    @property
    def pupil(self) -> str:
        """``PUPIL`` wheel, or ``CLEAR`` when the keyword is absent."""
        val = self.keyword('PUPIL')
        if val is None or str(val).strip() == '':
            return 'CLEAR'
        return str(val)

    @property
    def s_region(self) -> str | None:
        """``S_REGION`` polygon string from the science (or any) header."""
        try:
            with self.open() as hdul:
                if 'SCI' in hdul:
                    val = hdul['SCI'].header.get('S_REGION')
                    if val:
                        return str(val)
                for hdu in hdul:
                    hdr = getattr(hdu, 'header', None)
                    if hdr is None:
                        continue
                    val = hdr.get('S_REGION')
                    if val:
                        return str(val)
        except Exception:
            return None
        return None

    def sci_header(self) -> fits.Header:
        """Copy of the science-extension header (WCS + distortion cards)."""
        with self.open() as hdul:
            return self._sci_hdu(hdul).header.copy()

    def readout_chips(self) -> list[dict[str, Any]]:
        """
        One record per science chip that was actually read out.

        HST/JWST/Euclid overlap uses these footprints, not ``S_REGION``.
        A MEF contributes every science image: four WFPC2 chips, both
        ACS/WFC chips, each Euclid ``DET*.SCI`` quadrant. A WFC3/UVIS
        subarray is only the window in that SCI array. The polygon is the
        celestial WCS of that array. ``S_REGION`` is used only when the
        extension has no celestial WCS.
        """
        from st123.stages.download.mast import parse_s_region

        chips: list[dict[str, Any]] = []
        with self.open() as hdul:
            for index, hdu in enumerate(hdul):
                if not _is_readout_science_hdu(hdu):
                    continue
                header = hdu.header
                polygon = _chip_wcs_polygon(hdu, hdul)
                if polygon is None:
                    region = header.get('S_REGION')
                    if region:
                        try:
                            polygon = parse_s_region(str(region))
                        except Exception:
                            polygon = None
                if polygon is None:
                    continue
                data = getattr(hdu, 'data', None)
                if data is not None and getattr(data, 'ndim', 0) >= 2:
                    shape = tuple(int(n) for n in data.shape[-2:])
                else:
                    shape = (
                        int(header.get('NAXIS2') or 0),
                        int(header.get('NAXIS1') or 0),
                    )
                chips.append(
                    {
                        'index': index,
                        'extname': str(getattr(hdu, 'name', '') or ''),
                        'extver': header.get('EXTVER'),
                        'ccdchip': header.get('CCDCHIP'),
                        'detector': header.get('DETECTOR'),
                        'shape': shape,
                        'polygon': polygon,
                    }
                )
        return chips

    def sky_polygon(self):
        """
        Sky coverage of every readout chip.

        The union of :meth:`readout_chips` polygons. Disjoint chips (WFPC2,
        ACS/WFC) stay a MultiPolygon so the gaps between chips are not
        treated as detector area.
        """
        from shapely.ops import unary_union

        polys = [chip['polygon'] for chip in self.readout_chips()]
        if not polys:
            raise KeyError(f'No readout chip footprint in {self.path}')
        return unary_union(polys)

    def distortion_keywords(self) -> dict[str, Any]:
        """SIP orders and HST lookup-table filenames from science / primary headers."""
        keys = (
            'CTYPE1',
            'CTYPE2',
            'A_ORDER',
            'B_ORDER',
            'AP_ORDER',
            'BP_ORDER',
            'IDCTAB',
            'D2IMFILE',
            'NPOLFILE',
            'DGEOFILE',
        )
        out: dict[str, Any] = {}
        with self.open() as hdul:
            headers = []
            if hdul:
                headers.append(hdul[0].header)
            try:
                headers.append(self._sci_hdu(hdul).header)
            except Exception:
                pass
            for hdr in headers:
                for key in keys:
                    if key in hdr and key not in out:
                        out[key] = hdr[key]
        return out

    def matching_dq_array(
        self,
        hdul: fits.HDUList,
        sci_hdu: fits.ImageHDU | fits.PrimaryHDU,
        sci_index: int,
    ) -> np.ndarray:
        """DQ array with the same 2D shape as *sci_hdu* (same MEF by default)."""
        sci_data = getattr(sci_hdu, 'data', None)
        if sci_data is None:
            raise ValueError(f'No science array in {self.path}')
        shape = tuple(sci_data.shape)
        if 'DQ' in hdul:
            dq_hdu = hdul['DQ']
            if dq_hdu.data is not None and tuple(dq_hdu.data.shape) == shape:
                return np.asarray(dq_hdu.data)
        for hdu in hdul:
            if (
                getattr(hdu, 'name', '') == 'DQ'
                and hdu.data is not None
                and getattr(hdu.data, 'ndim', 0) == 2
                and tuple(hdu.data.shape) == shape
            ):
                return np.asarray(hdu.data)
        for offset in (2, 1, -1, 3):
            candidate_index = sci_index + offset
            if 0 <= candidate_index < len(hdul):
                candidate = hdul[candidate_index]
                if (
                    candidate.data is not None
                    and getattr(candidate.data, 'ndim', 0) == 2
                    and tuple(candidate.data.shape) == shape
                ):
                    return np.asarray(candidate.data)
        raise ValueError(
            f'No DQ extension with matching shape found in {self.path}'
        )

    def _materialize_open_headers(self, hdul: fits.HDUList) -> dict[str, Any]:
        hdr_report: dict[str, Any] = {}
        lbh_src = None
        for hdu in hdul:
            if hdu.header is None:
                continue
            hdr = hdu.header
            if not any(
                k in hdr
                for k in (
                    'MJD-BEG',
                    'MJD-AVG',
                    'MJD-END',
                    'OBSGEO-X',
                    'OBSGEO-Y',
                    'OBSGEO-Z',
                )
            ):
                continue
            wrote = materialize_fits_wcs_keywords(hdr)
            if wrote.get('date') or wrote.get('obsgeo'):
                hdr_report[str(hdu.name or 'PRIMARY')] = wrote
            if all(
                k in hdr and hdr.get(k) is not None
                for k in ('OBSGEO-L', 'OBSGEO-B', 'OBSGEO-H')
            ):
                lbh_src = hdr
        # Image HDUs with INHERIT often omit geodetic cards; copy XYZ+L/B/H
        # from the donor so later WCS() on SCI does not re-run obsfix.
        if lbh_src is not None:
            geo_keys = (
                'OBSGEO-X',
                'OBSGEO-Y',
                'OBSGEO-Z',
                'OBSGEO-L',
                'OBSGEO-B',
                'OBSGEO-H',
            )
            for hdu in hdul:
                if hdu.header is None:
                    continue
                hdr = hdu.header
                name = str(getattr(hdu, 'name', '') or '').upper()
                if name not in {'PRIMARY', 'SCI'} and not (
                    name == '' and hdu is hdul[0]
                ):
                    continue
                copied: list[str] = []
                for key in geo_keys:
                    if key not in lbh_src:
                        continue
                    if key not in hdr or hdr.get(key) is None:
                        hdr[key] = lbh_src[key]
                        copied.append(key)
                if copied:
                    slot = hdr_report.setdefault(str(hdu.name or 'PRIMARY'), {})
                    slot['obsgeo'] = list(
                        dict.fromkeys(list(slot.get('obsgeo') or []) + copied)
                    )
        return hdr_report

    def _open_update(self, report: dict[str, Any]) -> fits.HDUList | None:
        """Open *path* for in-place update, or fill *report* and return None."""
        p = self.path
        if not p.is_file():
            report['ok'] = False
            report['skipped'] = True
            report['reason'] = 'missing'
            return None
        try:
            hdul = fits.open(p, mode='update', memmap=False)
        except Exception as exc:
            report['ok'] = False
            report['skipped'] = True
            report['reason'] = f'unreadable: {exc}'
            return None
        if not len(hdul):
            hdul.close()
            report['skipped'] = True
            report['reason'] = 'empty FITS'
            return None
        return hdul

    def sanitize(self, *, materialize_headers: bool = True, force: bool = False) -> dict[str, Any]:
        """
        Enforce the st123 on-disk contract.

        The base implementation only materializes DATE-* / OBSGEO-L/B/H.
        JWST subclasses also fill non-finite SCI/ERR and flag DQ/WHT.
        ``ST123SAN`` in the primary header makes later opens cheap.
        """
        report: dict[str, Any] = {
            'path': str(self.path),
            'ok': True,
            'skipped': False,
            'telescope': self.telescope,
            'instrument': self.instrument,
            'headers': {},
        }
        if not force and self._sanitized:
            report['skipped'] = True
            report['reason'] = 'already sanitized'
            return report
        hdul = self._open_update(report)
        if hdul is None:
            return report
        try:
            if not force and hdul[0].header.get('ST123SAN'):
                if materialize_headers:
                    report['headers'] = self._materialize_open_headers(hdul)
                report['skipped'] = True
                report['reason'] = 'already sanitized'
                self._sanitized = True
                return report
            if not materialize_headers:
                report['skipped'] = True
                report['reason'] = 'header materialize disabled'
                return report
            report['headers'] = self._materialize_open_headers(hdul)
            hdul[0].header['ST123SAN'] = (
                True,
                'st123 datamodel sanitize applied (WCS cards)',
            )
            self._sanitized = True
        finally:
            hdul.close()
        return report


DataModelLike = InstrumentDataModel | PathLike


def filter_good_frames(
    paths: Sequence[PathLike],
    *,
    missing_ok: bool = True,
    require_expflag: bool = True,
    max_internal_arcsec: float | None = None,
    max_abs_arcsec: float | None = None,
) -> tuple[list[Path], list[Path]]:
    """Split *paths* into ``(kept, rejected)`` under each file's quality gate."""
    kept: list[Path] = []
    rejected: list[Path] = []
    for raw in paths:
        p = path_of(raw)
        model = as_datamodel(raw)
        if model.is_good(
            missing_ok=missing_ok,
            require_expflag=require_expflag,
            max_internal_arcsec=max_internal_arcsec,
            max_abs_arcsec=max_abs_arcsec,
        ):
            kept.append(p)
        else:
            rejected.append(p)
    return kept, rejected


def log_rejected_frames(
    rejected: Sequence[PathLike],
    *,
    stage: str,
) -> None:
    """Log each rejected path with instrument quality keywords when present."""
    for raw in rejected:
        p = path_of(raw)
        detail = as_datamodel(raw).reject_detail()
        extra = f' ({detail})' if detail else ''
        logger.warning(
            'Rejecting bad HST frame at %s: %s%s',
            stage,
            p.name,
            extra,
        )


def filter_paths_for_stage(
    paths: Iterable[PathLike],
    *,
    stage: str,
    require_expflag: bool = True,
    max_internal_arcsec: float | None = None,
    max_abs_arcsec: float | None = None,
    apply_wfc3_ir: bool = True,
) -> list[Path]:
    """
    Shared imaging ingest gate used by link/align/mosaic/dolphot.

    HST paths go through :func:`st123.datamodels.hst.filter_hst_imaging_for_stage`
    (EXPFLAG + grism/prism + WFC3/IR). Non-HST paths are kept when
    :meth:`InstrumentDataModel.is_imaging` is True.
    """
    from st123.datamodels.hst.hst import (
        filter_hst_imaging_for_stage,
        is_hst_science_path,
    )

    resolved = [path_of(p) for p in paths]
    hst_paths = [p for p in resolved if is_hst_science_path(p)]
    other_paths = [p for p in resolved if not is_hst_science_path(p)]

    kept_hst, _dropped = filter_hst_imaging_for_stage(
        hst_paths,
        stage=stage,
        require_expflag=require_expflag,
        max_internal_arcsec=max_internal_arcsec,
        max_abs_arcsec=max_abs_arcsec,
        apply_wfc3_ir=apply_wfc3_ir,
        log=True,
    )

    kept_other: list[Path] = []
    n_non_imaging = 0
    for path in other_paths:
        model = as_datamodel(path)
        try:
            imaging = bool(model.is_imaging())
        except Exception:
            imaging = True
        if imaging:
            kept_other.append(path)
        else:
            n_non_imaging += 1
            logger.warning(
                '%s: skip non-imaging %s',
                stage,
                path.name,
            )
    if n_non_imaging:
        logger.warning(
            '%s: dropped %d non-imaging non-HST frame(s); %d remain',
            stage,
            n_non_imaging,
            len(kept_hst) + len(kept_other),
        )
    # Preserve input order.
    keep_set = {str(p.resolve()) for p in kept_hst}
    keep_set.update(str(p.resolve()) for p in kept_other)
    return [p for p in resolved if str(p.resolve()) in keep_set]
