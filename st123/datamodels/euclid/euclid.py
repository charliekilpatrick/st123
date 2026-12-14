"""Euclid science-product datamodel (VIS + NISP/NIR shared identity)."""

from __future__ import annotations

from pathlib import Path
from typing import Union

from st123.datamodels.instrument import InstrumentDataModel

__all__ = ['EuclidDataModel']

PathLike = Union[str, Path]


class EuclidDataModel(InstrumentDataModel):
    """
    Euclid calibrated imaging product.

    Official science products are multi-extension FITS (VIS quadrants or
    NISP ``DETxy.SCI`` / ``.RMS`` / ``.DQ`` layers). DOLPHOT uses the
    official Euclid module + PSFs under ``euclid/data/`` (VIS, Y, J, H).
    Absolute align is a thin Gaia CRVAL shift (no JHAT Euclid driver).

    L3 mosaics use the shared
    ``coadd_{group}_{ref}_{instrument}_{filter}_{extension}.fits`` template
    with :attr:`L3_EXTENSION` ``i2d`` (native-scale reproject coadd).
    """

    telescope = 'EUCLID'
    INSTRUMENTS: tuple[str, ...] = ('VIS', 'NISP')
    FILTER_HEADER_KEYS: tuple[str, ...] = ('FILTER',)
    SCIENCE_FORMAT: str = 'fits'
    science_suffixes: tuple[str, ...] = ('.fits',)
    # Native-scale reproject coadd (same L3 template as JWST; not HST drizzle).
    L3_EXTENSION: str = 'i2d'
    # AM-1 / Weisz+ baseline (DOLPHOT Euclid manual + Table 3).
    DOLPHOT_BASE_PARAMS: dict[str, str] = {
        'UseWCS': '2',
        'Align': '2',
        'img_raper': '3',
        'img_rchi': '3',
        'img_rsky0': '15',
        'img_rsky1': '35',
        'img_rsky20': '4',
        'img_rsky21': '7',
        'img_apsky0': '20',
        'img_apsky1': '35',
        'img_rpsf': '15',
        'MinSep': '1.5',
        'SigFind': '4.5',
        'SigFinal': '5.0',
        'PSFphotIt': '2',
        'FitSky': '2',
        'SkipSky': '2',
        'NoiseMult': '0.125',
        'PSFresKernel': 'blend',
        'CombineChi': '1',
        'NISPvega': '0',
        'Force1': '0',
        'PSFres': '1',
        'ApCor': '1',
        'MaxIT': '25',
        'InterpPSFlib': '1',
    }
    CALCSKY_PARAMS: dict = {
        'rin': 10.0,
        'rout': 25.0,
        'step': -64.0,
        'sigma_low': 2.25,
        'sigma_high': 2.0,
    }

    @classmethod
    def matches(cls, value: object | None) -> bool:
        """True for ``TELESCOP=Euclid``, ``INSTRUME``, or Euclid-like paths."""
        if value is None:
            return False
        text = str(value).strip()
        if not text:
            return False
        upper = text.upper()
        if 'EUCLID' in upper:
            return True
        inst = (cls.instrument or '').upper()
        return bool(inst) and inst in upper

    @classmethod
    def l3_coadd_basename_for_filter(
        cls,
        group: int | str,
        ref: int | str,
        filter_name: str,
    ) -> str:
        """
        L3 coadd basename for a Euclid pipeline filter key.

        ``VIS`` / ``IE`` map to the VIS datamodel; ``NIR_Y`` / ``Y`` / ``YE``
        (and J/H analogs) map through :meth:`EuclidNIRDataModel.canonical_filter`.
        Naming always uses :meth:`InstrumentDataModel.l3_coadd_basename`.
        """
        key = str(filter_name or '').strip().upper()
        if key in ('VIS', 'IE', 'I_E') or (
            key.startswith('VIS') and 'NISP' not in key and 'NIR' not in key
        ):
            from st123.datamodels.euclid.vis import EuclidVISDataModel

            return EuclidVISDataModel.l3_coadd_basename(group, ref, 'VIS')
        from st123.datamodels.euclid.nir import EuclidNIRDataModel

        return EuclidNIRDataModel.l3_coadd_basename(
            group, ref, EuclidNIRDataModel.canonical_filter(key)
        )

    @classmethod
    def find_vis_l3_coadd(cls, box_dir: PathLike) -> Path | None:
        """Return the VIS L3 coadd under *box_dir*, or ``None``."""
        from st123.datamodels.euclid.vis import EuclidVISDataModel

        root = Path(box_dir)
        if not root.is_dir():
            return None
        hits = sorted(
            root.glob(EuclidVISDataModel.l3_coadd_glob(filter_name='VIS'))
        )
        return hits[0] if hits else None

    @property
    def image_kind(self) -> str:
        inst = (self.instrument or '').upper()
        if inst in ('NISP', 'NIR'):
            return 'nisp'
        if inst == 'VIS':
            return 'vis'
        return 'euclid'

    def is_science_product(self) -> bool:
        name = self.path.name.lower()
        if name.endswith('.sky.fits'):
            return False
        return self.path.suffix.lower() in {'.fits', '.fit'}

    def is_imaging(self) -> bool:
        """True for photometric frames (not NISP slitless spectroscopy)."""
        return True
