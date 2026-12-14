"""Roman science-product datamodel (WFI shared identity)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from st123.datamodels.instrument import InstrumentDataModel

__all__ = ['RomanDataModel']


class RomanDataModel(InstrumentDataModel):
    """
    Nancy Grace Roman Space Telescope science product.

    Official L1/L2 WFI products are ASDF (``roman_datamodels``), one detector
    per file, not multi-extension FITS. st123 still accepts FITS stubs for
    tests and any exported FITS.

    JHAT has no Roman instrument driver. Absolute alignment is the same
    Gaia CRVAL anchor used for Euclid (``ALGNMODE=ROMAN_GAIA``). DOLPHOT
    prep uses ``romanmaskfits`` / ``calcsky`` and the Roman PSF library
    under the DOLPHOT install (``roman/data/Fxxx.scaNN.psf``).
    """

    telescope = 'ROMAN'
    INSTRUMENTS: tuple[str, ...] = ('WFI',)
    FILTER_HEADER_KEYS: tuple[str, ...] = ('FILTER',)
    SCIENCE_FORMAT: str = 'asdf'
    science_suffixes: tuple[str, ...] = ('_cal.asdf', '_i2d.asdf', '.asdf')
    # Native-scale reproject coadd (shared L3 template; not HST drizzle).
    L3_EXTENSION: str = 'i2d'
    # dolphotRoman.pdf Sec. 4 / 6 (June 2025 + July 2026 ASDF notes).
    # FitSky=2 radii are the crowded-field recommendation. RomanVega=0 so
    # DOLPHOT's own combined columns are header AB. Catalog scraping does
    # not use those columns: it rebuilds AB from measured DN/s and
    # ZP_AB = -2.5 log10(PHOTMJSR * PIXAREA * 1e6) + 8.90 on each frame.
    DOLPHOT_BASE_PARAMS: dict[str, str] = {
        'UseWCS': '2',
        'Align': '0',
        'PSFPhot': '1',
        'PSFPhotIt': '2',
        'Force1': '0',
        'FitSky': '2',
        'SkipSky': '1',
        'SkySig': '2.25',
        'SecondPass': '5',
        'SigFindMult': '0.85',
        'MaxIT': '25',
        'NoiseMult': '0.10',
        'FSat': '0.999',
        'ApCor': '1',
        'RCentroid': '1',
        'PosStep': '0.25',
        'RCombine': '1.5',
        'SigPSF': '5.0',
        'PSFres': '1',
        'FlagMask': '4',
        'CombineChi': '0',
        'InterpPSFlib': '1',
        'RomanVega': '0',
    }
    CALCSKY_PARAMS: dict = {
        'rin': 15.0,
        'rout': 35.0,
        'step': -64.0,
        'sigma_low': 2.25,
        'sigma_high': 2.0,
    }

    @classmethod
    def matches(cls, value: object | None) -> bool:
        """True for ``TELESCOP=Roman``, MAST ``Roman``, or WFI-like paths."""
        if value is None:
            return False
        text = str(value).strip()
        if not text:
            return False
        upper = text.upper()
        if 'ROMAN' in upper or upper == 'RST':
            return True
        name = Path(text).name.upper()
        if upper == 'WFI' or '/WFI/' in upper or '_WFI' in upper:
            return True
        if name.startswith('WFI') and (len(name) == 3 or name[3:5].isdigit()):
            return True
        return name.endswith('.ASDF') and name.startswith('R')

    @property
    def image_kind(self) -> str:
        return 'wfi'

    def is_asdf(self) -> bool:
        return self.path.suffix.lower() == '.asdf'

    def is_science_product(self) -> bool:
        name = self.path.name.lower()
        if name.endswith('.sky.fits'):
            return False
        if self.is_asdf():
            return any(
                name.endswith(suf) for suf in ('_cal.asdf', '_i2d.asdf', '.asdf')
            )
        return self.path.suffix.lower() in {'.fits', '.fit'}

    def sanitize(
        self,
        *,
        materialize_headers: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        """ASDF products skip the FITS header-card sanitize."""
        if self.is_asdf():
            report: dict[str, Any] = {
                'path': str(self.path),
                'ok': True,
                'skipped': True,
                'reason': 'asdf product; FITS sanitize not applied',
                'telescope': self.telescope,
                'instrument': self.instrument,
            }
            self._sanitized = True
            return report
        return super().sanitize(materialize_headers=materialize_headers, force=force)

    def asdf_model(self):
        """
        Open an official Roman ASDF product.

        Uses ``roman_datamodels.open`` when that package is installed.
        """
        if not self.is_asdf():
            raise TypeError(f'{self.path} is not an ASDF product')
        try:
            import roman_datamodels as rdm
        except ImportError as exc:
            raise ImportError(
                'roman_datamodels is required to open Roman ASDF products'
            ) from exc
        return rdm.open(self.path)

    def is_imaging(self) -> bool:
        return True

    def zeropoint(
        self,
        *,
        chip: int | str | None = None,
        zptype: str = 'abmag',
    ) -> float | None:
        """
        AB zeropoint from ``PHOTMJSR`` and ``PIXAREA``.

        ``m_AB = -2.5 log10(DN/s) + ZP_AB`` with
        ``ZP_AB = -2.5 log10(PHOTMJSR * PIXAREA * 1e6) + 8.90``.
        ``DOL_C2JY`` is that same product when ``romanmask`` has already
        written it. ASDF products use ``meta.photometry``
        ``conversion_megajanskys`` and ``pixel_area``. Each file is one
        SCA, so ``chip`` is accepted and ignored.
        """
        del chip
        if 'ab' not in str(zptype).lower():
            return None
        from st123.utils.helpers import (
            ab_zeropoint_from_dol_c2jy,
            ab_zeropoint_from_photmjsr,
        )

        photmjsr = self._positive_keyword('PHOTMJSR')
        pixarea = self._positive_keyword('PIXAREA')
        if photmjsr is None or pixarea is None:
            photmjsr, pixarea = self._asdf_photometry_scale()
        if photmjsr is not None and pixarea is not None:
            try:
                return ab_zeropoint_from_photmjsr(photmjsr, pixarea)
            except ValueError:
                pass
        dol_c2jy = self._finite_keyword('DOL_C2JY')
        if dol_c2jy is None:
            return None
        try:
            return ab_zeropoint_from_dol_c2jy(dol_c2jy)
        except ValueError:
            return None

    def _positive_keyword(self, key: str) -> float | None:
        val = self._finite_keyword(key)
        if val is None or val <= 0.0:
            return None
        return val

    def _finite_keyword(self, key: str) -> float | None:
        raw = self.keyword(key)
        if raw is None:
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val):
            return None
        return val

    def _asdf_photometry_scale(self) -> tuple[float | None, float | None]:
        """``(PHOTMJSR, PIXAREA)`` from an official Roman ASDF product."""
        if not self.is_asdf():
            return None, None
        model = None
        try:
            model = self.asdf_model()
            phot = getattr(getattr(model, 'meta', None), 'photometry', None)
            if phot is None:
                return None, None
            photmjsr = getattr(phot, 'conversion_megajanskys', None)
            pixarea = getattr(phot, 'pixel_area', None)
            photmjsr = getattr(photmjsr, 'value', photmjsr)
            pixarea = getattr(pixarea, 'value', pixarea)
            return float(photmjsr), float(pixarea)
        except Exception:
            return None, None
        finally:
            close = getattr(model, 'close', None)
            if callable(close):
                close()
