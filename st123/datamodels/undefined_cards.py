"""Replace blank FITS values that asdf cannot serialize.

ACS IDC tables leave time-dependent distortion keywords (``TDDALPHA``,
``TDD_CTA``, ...) as FITS undefined. JHAT builds a JWST ``ImageModel`` and
asdf then raises ``AsdfSerializationError`` on
``astropy.io.fits.card.Undefined``. Those coefficients are unused when blank;
writing ``0.0`` matches the distortion model default.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from astropy.io import fits
from astropy.io.fits.card import Undefined


def header_undefined_keywords(header: fits.Header) -> list[str]:
    """Return keywords whose value is FITS undefined."""
    found: list[str] = []
    for card in header.cards:
        if isinstance(card.value, Undefined):
            found.append(str(card.keyword))
    return found


def replace_undefined_cards(path: str | Path) -> list[str]:
    """
    Set every undefined card in *path* to ``0.0``.

    Returns the keywords that were rewritten (possibly empty). The file is
    updated in place; callers that must keep the archive original should
    copy first.
    """
    target = Path(path)
    rewritten: list[str] = []
    # fits.open, not as_datamodel: sanitize would rewrite archive headers
    # and JWST ImageModel validation is what this helper is avoiding.
    with fits.open(target, mode='update', memmap=False) as hdul:
        for hdu in hdul:
            keys = header_undefined_keywords(hdu.header)
            for key in keys:
                hdu.header[key] = 0.0
            rewritten.extend(keys)
        if rewritten:
            hdul[0].header['ST123UND'] = (
                len(rewritten),
                'st123: undefined FITS cards set to 0',
            )
            hdul.flush()
    return rewritten


def fits_has_undefined_cards(path: str | Path) -> bool:
    """True when any HDU header contains a FITS undefined value."""
    with fits.open(path, memmap=True) as hdul:
        for hdu in hdul:
            if header_undefined_keywords(hdu.header):
                return True
    return False


def stage_fits_without_undefined(src: str | Path, dest_dir: str | Path) -> Path:
    """
    Return a path JHAT / drizzle can open without undefined cards.

    When *src* is already clean, return it unchanged. Otherwise copy into
    *dest_dir* (same basename) and zero the blank cards there.
    """
    source = Path(src).expanduser().resolve()
    if not fits_has_undefined_cards(source):
        return source
    folder = Path(dest_dir).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / source.name
    if dest.resolve() != source:
        shutil.copy2(source, dest)
    replace_undefined_cards(dest)
    return dest
