"""SAOImageDS9 / Fitsy++ parseability helpers for compressed FITS products."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


def find_ds9() -> Path | None:
    """Return the ds9 binary from ``ST123_DS9`` or ``PATH``, else None."""
    env = (os.environ.get('ST123_DS9') or '').strip()
    if env:
        p = Path(env).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
    which = shutil.which('ds9')
    return Path(which).resolve() if which else None


def find_xvfb() -> Path | None:
    """Return an Xvfb binary from ``ST123_XVFB`` or ``PATH``, else None."""
    env = (os.environ.get('ST123_XVFB') or '').strip()
    if env:
        p = Path(env).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
    which = shutil.which('Xvfb')
    if which:
        return Path(which).resolve()
    # User-space extract used on hosts without apt install rights.
    fallback = Path('/tmp/xvfb_deb/root/usr/bin/Xvfb')
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return fallback.resolve()
    return None


def _display_works(display: str) -> bool:
    env = os.environ.copy()
    env['DISPLAY'] = display
    try:
        r = subprocess.run(
            ['xdpyinfo'],
            capture_output=True,
            timeout=5,
            env=env,
        )
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def ensure_display(*, preferred: str = ':99') -> tuple[str, subprocess.Popen | None]:
    """
    Return ``(DISPLAY, xvfb_proc_or_None)``.

    Reuses ``DISPLAY`` when a server is already reachable; otherwise starts
    Xvfb on *preferred* when an Xvfb binary is available.
    """
    current = (os.environ.get('DISPLAY') or '').strip()
    if current and _display_works(current):
        return current, None
    if _display_works(preferred):
        return preferred, None
    xvfb = find_xvfb()
    if xvfb is None:
        raise RuntimeError(
            'No working DISPLAY and no Xvfb binary '
            '(set ST123_XVFB or install xvfb)'
        )
    proc = subprocess.Popen(
        [str(xvfb), preferred, '-screen', '0', '1280x1024x24'],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 5.0
    while time.time() < deadline:
        if _display_works(preferred):
            return preferred, proc
        time.sleep(0.1)
    proc.terminate()
    raise RuntimeError(f'Xvfb failed to start on DISPLAY={preferred}')


def assert_ds9_parseable(
    path: Path | str,
    *,
    timeout_s: float = 45.0,
    ds9: Path | str | None = None,
) -> dict[str, Any]:
    """
    Require SAOImageDS9 to open *path* and export a non-empty PNG.

    Starts a private Xvfb when no display is available. Raises ``RuntimeError``
    when ds9/Xvfb is missing, the process times out (Fitsy++ dialog hang), or
    the export is empty. Returns a small summary dict on success.
    """
    fits_path = Path(path).expanduser().resolve()
    if not fits_path.is_file():
        raise FileNotFoundError(fits_path)
    ds9_bin = Path(ds9).expanduser() if ds9 else find_ds9()
    if ds9_bin is None or not ds9_bin.is_file():
        raise RuntimeError(
            'ds9 not found (install SAOImageDS9 or set ST123_DS9)'
        )
    display, xvfb_proc = ensure_display()
    png = fits_path.with_suffix(fits_path.suffix + '.ds9.png')
    if png.exists():
        try:
            png.unlink()
        except OSError:
            pass
    env = os.environ.copy()
    env['DISPLAY'] = display
    cmd = [
        str(ds9_bin),
        str(fits_path),
        '-scale',
        'minmax',
        '-export',
        'png',
        str(png),
        '-exit',
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f'ds9 timed out opening {fits_path.name} '
            f'(likely Fitsy++ parse failure / illegal bytepix)'
        ) from exc
    finally:
        if xvfb_proc is not None:
            xvfb_proc.terminate()
            try:
                xvfb_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                xvfb_proc.kill()
    err = (completed.stderr or '') + '\n' + (completed.stdout or '')
    low = err.lower()
    if 'illegal bytepix' in low:
        raise RuntimeError(
            f'ds9 Fitsy++ illegal bytepix for {fits_path.name}: {err[-400:]}'
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f'ds9 exit {completed.returncode} for {fits_path.name}: {err[-400:]}'
        )
    if not png.is_file() or png.stat().st_size < 32:
        raise RuntimeError(
            f'ds9 did not export a PNG for {fits_path.name} '
            f'(parse/render failed)'
        )
    size = int(png.stat().st_size)
    try:
        png.unlink()
    except OSError:
        pass
    return {
        'path': str(fits_path),
        'ds9': str(ds9_bin),
        'display': display,
        'png_bytes': size,
        'returncode': int(completed.returncode),
    }
