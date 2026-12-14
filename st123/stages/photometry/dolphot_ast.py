"""
Artificial star tests (ASTs) for DOLPHOT catalogs.

Uses DOLPHOT's supported FakeStars / FakeOut / UsePhot / RandomFake path
(Dolphin 2000; PHAT / PHATTER-style completeness and photometric-error
calibration). Designed for large multi-camera HST runs: stratify by
camera+filter, crowding, and magnitude; prefer shallow multi-pass campaigns
over injecting millions of stars into every frame.

Typical workflow
----------------
1. ``write_ast_paramfile`` -- copy science ``dolphot.param`` and add Fake*
   keys (FitSky / Force1 / UseWCS / CTE flags unchanged).
2. ``write_stratified_fakelist`` or ``run_fakelist`` -- build the FakeStars
   file (Vega mags in DOLPHOT filter-table order).
3. ``run_ast_dolphot`` -- ``dolphot <phot> -p<ast.param>`` with cwd = staging
   dir (never the st123 repo root).
4. ``analyze_fake_catalog`` -- completeness, bias, NMAD scatter, and an
   error-floor fit ``sigma_true^2 = (a * sigma_dol)^2 + sigma_0^2``.

AB magnitudes use ``ab_zeropoint_from_photflam`` / ``count_rate_to_abmag``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Union

import numpy as np

PathLike = Union[str, os.PathLike]

logger = logging.getLogger(__name__)

# Object block (PrintPass=1 default in modern DOLPHOT): 12 columns.
_OBJECT_NCOLS = 12
_MAG_INVALID = 90.0
_MAGERR_INVALID = 9.99

# DOLPHOT FakeStars camera read order in dolphot.c (compile-time modules).
_FAKE_CAMERA_ORDER = ('WFPC2', 'ACS', 'WFC3', 'ROMAN', 'NIRCAM', 'NIRISS', 'MIRI', 'NISP', 'VIS')

# DOL_* / DOLWFPC2 header cards written by *mask.
_DOL_TAG_KEYS = {
    'ACS': 'DOL_ACS',
    'WFC3': 'DOL_WFC3',
    'WFPC2': 'DOLWFPC2',
}

# Default PHAT-like GST cuts (Williams et al. 2014); camera-specific sharp^2
# ceilings can be tightened later.
DEFAULT_GST = {
    'snr_min': 4.0,
    'crowd_max': 2.25,
    'sharp2_max': 0.1,
    'type_max': 1,
    'mag_max': 90.0,
}


@dataclass(frozen=True)
class GstCuts:
    """Quality cuts applied to recovered AST photometry."""

    snr_min: float = 4.0
    crowd_max: float = 2.25
    sharp2_max: float = 0.1
    type_max: int = 1
    mag_max: float = 90.0

    @classmethod
    def phat(cls) -> 'GstCuts':
        return cls(**DEFAULT_GST)


@dataclass
class FrameMeta:
    """One science chip staged for DOLPHOT."""

    index_1based: int
    base: str
    path: Path
    camera: str
    filter: str
    dol_tag: Optional[float]
    chip: Optional[int]
    zp_ab: Optional[float]
    photflam: Optional[float]
    photplam: Optional[float]
    exptime: Optional[float]
    crowding_proxy: float = 0.0


@dataclass
class AstParamConfig:
    """Fake-star keys appended to a science DOLPHOT parameter file."""

    fake_stars: str = 'fakelist.txt'
    fake_out: str = 'ast.fake'
    fake_match: float = 3.0
    fake_psf: float = 2.0
    fake_star_psf: int = 1
    random_fake: int = 1
    fake_pad: int = 0
    use_phot: str = ''


@dataclass
class CompletenessBin:
    """One magnitude bin of an AST completeness curve."""

    mag_lo: float
    mag_hi: float
    mag_mid: float
    n_inj: int
    n_raw: int
    n_gst: int
    c_raw: float
    c_gst: float
    bias: float
    scatter_nmad: float
    magerr_med: float


@dataclass
class ErrorFloorFit:
    """
    Photometric error model from ASTs.

    ``sigma_true^2 = (a * sigma_dolphot)^2 + sigma_0^2`` with optional
    magnitude dependence stored in ``sigma0_by_mag``.
    """

    a: float
    sigma_0: float
    n_stars: int
    camera: str = ''
    filter: str = ''
    crowd_lo: float = 0.0
    crowd_hi: float = 99.0
    sigma0_by_mag: list[dict[str, float]] = field(default_factory=list)

    def sigma_true(self, sigma_dolphot: float) -> float:
        s = float(sigma_dolphot)
        if not np.isfinite(s) or s < 0.0:
            return float('nan')
        return float(math.sqrt((self.a * s) ** 2 + self.sigma_0**2))


@dataclass
class AstAnalysisResult:
    """Aggregated AST metrics for one (camera, filter) or pooled sample."""

    camera: str
    filter: str
    n_injected: int
    n_recovered_raw: int
    n_recovered_gst: int
    completeness: list[CompletenessBin]
    mag_50_raw: Optional[float]
    mag_80_raw: Optional[float]
    mag_50_gst: Optional[float]
    mag_80_gst: Optional[float]
    mag_50_ab_gst: Optional[float]
    mag_80_ab_gst: Optional[float]
    error_floor: Optional[ErrorFloorFit]
    ab_vega_offset: Optional[float] = None


def _as_path(path: PathLike) -> Path:
    return Path(path).expanduser()


def read_param_globals(param_file: PathLike) -> dict[str, str]:
    """Return non-img global key=value pairs from a DOLPHOT param file."""
    out: dict[str, str] = {}
    with _as_path(param_file).open() as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            if '=' not in line:
                continue
            key, _, val = line.partition('=')
            key = key.strip()
            if key.startswith('img') or key == 'Nimg':
                continue
            out[key] = val.strip()
    return out


def write_ast_paramfile(
    science_param: PathLike,
    outfile: PathLike,
    *,
    config: AstParamConfig | None = None,
    extra_globals: Mapping[str, str] | None = None,
) -> Path:
    """
    Copy a science ``dolphot.param`` and append / override Fake* keys.

    Preserves FitSky, Force1, UseWCS, and CTE flags from the science run.
    """
    cfg = config or AstParamConfig()
    src = _as_path(science_param)
    dst = _as_path(outfile)
    dst.parent.mkdir(parents=True, exist_ok=True)

    skip_keys = {
        'FakeStars',
        'FakeOut',
        'FakeMatch',
        'FakePSF',
        'FakeStarPSF',
        'RandomFake',
        'FakePad',
        'UsePhot',
    }
    if extra_globals:
        skip_keys.update(extra_globals.keys())

    lines: list[str] = []
    with src.open() as fh:
        for raw in fh:
            stripped = raw.strip()
            if stripped and '=' in stripped:
                key = stripped.split('=', 1)[0].strip()
                if key in skip_keys:
                    continue
            lines.append(raw if raw.endswith('\n') else raw + '\n')

    fake_block = {
        'FakeStars': cfg.fake_stars,
        'FakeOut': cfg.fake_out,
        'FakeMatch': f'{cfg.fake_match:g}',
        'FakePSF': f'{cfg.fake_psf:g}',
        'FakeStarPSF': str(int(cfg.fake_star_psf)),
        'RandomFake': str(int(cfg.random_fake)),
        'FakePad': str(int(cfg.fake_pad)),
    }
    if cfg.use_phot:
        fake_block['UsePhot'] = cfg.use_phot
    if extra_globals:
        fake_block.update({str(k): str(v) for k, v in extra_globals.items()})

    with dst.open('w') as fh:
        fh.writelines(lines)
        for key, val in fake_block.items():
            fh.write(f'{key} = {val}\n')
    return dst


def parse_dolphot_filter_table(filters_dat: PathLike) -> list[str]:
    """
    Return filter names in DOLPHOT table order from ``filters.dat``.

    The first line is ``NFILTERS``; each filter block starts with the name.
    """
    path = _as_path(filters_dat)
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    if not lines:
        return []
    try:
        nfilt = int(lines[0])
    except ValueError:
        return []
    names: list[str] = []
    i = 1
    while i < len(lines) and len(names) < nfilt:
        name = lines[i]
        if re.match(r'^[A-Za-z][A-Za-z0-9_]*$', name):
            names.append(name)
        i += 1
        # Skip the rest of the block heuristically: color line, zp line, then
        # an integer count of transform rows.
        if i >= len(lines):
            break
        i += 1  # color
        if i >= len(lines):
            break
        i += 1  # zp
        if i >= len(lines):
            break
        try:
            n_xform = int(lines[i].split()[0])
        except ValueError:
            n_xform = 0
        i += 1
        i += max(0, n_xform)
    return names


def resolve_camera_filter_dat(
    camera: str,
    *,
    dolphot_bin: PathLike | None = None,
) -> Path | None:
    """Locate ``<camera>/data/filters.dat`` next to the DOLPHOT install."""
    from st123.stages.photometry.dolphot import resolve_dolphot_bin

    cam = camera.upper()
    cam_dir = {
        'ACS': 'acs',
        'WFC3': 'wfc3',
        'WFPC2': 'wfpc2',
        'NIRCAM': 'nircam',
        'MIRI': 'miri',
        'ROMAN': 'roman',
    }.get(cam)
    if cam_dir is None:
        return None
    bin_dir = resolve_dolphot_bin(dolphot_bin, required=False)
    candidates: list[Path] = []
    if bin_dir is not None:
        root = bin_dir.parent
        candidates.append(root / cam_dir / 'data' / 'filters.dat')
    candidates.append(Path(f'/data/software/dolphot/{cam_dir}/data/filters.dat'))
    for path in candidates:
        if path.is_file():
            return path
    return None


def used_filters_in_table_order(
    camera: str,
    used_filters: Sequence[str],
    *,
    dolphot_bin: PathLike | None = None,
) -> list[str]:
    """Return *used_filters* sorted by DOLPHOT ``filters.dat`` index order."""
    used = {str(f).upper() for f in used_filters}
    table = resolve_camera_filter_dat(camera, dolphot_bin=dolphot_bin)
    if table is None:
        return sorted(used)
    ordered = [n for n in parse_dolphot_filter_table(table) if n.upper() in used]
    # Keep any unknown names at the end (stable).
    missing = [f for f in sorted(used) if f not in {n.upper() for n in ordered}]
    return ordered + missing


def _header_dol_tag(path: Path, camera: str) -> Optional[float]:
    from astropy.io import fits

    key = _DOL_TAG_KEYS.get(camera.upper())
    if key is None:
        return None
    try:
        with fits.open(path) as hdul:
            for hdu in hdul:
                if key in hdu.header:
                    try:
                        return float(hdu.header[key])
                    except (TypeError, ValueError):
                        return None
    except Exception:
        return None
    return None


def _fits_phot_meta(path: Path) -> dict[str, Optional[float | str]]:
    from astropy.io import fits

    from st123.utils.helpers import ab_zeropoint_from_photflam

    out: dict[str, Optional[float | str]] = {
        'camera': None,
        'filter': None,
        'zp_ab': None,
        'photflam': None,
        'photplam': None,
        'exptime': None,
        'chip': None,
    }
    try:
        with fits.open(path) as hdul:
            hdr = hdul[0].header
            inst = str(hdr.get('INSTRUME') or '').upper()
            if inst:
                out['camera'] = inst
            det = str(hdr.get('DETECTOR') or '').upper()
            if inst == 'WFC3' and 'IR' in det:
                out['camera'] = 'WFC3'
            for key in ('FILTNAM1', 'FILTER', 'FILTER2', 'FILTER1'):
                val = hdr.get(key)
                if val is None:
                    continue
                text = str(val).strip().upper()
                if not text or text.startswith('CLEAR'):
                    continue
                try:
                    float(text)
                    continue
                except ValueError:
                    pass
                if text.startswith('F'):
                    out['filter'] = text
                    break
            if out['filter'] is None and len(hdul) > 1:
                for key in ('FILTNAM1', 'FILTER', 'FILTER2', 'FILTER1'):
                    val = hdul[1].header.get(key)
                    if val is None:
                        continue
                    text = str(val).strip().upper()
                    if text.startswith('F') and not text.startswith('CLEAR'):
                        out['filter'] = text
                        break
            photflam = hdr.get('PHOTFLAM')
            photplam = hdr.get('PHOTPLAM')
            if photflam is None and len(hdul) > 1:
                photflam = hdul[1].header.get('PHOTFLAM')
                photplam = hdul[1].header.get('PHOTPLAM')
            if photflam is not None and photplam is not None:
                try:
                    pf = float(photflam)
                    pp = float(photplam)
                    out['photflam'] = pf
                    out['photplam'] = pp
                    out['zp_ab'] = float(ab_zeropoint_from_photflam(pf, pp))
                except Exception:
                    pass
            if hdr.get('EXPTIME') is not None:
                out['exptime'] = float(hdr['EXPTIME'])
            chip = hdr.get('CCDCHIP', hdr.get('DETECTOR'))
            if chip is not None:
                try:
                    out['chip'] = int(chip)
                except (TypeError, ValueError):
                    pass
    except Exception as exc:
        logger.debug('fits meta failed for %s: %s', path, exc)
    return out


def inventory_run_frames(
    outdir: PathLike,
    *,
    param_file: str = 'dolphot.param',
) -> list[FrameMeta]:
    """Build per-image camera/filter metadata for a prepared DOLPHOT directory."""
    from st123.stages.photometry.dolphot import parse_param_image_list

    root = _as_path(outdir)
    param = root / param_file
    _ref, bases = parse_param_image_list(param)
    frames: list[FrameMeta] = []
    for i, base in enumerate(bases, start=1):
        path = root / f'{base}.fits'
        if not path.is_file():
            path = root / base
        meta = _fits_phot_meta(path) if path.is_file() else {}
        camera = str(meta.get('camera') or 'UNKNOWN').upper()
        filt = str(meta.get('filter') or 'UNKNOWN').upper()
        dol = _header_dol_tag(path, camera) if path.is_file() else None
        frames.append(
            FrameMeta(
                index_1based=i,
                base=base,
                path=path,
                camera=camera,
                filter=filt,
                dol_tag=dol,
                chip=meta.get('chip') if isinstance(meta.get('chip'), int) else None,
                zp_ab=meta.get('zp_ab') if isinstance(meta.get('zp_ab'), float) else None,
                photflam=meta.get('photflam') if isinstance(meta.get('photflam'), float) else None,
                photplam=meta.get('photplam') if isinstance(meta.get('photplam'), float) else None,
                exptime=meta.get('exptime') if isinstance(meta.get('exptime'), float) else None,
            )
        )
    return frames


def diagnose_camera_tags(frames: Sequence[FrameMeta]) -> dict[str, object]:
    """
    Summarize DOLPHOT camera-module readiness from DOL_* header tags.

    ACS/WFC3 chips without tags are treated as generic (NONE) by DOLPHOT, so
    FakeStars expects count rates rather than ACS/WFC3 Vega columns.
    """
    by_cam: dict[str, dict[str, int]] = {}
    for fr in frames:
        slot = by_cam.setdefault(fr.camera, {'n': 0, 'tagged': 0, 'untagged': 0})
        slot['n'] += 1
        key = _DOL_TAG_KEYS.get(fr.camera)
        if key is None:
            continue
        if fr.dol_tag is None:
            slot['untagged'] += 1
        else:
            slot['tagged'] += 1
    ok = True
    warnings: list[str] = []
    for cam, slot in by_cam.items():
        if cam in _DOL_TAG_KEYS and slot['untagged'] > 0:
            ok = False
            warnings.append(
                f'{cam}: {slot["untagged"]}/{slot["n"]} chips missing '
                f'{_DOL_TAG_KEYS[cam]} (acsmask/wfc3mask must run on MEFs '
                f'before splitgroups for camera modules / proper ASTs)'
            )
    return {'ok': ok, 'by_camera': by_cam, 'warnings': warnings}


def select_representative_frames(
    frames: Sequence[FrameMeta],
    *,
    cameras: Sequence[str] | None = None,
    filters: Sequence[str] | None = None,
    n_per_group: int = 4,
) -> list[FrameMeta]:
    """
    Stratify frames by (camera, filter) and keep up to *n_per_group* each.

    Prefer chips that already carry DOLPHOT mask tags when present.
    """
    cam_allow = {c.upper() for c in cameras} if cameras else None
    filt_allow = {f.upper() for f in filters} if filters else None
    groups: dict[tuple[str, str], list[FrameMeta]] = {}
    for fr in frames:
        if cam_allow is not None and fr.camera not in cam_allow:
            continue
        if filt_allow is not None and fr.filter not in filt_allow:
            continue
        groups.setdefault((fr.camera, fr.filter), []).append(fr)

    selected: list[FrameMeta] = []
    for key in sorted(groups):
        members = sorted(
            groups[key],
            key=lambda f: (0 if f.dol_tag is not None else 1, f.index_1based),
        )
        selected.extend(members[: max(1, int(n_per_group))])
    return selected


def _chip_limits_from_fits(path: Path) -> tuple[float, float, float, float]:
    from astropy.io import fits

    with fits.open(path) as hdul:
        data = hdul[0].data
        if data is None and len(hdul) > 1:
            data = hdul[1].data
        if data is None:
            return (0.0, 0.0, 1.0, 1.0)
        ny, nx = data.shape[-2], data.shape[-1]
    return (0.0, 0.0, float(nx), float(ny))


def _load_wcs2(path: Path):
    """Return a 2-D WCS for *path*, or ``None`` if unavailable."""
    from astropy.io import fits
    from astropy.wcs import WCS

    try:
        with fits.open(path) as hdul:
            hdr = hdul[0].header
            if hdul[0].data is None and len(hdul) > 1:
                hdr = hdul[1].header
            return WCS(hdr, naxis=2, relax=True)
    except Exception as exc:
        logger.debug('WCS load failed for %s: %s', path, exc)
        return None


def resolve_img0_path(
    outdir: PathLike,
    *,
    param_file: str = 'dolphot.param',
) -> Optional[Path]:
    """Return the img0 / reference FITS path for a DOLPHOT staging directory."""
    from st123.stages.photometry.dolphot import parse_param_image_list

    root = _as_path(outdir)
    param = root / param_file
    if not param.is_file():
        return None
    ref, _bases = parse_param_image_list(param)
    if not ref:
        return None
    path = root / f'{ref}.fits'
    if path.is_file():
        return path
    alt = root / ref
    return alt if alt.is_file() else None


def _ref_xy_on_any_frame(
    ref_wcs,
    x: float,
    y: float,
    frame_wcs_shapes: Sequence[tuple[object, tuple[int, int]]],
) -> bool:
    """True if img0 pixel (x, y) lands on at least one science chip."""
    if ref_wcs is None or not frame_wcs_shapes:
        return True
    try:
        sky = ref_wcs.pixel_to_world(float(x), float(y))
    except Exception:
        return False
    for fwcs, shape in frame_wcs_shapes:
        if fwcs is None:
            continue
        try:
            fx, fy = fwcs.world_to_pixel(sky)
        except Exception:
            continue
        ny, nx = int(shape[0]), int(shape[1])
        if (
            np.isfinite(fx)
            and np.isfinite(fy)
            and 0.0 <= float(fx) < float(nx)
            and 0.0 <= float(fy) < float(ny)
        ):
            return True
    return False


def _frame_data_shape(path: Path) -> Optional[tuple[int, int]]:
    from astropy.io import fits

    try:
        with fits.open(path) as hdul:
            data = hdul[0].data
            if data is None and len(hdul) > 1:
                data = hdul[1].data
            if data is None:
                return None
            return (int(data.shape[-2]), int(data.shape[-1]))
    except Exception:
        return None


def estimate_crowding_percentiles(
    phot_path: PathLike,
    *,
    percentiles: Sequence[float] = (25.0, 50.0, 75.0),
    max_rows: int = 200_000,
) -> dict[str, float]:
    """
    Estimate crowding percentiles from a science ``.phot`` (object col 10).

    Streams at most *max_rows* to keep M101-scale catalogs tractable.
    """
    path = _as_path(phot_path)
    crowds: list[float] = []
    with path.open() as fh:
        for i, line in enumerate(fh):
            if i >= max_rows:
                break
            parts = line.split()
            if len(parts) < 11:
                continue
            try:
                crowd = float(parts[9])
                typ = int(float(parts[10]))
            except ValueError:
                continue
            if typ <= 2 and np.isfinite(crowd):
                crowds.append(crowd)
    if not crowds:
        return {f'p{int(p)}': 0.0 for p in percentiles}
    arr = np.asarray(crowds, dtype=float)
    return {f'p{int(p)}': float(np.percentile(arr, p)) for p in percentiles}


def write_stratified_fakelist(
    outfile: PathLike,
    frames: Sequence[FrameMeta],
    *,
    nstar: int = 10_000,
    mag_min: float = 18.0,
    mag_max: float = 28.0,
    color_min: float = -0.5,
    color_max: float = 2.0,
    filt1: str = 'F555W',
    filt2: str = 'F814W',
    seed: int = 12345,
    fake_pad: float = 10.0,
    crowd_levels: Sequence[float] | None = None,
    dolphot_bin: PathLike | None = None,
    ext: int = 0,
    place_on: Sequence[FrameMeta] | None = None,
    ref_path: PathLike | None = None,
    max_place_tries: int = 80,
) -> Path:
    """
    Write a FakeStars list stratified in magnitude and (optional) crowding.

    Mag columns follow DOLPHOT camera module order (WFPC2, ACS, WFC3, ...)
    with each camera's used filters in ``filters.dat`` index order. Column
    layout always matches the full *frames* list (same ``Nimg`` as the
    science param).

    XY positions are in **img0 / reference** pixel coordinates (DOLPHOT
    FakeStars convention). Optional *place_on* restricts sampling to img0
    pixels that land on at least one of those science chips (WCS overlap).
    When *ref_path* is omitted, falls back to sampling the first available
    science chip raster (legacy / unit-test path).
    """
    rng = np.random.default_rng(int(seed))
    out = _as_path(outfile)
    out.parent.mkdir(parents=True, exist_ok=True)

    # DOLPHOT camera modules engage only when DOL_* / DOLWFPC2 tags exist.
    # Untagged chips are NONE and need raw counts after the camera mag block.
    tagged_cams = {
        fr.camera
        for fr in frames
        if fr.camera in _DOL_TAG_KEYS and fr.dol_tag is not None
    }
    filters_by_cam: dict[str, list[str]] = {}
    for cam in _FAKE_CAMERA_ORDER:
        if cam not in tagged_cams:
            continue
        used = sorted(
            {
                fr.filter
                for fr in frames
                if fr.camera == cam
                and fr.dol_tag is not None
                and fr.filter != 'UNKNOWN'
            }
        )
        if not used:
            continue
        filters_by_cam[cam] = used_filters_in_table_order(
            cam, used, dolphot_bin=dolphot_bin
        )
    none_frames = [fr for fr in frames if fr.dol_tag is None]
    if none_frames and not filters_by_cam:
        logger.warning(
            'No DOLPHOT camera tags on staged chips; FakeStars will use the '
            'generic count-rate path for all %d images. Re-run acsmask/'
            'wfc3mask on MEFs before splitgroups for proper ACS/WFC3 ASTs.',
            len(none_frames),
        )
    elif none_frames:
        logger.warning(
            '%d/%d chips lack DOLPHOT camera tags and will use FakeStars '
            'count columns (generic NONE path).',
            len(none_frames),
            len(frames),
        )

    pool = list(place_on) if place_on is not None else list(frames)
    place_frames = [
        fr
        for fr in pool
        if fr.filter.upper() == filt1.upper() and fr.path.is_file()
    ]
    if not place_frames:
        place_frames = [fr for fr in pool if fr.path.is_file()]
    if not place_frames:
        place_frames = [fr for fr in frames if fr.path.is_file()]
    if not place_frames:
        raise FileNotFoundError('no FITS frames available for fakelist positions')

    ref = _as_path(ref_path) if ref_path is not None else None
    if ref is not None and not ref.is_file():
        logger.warning('ref_path %s missing; falling back to chip rasters', ref)
        ref = None

    ref_wcs = _load_wcs2(ref) if ref is not None else None
    if ref is not None:
        x0, y0, x1, y1 = _chip_limits_from_fits(ref)
        place_chip = 1
        logger.info(
            'FakeStars XY on img0 %s (%.0fx%.0f); place_on=%d chips',
            ref.name,
            x1 - x0,
            y1 - y0,
            len(place_frames),
        )
    else:
        x0 = y0 = x1 = y1 = 0.0
        place_chip = 1

    frame_wcs_shapes: list[tuple[object, tuple[int, int]]] = []
    if ref is not None and place_on is not None:
        for fr in place_frames:
            shape = _frame_data_shape(fr.path)
            fwcs = _load_wcs2(fr.path)
            if shape is not None and fwcs is not None:
                frame_wcs_shapes.append((fwcs, shape))
        if not frame_wcs_shapes:
            logger.warning(
                'Could not build WCS overlap masks for place_on; '
                'sampling full img0 raster'
            )

    # Optional crowding strata: repeat equal shares.
    levels = list(crowd_levels) if crowd_levels else [0.0]
    n_per = max(1, int(nstar) // max(1, len(levels)))
    tries_cap = max(8, int(max_place_tries))

    lines: list[str] = []
    n_reject = 0
    for _crowd in levels:
        for _ in range(n_per):
            x = y = 0.0
            placed = False
            for _try in range(tries_cap):
                if ref is not None:
                    pad = float(fake_pad)
                    if (x1 - x0) <= 2 * pad or (y1 - y0) <= 2 * pad:
                        pad = 0.0
                    x = float(rng.uniform(x0 + pad, x1 - pad))
                    y = float(rng.uniform(y0 + pad, y1 - pad))
                    if frame_wcs_shapes and not _ref_xy_on_any_frame(
                        ref_wcs, x, y, frame_wcs_shapes
                    ):
                        n_reject += 1
                        continue
                    placed = True
                    break
                fr = place_frames[int(rng.integers(0, len(place_frames)))]
                xa, ya, xb, yb = _chip_limits_from_fits(fr.path)
                pad = float(fake_pad)
                if (xb - xa) <= 2 * pad or (yb - ya) <= 2 * pad:
                    pad = 0.0
                x = float(rng.uniform(xa + pad, xb - pad))
                y = float(rng.uniform(ya + pad, yb - pad))
                place_chip = fr.chip if fr.chip is not None else 1
                placed = True
                break
            if not placed:
                # Last-resort: accept a random img0 / chip pixel without overlap.
                if ref is not None:
                    pad = float(fake_pad)
                    if (x1 - x0) <= 2 * pad or (y1 - y0) <= 2 * pad:
                        pad = 0.0
                    x = float(rng.uniform(x0 + pad, x1 - pad))
                    y = float(rng.uniform(y0 + pad, y1 - pad))
                else:
                    fr = place_frames[int(rng.integers(0, len(place_frames)))]
                    xa, ya, xb, yb = _chip_limits_from_fits(fr.path)
                    x = float(rng.uniform(xa, xb))
                    y = float(rng.uniform(ya, yb))
                    place_chip = fr.chip if fr.chip is not None else 1
                n_reject += 1

            m1 = float(rng.uniform(mag_min, mag_max))
            color = float(rng.uniform(color_min, color_max))
            m2 = m1 - color
            mag_by_filt = {
                filt1.upper(): m1,
                filt2.upper(): m2,
            }
            # FakeStars: ext chip x y are img0 coordinates (chip usually 1).
            parts = [str(int(ext)), str(int(place_chip)), f'{x:.3f}', f'{y:.3f}']
            for cam in _FAKE_CAMERA_ORDER:
                for fname in filters_by_cam.get(cam, []):
                    mag = mag_by_filt.get(fname.upper(), m1)
                    parts.append(f'{mag:.3f}')
            # NONE images: one count column each (param-file order).
            for nf in none_frames:
                zp = nf.zp_ab if nf.zp_ab is not None else 25.0
                exp = nf.exptime if nf.exptime is not None and nf.exptime > 0 else 1.0
                mag = mag_by_filt.get(nf.filter.upper(), m1)
                rate = 10.0 ** (-0.4 * (mag - float(zp)))
                counts = max(rate * float(exp), 1e-6)
                parts.append(f'{counts:.4f}')
            lines.append(' '.join(parts))

    if n_reject and frame_wcs_shapes:
        logger.info(
            'FakeStars overlap filter rejected %d candidate XY draws '
            '(kept %d stars on place_on FOV)',
            n_reject,
            len(lines),
        )

    out.write_text('\n'.join(lines) + ('\n' if lines else ''))
    return out


def run_fakelist(
    phot_base: PathLike,
    filt1: str,
    filt2: str,
    mag_min: float,
    mag_max: float,
    color_min: float,
    color_max: float,
    *,
    outfile: PathLike,
    nstar: int = 50_000,
    seed: int = 12345,
    cwd: PathLike | None = None,
    dolphot_bin: PathLike | None = None,
) -> Path:
    """
    Invoke DOLPHOT ``fakelist`` and redirect stdout to *outfile*.

    Must run with cwd containing ``<phot_base>.info`` (and not the st123 repo
    root). Filter names should be camera-qualified when needed
    (e.g. ``ACS_F555W``).
    """
    from st123.stages.photometry.dolphot import resolve_dolphot_bin

    bin_dir = resolve_dolphot_bin(dolphot_bin, required=True)
    assert bin_dir is not None
    exe = bin_dir / 'fakelist'
    if not exe.is_file():
        raise FileNotFoundError(f'fakelist not found under {bin_dir}')
    work = _as_path(cwd) if cwd is not None else _as_path(phot_base).parent
    out = _as_path(outfile)
    out.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        str(exe),
        str(phot_base),
        str(filt1),
        str(filt2),
        f'{mag_min:g}',
        f'{mag_max:g}',
        f'{color_min:g}',
        f'{color_max:g}',
        f'-NSTAR={int(nstar)}',
        f'-RANDSEED={int(seed)}',
    ]
    logger.info('Running fakelist in %s: %s', work, ' '.join(argv))
    proc = subprocess.run(
        argv,
        cwd=str(work),
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f'fakelist failed rc={proc.returncode}: {proc.stderr[-2000:]}'
        )
    out.write_text(proc.stdout)
    return out


def build_ast_argv(
    *,
    outdir: PathLike,
    phot_out: str,
    param_file: str,
    ncores: int = 1,
    dolphot_bin: PathLike | None = None,
) -> list[str]:
    """Argv for an AST dolphot invocation (cwd must be *outdir*)."""
    from st123.scripts.run_dolphot import (
        DolphotRun,
        build_dolphot_argv,
    )

    run = DolphotRun(
        outdir=_as_path(outdir),
        phot_out=phot_out,
        param_file=param_file,
    )
    return build_dolphot_argv(run, ncores=ncores, dolphot_bin=dolphot_bin)


def run_ast_dolphot(
    outdir: PathLike,
    *,
    phot_out: str,
    param_file: str = 'dolphot_ast.param',
    ncores: int = 1,
    dolphot_bin: PathLike | None = None,
    dry_run: bool = False,
) -> int:
    """
    Run DOLPHOT fake-star mode in *outdir*.

    Requires the science catalog ``phot_out`` to exist (crowding / matching)
    plus ``UsePhot`` sidecars when requested in the AST param file.
    """
    work = _as_path(outdir)
    # Guard: never run with cwd = a git checkout of st123.
    if (work / 'pyproject.toml').is_file() and (work / 'st123').is_dir():
        raise RuntimeError(
            f'refusing to run dolphot AST with cwd={work} (looks like st123 repo root)'
        )
    argv = build_ast_argv(
        outdir=work,
        phot_out=phot_out,
        param_file=param_file,
        ncores=ncores,
        dolphot_bin=dolphot_bin,
    )
    logger.info('AST dolphot cwd=%s argv=%s', work, argv)
    if dry_run:
        return 0
    proc = subprocess.run(argv, cwd=str(work), check=False)
    return int(proc.returncode)


def _nmad(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float('nan')
    med = float(np.median(arr))
    return float(1.4826 * np.median(np.abs(arr - med)))


def apply_gst_cuts(
    snr: np.ndarray,
    sharp: np.ndarray,
    crowd: np.ndarray,
    obj_type: np.ndarray,
    mag: np.ndarray,
    *,
    cuts: GstCuts | None = None,
) -> np.ndarray:
    """Return boolean mask of sources passing GST-like quality cuts."""
    c = cuts or GstCuts.phat()
    snr_a = np.asarray(snr, dtype=float)
    sharp_a = np.asarray(sharp, dtype=float)
    crowd_a = np.asarray(crowd, dtype=float)
    type_a = np.asarray(obj_type, dtype=float)
    mag_a = np.asarray(mag, dtype=float)
    return (
        np.isfinite(snr_a)
        & np.isfinite(sharp_a)
        & np.isfinite(crowd_a)
        & np.isfinite(mag_a)
        & (snr_a >= c.snr_min)
        & ((sharp_a * sharp_a) <= c.sharp2_max)
        & (crowd_a <= c.crowd_max)
        & (type_a <= c.type_max)
        & (mag_a < c.mag_max)
    )


def completeness_curve(
    mag_in: np.ndarray,
    recovered_raw: np.ndarray,
    recovered_gst: np.ndarray,
    *,
    mag_out: np.ndarray | None = None,
    magerr: np.ndarray | None = None,
    bin_width: float = 0.25,
) -> list[CompletenessBin]:
    """Bin completeness / bias / NMAD scatter versus input magnitude."""
    m = np.asarray(mag_in, dtype=float)
    raw = np.asarray(recovered_raw, dtype=bool)
    gst = np.asarray(recovered_gst, dtype=bool)
    good = np.isfinite(m)
    if not np.any(good):
        return []
    m0 = float(np.min(m[good]))
    m1 = float(np.max(m[good]))
    if m1 <= m0:
        m1 = m0 + bin_width
    edges = np.arange(m0, m1 + bin_width, bin_width)
    if edges.size < 2:
        edges = np.asarray([m0, m0 + bin_width], dtype=float)
    out_m = np.asarray(mag_out, dtype=float) if mag_out is not None else None
    err = np.asarray(magerr, dtype=float) if magerr is not None else None
    bins: list[CompletenessBin] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = good & (m >= lo) & (m < hi)
        n_inj = int(np.count_nonzero(sel))
        if n_inj == 0:
            continue
        n_raw = int(np.count_nonzero(sel & raw))
        n_gst = int(np.count_nonzero(sel & gst))
        bias = float('nan')
        scatter = float('nan')
        med_err = float('nan')
        if out_m is not None:
            use = sel & gst & np.isfinite(out_m)
            if np.count_nonzero(use) >= 3:
                delta = out_m[use] - m[use]
                bias = float(np.median(delta))
                scatter = _nmad(delta)
            if err is not None:
                euse = use & np.isfinite(err) & (err > 0) & (err < _MAGERR_INVALID)
                if np.count_nonzero(euse):
                    med_err = float(np.median(err[euse]))
        bins.append(
            CompletenessBin(
                mag_lo=float(lo),
                mag_hi=float(hi),
                mag_mid=float(0.5 * (lo + hi)),
                n_inj=n_inj,
                n_raw=n_raw,
                n_gst=n_gst,
                c_raw=float(n_raw / n_inj),
                c_gst=float(n_gst / n_inj),
                bias=bias,
                scatter_nmad=scatter,
                magerr_med=med_err,
            )
        )
    return bins


def completeness_limit(
    bins: Sequence[CompletenessBin],
    fraction: float,
    *,
    use_gst: bool = True,
) -> Optional[float]:
    """
    Interpolate the faintest magnitude where completeness crosses *fraction*.

    Walks from bright to faint and returns the first crossing (50% / 80%).
    """
    if not bins or not (0.0 < fraction < 1.0):
        return None
    prev_c = 1.0
    prev_m = bins[0].mag_mid
    for b in bins:
        c = b.c_gst if use_gst else b.c_raw
        if not np.isfinite(c):
            continue
        if prev_c >= fraction > c:
            if prev_c == c:
                return float(b.mag_mid)
            w = (prev_c - fraction) / (prev_c - c)
            return float(prev_m + w * (b.mag_mid - prev_m))
        prev_c = c
        prev_m = b.mag_mid
    return None


def fit_error_floor(
    delta_mag: np.ndarray,
    sigma_dolphot: np.ndarray,
    *,
    mag_in: np.ndarray | None = None,
    camera: str = '',
    filter: str = '',
    min_stars: int = 50,
) -> Optional[ErrorFloorFit]:
    """
    Fit ``sigma_true^2 = (a * sigma_dol)^2 + sigma_0^2`` via NMAD residuals.

    Uses a coarse grid search that is robust for AST samples.
    """
    d = np.asarray(delta_mag, dtype=float)
    s = np.asarray(sigma_dolphot, dtype=float)
    ok = (
        np.isfinite(d)
        & np.isfinite(s)
        & (s > 0.0)
        & (s < _MAGERR_INVALID)
    )
    if np.count_nonzero(ok) < min_stars:
        return None
    d = d[ok]
    s = s[ok]
    # Target: NMAD(d / sigma_true) ~ 1
    best = (1.0, 0.0, 1e99)
    # PHAT found DOLPHOT errors underpredict by factors of ~2-10 (crowded fields
    # even higher); allow a up to 5.
    for a in np.linspace(0.8, 5.0, 22):
        for s0 in np.linspace(0.0, 0.20, 21):
            st = np.sqrt((a * s) ** 2 + s0**2)
            pull = d / st
            nmad = _nmad(pull)
            score = abs(nmad - 1.0)
            if score < best[2]:
                best = (float(a), float(s0), float(score))
    a_fit, s0_fit, _ = best
    sigma0_by_mag: list[dict[str, float]] = []
    if mag_in is not None:
        m = np.asarray(mag_in, dtype=float)[ok]
        if np.any(np.isfinite(m)):
            edges = np.linspace(float(np.nanmin(m)), float(np.nanmax(m)) + 1e-6, 6)
            for lo, hi in zip(edges[:-1], edges[1:]):
                sel = (m >= lo) & (m < hi)
                if np.count_nonzero(sel) < 20:
                    continue
                # Fix a, solve s0 so NMAD(pull)=1 in-bin.
                s_bin = s[sel]
                d_bin = d[sel]
                best_s0 = 0.0
                best_score = 1e99
                for s0 in np.linspace(0.0, 0.2, 21):
                    st = np.sqrt((a_fit * s_bin) ** 2 + s0**2)
                    score = abs(_nmad(d_bin / st) - 1.0)
                    if score < best_score:
                        best_score = score
                        best_s0 = float(s0)
                sigma0_by_mag.append(
                    {
                        'mag_lo': float(lo),
                        'mag_hi': float(hi),
                        'sigma_0': best_s0,
                        'n': float(np.count_nonzero(sel)),
                    }
                )
    return ErrorFloorFit(
        a=a_fit,
        sigma_0=s0_fit,
        n_stars=int(d.size),
        camera=camera,
        filter=filter,
        sigma0_by_mag=sigma0_by_mag,
    )


def parse_fake_catalog_simple(
    fake_path: PathLike,
    *,
    nimg: int,
    phot_ncols: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Parse a DOLPHOT ``.fake`` file into input / recovered arrays.

    Layout (Dolphin): input ``ext chip x y`` + ``(ct, mag) * Nimg`` followed by
    a full photometry record (same width as ``.phot``). Recovered object
    columns use the standard indices (X=2, Y=3, SNR=5, sharp=6, crowd=9,
    type=10). Combined / per-image magnitudes are not expanded here; callers
    that need a specific filter should pass *phot_ncols* and index externally,
    or use :func:`load_fake_recovery_table` with column metadata.
    """
    path = _as_path(fake_path)
    prefix = 4 + 2 * int(nimg)
    rows: list[list[float]] = []
    with path.open() as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < prefix + _OBJECT_NCOLS:
                continue
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    if not rows:
        return {
            'ext': np.array([], dtype=float),
            'chip': np.array([], dtype=float),
            'x_in': np.array([], dtype=float),
            'y_in': np.array([], dtype=float),
            'mag_in_img': np.empty((0, nimg), dtype=float),
            'x_out': np.array([], dtype=float),
            'y_out': np.array([], dtype=float),
            'snr': np.array([], dtype=float),
            'sharp': np.array([], dtype=float),
            'crowd': np.array([], dtype=float),
            'type': np.array([], dtype=float),
            'recovered_raw': np.array([], dtype=bool),
        }
    arr = np.asarray(rows, dtype=float)
    if phot_ncols is not None and arr.shape[1] < prefix + int(phot_ncols):
        raise ValueError(
            f'.fake row width {arr.shape[1]} < prefix+phot_ncols '
            f'{prefix + int(phot_ncols)}'
        )
    mag_in = arr[:, 5:prefix:2]
    rec = arr[:, prefix:]
    snr = rec[:, 5]
    sharp = rec[:, 6]
    crowd = rec[:, 9]
    typ = rec[:, 10]
    # Non-recovery: out1star SBAD path -> SNR~0 and/or mag sentinels later.
    recovered = (snr > 0.0) & np.isfinite(snr)
    return {
        'ext': arr[:, 0],
        'chip': arr[:, 1],
        'x_in': arr[:, 2],
        'y_in': arr[:, 3],
        'mag_in_img': mag_in,
        'x_out': rec[:, 2],
        'y_out': rec[:, 3],
        'chi': rec[:, 4],
        'snr': snr,
        'sharp': sharp,
        'crowd': crowd,
        'type': typ,
        'recovered_raw': recovered,
        'rec': rec,
    }


def load_fake_recovery_table(
    fake_path: PathLike,
    *,
    nimg: int,
    mag_in_image_index0: int,
    mag_out_col0: int,
    magerr_out_col0: int | None = None,
    cuts: GstCuts | None = None,
) -> dict[str, np.ndarray]:
    """
    Load AST pairs for one image/filter column.

    Parameters
    ----------
    mag_in_image_index0
        Zero-based index into the per-image input mag vector
        (``mag_in_img[:, index]``).
    mag_out_col0
        Zero-based column within the recovered photometry record.
    """
    parsed = parse_fake_catalog_simple(fake_path, nimg=nimg)
    if parsed['ext'].size == 0:
        empty = np.array([], dtype=float)
        return {
            'mag_in': empty,
            'mag_out': empty,
            'magerr': empty,
            'snr': empty,
            'sharp': empty,
            'crowd': empty,
            'type': empty,
            'recovered_raw': np.array([], dtype=bool),
            'recovered_gst': np.array([], dtype=bool),
            'delta': empty,
        }
    mag_in = parsed['mag_in_img'][:, int(mag_in_image_index0)]
    rec = parsed['rec']
    mag_out = rec[:, int(mag_out_col0)]
    if magerr_out_col0 is not None:
        magerr = rec[:, int(magerr_out_col0)]
    else:
        magerr = np.full(mag_out.shape, np.nan, dtype=float)
    raw = parsed['recovered_raw'] & (mag_out < _MAG_INVALID) & np.isfinite(mag_out)
    gst = apply_gst_cuts(
        parsed['snr'],
        parsed['sharp'],
        parsed['crowd'],
        parsed['type'],
        mag_out,
        cuts=cuts,
    ) & raw
    delta = np.where(raw, mag_out - mag_in, np.nan)
    return {
        'mag_in': mag_in,
        'mag_out': mag_out,
        'magerr': magerr,
        'snr': parsed['snr'],
        'sharp': parsed['sharp'],
        'crowd': parsed['crowd'],
        'type': parsed['type'],
        'recovered_raw': raw,
        'recovered_gst': gst,
        'delta': delta,
    }


def analyze_recovery_arrays(
    mag_in: np.ndarray,
    mag_out: np.ndarray,
    magerr: np.ndarray,
    recovered_raw: np.ndarray,
    recovered_gst: np.ndarray,
    *,
    camera: str = '',
    filter: str = '',
    bin_width: float = 0.25,
    ab_vega_offset: float | None = None,
) -> AstAnalysisResult:
    """Compute completeness limits and error-floor coefficients from arrays."""
    bins = completeness_curve(
        mag_in,
        recovered_raw,
        recovered_gst,
        mag_out=mag_out,
        magerr=magerr,
        bin_width=bin_width,
    )
    mag50_raw = completeness_limit(bins, 0.5, use_gst=False)
    mag80_raw = completeness_limit(bins, 0.8, use_gst=False)
    mag50_gst = completeness_limit(bins, 0.5, use_gst=True)
    mag80_gst = completeness_limit(bins, 0.8, use_gst=True)
    off = float(ab_vega_offset) if ab_vega_offset is not None else None

    def _ab(m: Optional[float]) -> Optional[float]:
        if m is None or off is None:
            return None
        return float(m + off)

    gst = np.asarray(recovered_gst, dtype=bool)
    floor = fit_error_floor(
        np.asarray(mag_out, dtype=float)[gst]
        - np.asarray(mag_in, dtype=float)[gst],
        np.asarray(magerr, dtype=float)[gst],
        mag_in=np.asarray(mag_in, dtype=float)[gst],
        camera=camera,
        filter=filter,
    )
    return AstAnalysisResult(
        camera=camera,
        filter=filter,
        n_injected=int(np.asarray(mag_in).size),
        n_recovered_raw=int(np.count_nonzero(recovered_raw)),
        n_recovered_gst=int(np.count_nonzero(recovered_gst)),
        completeness=bins,
        mag_50_raw=mag50_raw,
        mag_80_raw=mag80_raw,
        mag_50_gst=mag50_gst,
        mag_80_gst=mag80_gst,
        mag_50_ab_gst=_ab(mag50_gst),
        mag_80_ab_gst=_ab(mag80_gst),
        error_floor=floor,
        ab_vega_offset=off,
    )


def ab_vega_offset_from_frame(frame: FrameMeta) -> Optional[float]:
    """
    Approximate AB - Vega offset from chip PHOTFLAM/PHOTPLAM.

    Uses STSCI AB ZP and the ST magnitude ZP (-2.5 log10 PHOTFLAM - 21.1) as a
    stand-in for the instrumental scale when a dedicated Vega ZP is unavailable.
    Prefer empirical ``median(m_AB - m_Vega)`` from recovered stars when both
    are measured.
    """
    if frame.photflam is None or frame.zp_ab is None:
        return None
    try:
        zp_st = -2.5 * math.log10(float(frame.photflam)) - 21.1
        return float(frame.zp_ab - zp_st)
    except (ValueError, OverflowError):
        return None


def write_ast_products(
    result: AstAnalysisResult,
    outdir: PathLike,
    *,
    prefix: str = 'ast',
) -> dict[str, Path]:
    """Write JSON summary + completeness CSV for one analysis result."""
    root = _as_path(outdir)
    root.mkdir(parents=True, exist_ok=True)
    summary_path = root / f'{prefix}_{result.camera}_{result.filter}_summary.json'.lower()
    csv_path = root / f'{prefix}_{result.camera}_{result.filter}_completeness.csv'.lower()
    floor_path = root / f'{prefix}_{result.camera}_{result.filter}_error_floor.json'.lower()

    summary = {
        'camera': result.camera,
        'filter': result.filter,
        'n_injected': result.n_injected,
        'n_recovered_raw': result.n_recovered_raw,
        'n_recovered_gst': result.n_recovered_gst,
        'mag_50_raw': result.mag_50_raw,
        'mag_80_raw': result.mag_80_raw,
        'mag_50_gst': result.mag_50_gst,
        'mag_80_gst': result.mag_80_gst,
        'mag_50_ab_gst': result.mag_50_ab_gst,
        'mag_80_ab_gst': result.mag_80_ab_gst,
        'ab_vega_offset': result.ab_vega_offset,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')

    with csv_path.open('w') as fh:
        fh.write(
            'mag_lo,mag_hi,mag_mid,n_inj,n_raw,n_gst,c_raw,c_gst,'
            'bias,scatter_nmad,magerr_med\n'
        )
        for b in result.completeness:
            fh.write(
                f'{b.mag_lo:.4f},{b.mag_hi:.4f},{b.mag_mid:.4f},'
                f'{b.n_inj},{b.n_raw},{b.n_gst},{b.c_raw:.4f},{b.c_gst:.4f},'
                f'{b.bias},{b.scatter_nmad},{b.magerr_med}\n'
            )

    paths = {'summary': summary_path, 'completeness_csv': csv_path}
    if result.error_floor is not None:
        floor_path.write_text(json.dumps(asdict(result.error_floor), indent=2) + '\n')
        paths['error_floor'] = floor_path
    return paths


def plot_ast_diagnostics(
    result: AstAnalysisResult,
    outfile: PathLike,
    *,
    pulls: tuple[np.ndarray, np.ndarray] | None = None,
) -> Path | None:
    """
    Plot completeness and optional pull distribution vs magnitude.

    Returns None when matplotlib is unavailable.
    """
    try:
        import matplotlib

        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning('matplotlib unavailable for AST plots: %s', exc)
        return None

    out = _as_path(outfile)
    out.parent.mkdir(parents=True, exist_ok=True)
    bins = result.completeness
    if not bins:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    mids = [b.mag_mid for b in bins]
    axes[0].plot(mids, [b.c_raw for b in bins], 'o-', label='raw', ms=3)
    axes[0].plot(mids, [b.c_gst for b in bins], 's-', label='GST', ms=3)
    axes[0].axhline(0.5, color='0.5', ls='--', lw=0.8)
    axes[0].axhline(0.8, color='0.5', ls=':', lw=0.8)
    axes[0].set_xlabel('Input mag (Vega)')
    axes[0].set_ylabel('Completeness')
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(loc='lower left', fontsize=8)
    axes[0].set_title(f'{result.camera} {result.filter}')

    if pulls is not None:
        mag_in, pull = pulls
        ok = np.isfinite(mag_in) & np.isfinite(pull)
        axes[1].scatter(mag_in[ok], pull[ok], s=4, alpha=0.3, edgecolors='none')
        axes[1].axhline(0.0, color='k', lw=0.8)
        axes[1].axhline(1.0, color='0.5', ls='--', lw=0.8)
        axes[1].axhline(-1.0, color='0.5', ls='--', lw=0.8)
        axes[1].set_ylabel('(m_out - m_in) / sigma')
    else:
        axes[1].plot(mids, [b.bias for b in bins], 'o-', label='bias', ms=3)
        axes[1].plot(mids, [b.scatter_nmad for b in bins], 's-', label='NMAD', ms=3)
        axes[1].legend(loc='best', fontsize=8)
        axes[1].set_ylabel('mag')
    axes[1].set_xlabel('Input mag (Vega)')
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def prepare_ast_workdir(
    science_outdir: PathLike,
    ast_outdir: PathLike,
    *,
    phot_out: str | None = None,
    param_file: str = 'dolphot.param',
    fake_stars: str = 'fakelist.txt',
    fake_out: str = 'ast.fake',
    fake_match: float = 3.0,
    symlink_frames: bool = True,
) -> dict[str, Path]:
    """
    Stage an AST working directory beside a finished science DOLPHOT run.

    Symlinks (or copies) FITS frames and science photometry products so
    ``UsePhot`` can reuse alignment / PSF / apcor, then writes
    ``dolphot_ast.param``.
    """
    src = _as_path(science_outdir)
    dst = _as_path(ast_outdir)
    dst.mkdir(parents=True, exist_ok=True)
    phot_name = phot_out or f'{src.name}.phot'

    # Link / copy essential products (skip bulky *.res.fits residuals).
    patterns = [
        phot_name,
        f'{phot_name}.columns',
        f'{phot_name}.info',
        f'{phot_name}.apcor',
        f'{phot_name}.psfs',
        f'{phot_name}.align',
        f'{phot_name}.*.psf.fits',
        param_file,
    ]
    linked: list[Path] = []
    for pattern in patterns:
        for path in sorted(src.glob(pattern)):
            if path.name.endswith('.res.fits'):
                continue
            target = dst / path.name
            if target.exists() or target.is_symlink():
                continue
            if symlink_frames:
                os.symlink(path.resolve(), target)
            else:
                shutil.copy2(path, target)
            linked.append(target)
    # Science + sky frames (and coadd ref), but not residual cubes.
    for path in sorted(src.glob('*.fits')):
        name = path.name
        if name.endswith('.res.fits'):
            continue
        if '.phot.' in name and name.endswith('.psf.fits'):
            continue  # already linked above
        target = dst / name
        if target.exists() or target.is_symlink():
            continue
        if symlink_frames:
            os.symlink(path.resolve(), target)
        else:
            shutil.copy2(path, target)
        linked.append(target)

    cfg = AstParamConfig(
        fake_stars=fake_stars,
        fake_out=fake_out,
        fake_match=fake_match,
        use_phot=phot_name,
    )
    ast_param = write_ast_paramfile(src / param_file, dst / 'dolphot_ast.param', config=cfg)
    return {
        'outdir': dst,
        'param': ast_param,
        'phot': dst / phot_name,
        'fake_stars': dst / fake_stars,
        'fake_out': dst / fake_out,
    }


def apply_error_floor_to_sigma(
    sigma_dolphot: np.ndarray,
    floor: ErrorFloorFit,
) -> np.ndarray:
    """Vectorized ``sigma_true`` from a fitted error floor."""
    s = np.asarray(sigma_dolphot, dtype=float)
    out = np.full(s.shape, np.nan, dtype=float)
    ok = np.isfinite(s) & (s >= 0.0)
    out[ok] = np.sqrt((floor.a * s[ok]) ** 2 + floor.sigma_0**2)
    return out


def load_error_floor(path: PathLike) -> ErrorFloorFit:
    """Load an :class:`ErrorFloorFit` written by :func:`write_ast_products`."""
    data = json.loads(_as_path(path).read_text())
    return ErrorFloorFit(
        a=float(data['a']),
        sigma_0=float(data['sigma_0']),
        n_stars=int(data.get('n_stars', 0)),
        camera=str(data.get('camera') or ''),
        filter=str(data.get('filter') or ''),
        crowd_lo=float(data.get('crowd_lo', 0.0)),
        crowd_hi=float(data.get('crowd_hi', 99.0)),
        sigma0_by_mag=list(data.get('sigma0_by_mag') or []),
    )


def load_ast_summary(path: PathLike) -> dict[str, object]:
    """Load a JSON summary from :func:`write_ast_products`."""
    return json.loads(_as_path(path).read_text())


def lookup_error_floor(
    floors: Sequence[ErrorFloorFit],
    camera: str,
    filter: str,
) -> Optional[ErrorFloorFit]:
    """Return the floor matching *camera*/*filter* (case-insensitive)."""
    cam = str(camera or '').upper()
    filt = str(filter or '').upper()
    for floor in floors:
        if floor.camera.upper() == cam and floor.filter.upper() == filt:
            return floor
    return None


def calibrate_magerr(
    magerr: np.ndarray | float,
    floor: ErrorFloorFit | None,
    *,
    mag: np.ndarray | float | None = None,
) -> np.ndarray:
    """
    Inflate DOLPHOT magerr with an AST error floor (PHAT / Dolphin 2016).

    ``sigma_true^2 = (a * sigma_dol)^2 + sigma_0^2``. When *mag* is given and
    the floor carries ``sigma0_by_mag`` bins, ``sigma_0`` is taken from the
    matching magnitude bin.
    """
    s = np.atleast_1d(np.asarray(magerr, dtype=float)).astype(float, copy=True)
    if floor is None:
        return s
    a = float(floor.a)
    s0 = float(floor.sigma_0)
    if mag is not None and floor.sigma0_by_mag:
        m = np.atleast_1d(np.asarray(mag, dtype=float))
        s0_arr = np.full(s.shape, s0, dtype=float)
        for bin_ in floor.sigma0_by_mag:
            lo = float(bin_['mag_lo'])
            hi = float(bin_['mag_hi'])
            sel = np.isfinite(m) & (m >= lo) & (m < hi)
            s0_arr[sel] = float(bin_['sigma_0'])
        ok = np.isfinite(s) & (s >= 0.0)
        out = np.full(s.shape, np.nan, dtype=float)
        out[ok] = np.sqrt((a * s[ok]) ** 2 + s0_arr[ok] ** 2)
        return out
    return apply_error_floor_to_sigma(s, floor)


def limiting_mag_from_completeness(
    bins: Sequence[CompletenessBin],
    fraction: float = 0.5,
    *,
    use_gst: bool = True,
    ab_vega_offset: float | None = None,
) -> Optional[float]:
    """
    Survey limiting magnitude at completeness *fraction* (default 50%).

    PHAT quotes 50% completeness limits from ASTs as the practical depth.
    Optional *ab_vega_offset* converts Vega -> AB.
    """
    lim = completeness_limit(bins, fraction, use_gst=use_gst)
    if lim is None:
        return None
    if ab_vega_offset is not None and np.isfinite(float(ab_vega_offset)):
        return float(lim + float(ab_vega_offset))
    return float(lim)


def snr_threshold_limit_abmag(
    mag_ab: float,
    snr: float,
    *,
    snr_min: float = 4.0,
) -> float:
    """
    AB magnitude at *snr_min* given a measured (mag, snr) pair.

    Uses ``m_lim = m + 2.5 log10(SNR / SNR_min)`` so a sub-threshold detection
    maps to the magnitude where the same noise would yield *snr_min*
    (Williams+2014 / DOLPHOT SNR definition).
    """
    if not (
        np.isfinite(mag_ab)
        and np.isfinite(snr)
        and snr > 0.0
        and snr_min > 0.0
        and mag_ab < _MAG_INVALID
    ):
        return float('nan')
    return float(mag_ab + 2.5 * math.log10(float(snr) / float(snr_min)))


def per_image_detection_and_limit(
    mag_ab: float,
    magerr: float,
    snr: float,
    flag: int,
    *,
    snr_min: float = 4.0,
    max_flag: int = 7,
    ast_limit_ab: float | None = None,
    error_floor: ErrorFloorFit | None = None,
) -> dict[str, float | bool]:
    """
    Classify one per-image measurement and attach a limiting magnitude.

    Detected (GST-like): finite mag/magerr, ``SNR >= snr_min``, flag OK.
    Limiting magnitudes are assigned only for true non-detections
    (``SNR < snr_min`` or no usable photometry), not for high-SNR measurements
    rejected by quality flags. Off-chip rows (DOLPHOT flag 9) get no limit.

    Limit sources, in order:
    1. SNR-threshold extrapolation from the measured (mag, snr) when usable
    2. AST 50% completeness limit for that camera/filter (*ast_limit_ab*)
    When both exist, the brighter (shallower) value is kept as a conservative
    upper limit.

    Detected rows also return ``magerr_cal`` with the AST error floor applied
    (Dolphin 2016 / PHAT rms inflation).
    """
    mag_ok = np.isfinite(mag_ab) and mag_ab < _MAG_INVALID
    err_ok = (
        np.isfinite(magerr)
        and magerr > 0.0
        and magerr < _MAGERR_INVALID
    )
    snr_ok = np.isfinite(snr) and snr > 0.0
    flag_i = int(flag)
    # DOLPHOT flag 9 = off chip / not photometered.
    off_chip = flag_i == 9
    flag_ok = flag_i <= int(max_flag)
    above_thresh = bool(
        mag_ok and err_ok and snr_ok and snr >= float(snr_min)
    )
    detected = bool(above_thresh and flag_ok)

    magerr_cal = float('nan')
    if err_ok:
        cal = calibrate_magerr(magerr, error_floor, mag=mag_ab if mag_ok else None)
        magerr_cal = float(np.asarray(cal).ravel()[0])

    # True non-detection: not above SNR threshold (ignore quality-flag rejects).
    needs_limit = (not above_thresh) and (not off_chip)
    mag_limit = float('nan')
    if needs_limit:
        snr_lim = float('nan')
        if mag_ok and snr_ok and snr < float(snr_min):
            snr_lim = snr_threshold_limit_abmag(
                float(mag_ab), float(snr), snr_min=float(snr_min)
            )
        ast_lim = (
            float(ast_limit_ab)
            if ast_limit_ab is not None and np.isfinite(float(ast_limit_ab))
            else float('nan')
        )
        if np.isfinite(snr_lim) and np.isfinite(ast_lim):
            mag_limit = float(min(snr_lim, ast_lim))
        elif np.isfinite(snr_lim):
            mag_limit = snr_lim
        elif np.isfinite(ast_lim):
            mag_limit = ast_lim

    return {
        'detected': detected,
        'mag': float(mag_ab) if detected else float('nan'),
        'magerr': float(magerr) if detected and err_ok else float('nan'),
        'magerr_cal': magerr_cal if detected else float('nan'),
        'mag_limit': mag_limit,
        'snr': float(snr) if snr_ok else float('nan'),
        'flag': float(flag_i),
        'off_chip': bool(off_chip),
        'above_thresh': bool(above_thresh),
    }


def apply_ast_calibration_to_measurements(
    table,
    *,
    floors: Sequence[ErrorFloorFit] | None = None,
    limits_ab: Mapping[tuple[str, str], float] | None = None,
    snr_min: float = 4.0,
    max_flag: int = 7,
):
    """
    Add AST-calibrated errors and per-frame limits to a measurements table.

    Expects columns ``instrument``, ``filter``, ``mag``, ``magerr``, ``snr``,
    ``flag`` (as from :func:`source_image_photometry`). Appends ``detected``,
    ``magerr_cal``, ``mag_limit``.
    """
    from astropy.table import Table

    if not isinstance(table, Table):
        raise TypeError('table must be an astropy Table')
    out = table.copy()
    n = len(out)
    detected = np.zeros(n, dtype=bool)
    magerr_cal = np.full(n, np.nan, dtype=float)
    mag_limit = np.full(n, np.nan, dtype=float)
    off_chip = np.zeros(n, dtype=bool)
    above_thresh = np.zeros(n, dtype=bool)
    floor_list = list(floors or [])
    lim_map = {
        (str(k[0]).upper(), str(k[1]).upper()): float(v)
        for k, v in (limits_ab or {}).items()
    }
    for i in range(n):
        cam = str(out['instrument'][i] or '')
        filt = str(out['filter'][i] or '')
        floor = lookup_error_floor(floor_list, cam, filt)
        ast_lim = lim_map.get((cam.upper(), filt.upper()))
        row = per_image_detection_and_limit(
            float(out['mag'][i]),
            float(out['magerr'][i]),
            float(out['snr'][i]),
            int(out['flag'][i]) if np.isfinite(out['flag'][i]) else 99,
            snr_min=float(snr_min),
            max_flag=int(max_flag),
            ast_limit_ab=ast_lim,
            error_floor=floor,
        )
        detected[i] = bool(row['detected'])
        magerr_cal[i] = float(row['magerr_cal'])
        mag_limit[i] = float(row['mag_limit'])
        off_chip[i] = bool(row.get('off_chip', False))
        above_thresh[i] = bool(row.get('above_thresh', False))
    out['detected'] = detected
    out['magerr_cal'] = magerr_cal
    out['mag_limit'] = mag_limit
    out['off_chip'] = off_chip
    out['above_thresh'] = above_thresh
    return out


def collect_ast_calibration_maps(
    products_dir: PathLike,
) -> tuple[list[ErrorFloorFit], dict[tuple[str, str], float]]:
    """
    Load all ``*_error_floor.json`` / ``*_summary.json`` under *products_dir*.

    Returns floors and a map ``(camera, filter) -> mag_50_ab_gst`` (falls back
    to Vega ``mag_50_gst`` when AB is absent).
    """
    root = _as_path(products_dir)
    floors: list[ErrorFloorFit] = []
    limits: dict[tuple[str, str], float] = {}
    for path in sorted(root.glob('*_error_floor.json')):
        try:
            floors.append(load_error_floor(path))
        except Exception as exc:
            logger.warning('skip error floor %s: %s', path.name, exc)
    for path in sorted(root.glob('*_summary.json')):
        try:
            summary = load_ast_summary(path)
        except Exception as exc:
            logger.warning('skip summary %s: %s', path.name, exc)
            continue
        cam = str(summary.get('camera') or '').upper()
        filt = str(summary.get('filter') or '').upper()
        n_gst = int(summary.get('n_recovered_gst') or 0)
        if n_gst <= 0:
            # No AST recoveries -- completeness limit is undefined / bogus.
            continue
        lim = summary.get('mag_50_ab_gst')
        if lim is None or not np.isfinite(float(lim)):
            lim = summary.get('mag_50_gst')
        if cam and filt and lim is not None and np.isfinite(float(lim)):
            limits[(cam, filt)] = float(lim)
    return floors, limits
