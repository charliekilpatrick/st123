"""Two Roman WFI level-2 calibrated frames through the downstream stages.

Fast tests (frame selection and the symlink layout) run in the default
suite. Align, mosaic, DOLPHOT, and the HDF5 catalog combine are marked
``slow``. They need the two overlapping F146 L2 files under
``/data/ckilpatrick/roman_l2`` (WFI03, about 200 MB each)::

    r0103301003001001001_0001_wfi03_f146_cal.asdf
    r0103403003001001001_0001_wfi03_f146_cal.asdf

Those are the public MAST products whose footprints overlap. Run::

    conda activate st123
    python -m pytest -m slow tests/test_roman_twoframe_pipeline.py -v --tb=short

The stamp is 2 arcmin at the midpoint of the two detector centers.
``img0`` is a native SCA (``romanmaskfits``), not the mosaic coadd.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import pytest
from astropy.io import fits

from st123.datamodels.roman.wfi import RomanWFIDataModel
from st123.stages.alignment.roman_align import ROMAN_PIXEL_SCALE_ARCSEC
from st123.stages.download.roman import is_roman_cal_filename

# Midpoint of the two WFI03 F146 exposures downloaded from MAST.
RA = 268.92365
DEC = 65.53545
STAMP_ARCSEC = 120
STAMP_ARCMIN = STAMP_ARCSEC / 60.0
MIN_COMPLETE_BYTES = 50_000_000
PAIR = (
    'r0103301003001001001_0001_wfi03_f146_cal.asdf',
    'r0103403003001001001_0001_wfi03_f146_cal.asdf',
)
DOWNLOAD_ROOT = Path(
    os.environ.get('ST123_ROMAN_DOWNLOAD', '/data/ckilpatrick/roman_l2')
)
WORK_ROOT = Path(
    os.environ.get('ST123_ROMAN_TWOFRAME_BASE', '/data/ckilpatrick/roman_twoframe')
)
SURVEY_ROOT = Path('/data/ckilpatrick/survey_validate')
NCORES = '4'


def complete_roman_frames(
    root: Path,
    *,
    n: int = 2,
    min_bytes: int = MIN_COMPLETE_BYTES,
) -> list[Path]:
    """Return up to *n* finished Roman L2 calibrated images.

    Keeps ``*_cal.asdf`` / ``*_cal.fits`` imaging products. Grism and prism
    files are dropped. A sibling ``*.part`` means the download is still open.
    """
    root = Path(root)
    if n < 1 or not root.is_dir():
        return []
    found: list[Path] = []
    patterns = ('*.asdf', '*.fits')
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(root.rglob(pattern))
    for path in sorted(paths):
        if not path.is_file():
            continue
        if path.name.startswith('.') or path.name.lower().endswith('.sky.fits'):
            continue
        if not is_roman_cal_filename(path.name):
            continue
        if Path(str(path) + '.part').exists():
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size < int(min_bytes):
            continue
        found.append(path)
        if len(found) >= n:
            break
    return found


def select_roman_pair(root: Path) -> list[Path]:
    """Prefer the known overlapping WFI03 pair when both files are present."""
    frames = complete_roman_frames(root, n=10_000)
    by_name = {path.name: path for path in frames}
    if all(name in by_name for name in PAIR):
        return [by_name[name] for name in PAIR]
    return frames[:2]


def _jhat_name(src: Path) -> str:
    name = src.name
    if name.lower().endswith('.asdf'):
        return name[: -len('.asdf')] + '.fits'
    return name


def _stamp_naxis() -> int:
    return max(1, int(math.ceil(STAMP_ARCMIN * 60.0 / ROMAN_PIXEL_SCALE_ARCSEC)))


def prepare_twoframe_project(base: Path, frames: list[Path]) -> Path:
    """Symlink *frames* under *base*/download/Roman and drop stale inputs."""
    if len(frames) < 2:
        raise ValueError('need two Roman frames')
    base = Path(base).expanduser().resolve()
    survey = SURVEY_ROOT.resolve()
    if base == survey or survey in base.parents:
        raise RuntimeError(
            f'refusing to stage the two-frame test inside {survey}'
        )
    resolved = [Path(frame).expanduser().resolve() for frame in frames]
    manifest = {
        'frames': [str(path) for path in resolved],
        'ra': RA,
        'dec': DEC,
        'stamp_arcsec': STAMP_ARCSEC,
    }
    man_path = base / 'twoframe_manifest.json'
    previous = None
    if man_path.is_file():
        try:
            previous = json.loads(man_path.read_text())
        except json.JSONDecodeError:
            previous = None
    base.mkdir(parents=True, exist_ok=True)
    if previous != manifest:
        for rel in ('reduction', 'dolphot'):
            stale = base / rel
            if stale.exists():
                shutil.rmtree(stale)
    raw = base / 'reduction' / 'raw_roman'
    if raw.exists():
        shutil.rmtree(raw)
    keep = {_jhat_name(path) for path in resolved}
    jhat = base / 'reduction' / 'jhat_roman'
    if jhat.is_dir():
        for path in jhat.glob('*.fits'):
            if path.name not in keep:
                path.unlink()
    download = base / 'download' / 'Roman' / 'WFI' / 'F146'
    download.mkdir(parents=True, exist_ok=True)
    wanted = set(resolved)
    names = {path.name for path in resolved}
    for path in list(download.rglob('*')):
        if not path.is_file() and not path.is_symlink():
            continue
        if path.suffix.lower() not in {'.fits', '.asdf'}:
            continue
        try:
            current = path.resolve()
        except OSError:
            current = None
        if path.name not in names or current not in wanted:
            path.unlink()
    for src in resolved:
        dest = download / src.name
        if dest.is_symlink() or dest.exists():
            if dest.is_symlink() and dest.resolve() == src:
                continue
            dest.unlink()
        dest.symlink_to(src)
    man_path.write_text(json.dumps(manifest, indent=2) + '\n')
    return base


def _stage_base_args(base: Path) -> list[str]:
    return [
        '--base-dir',
        str(base),
        '--ra',
        str(RA),
        '--dec',
        str(DEC),
        '--ncores',
        NCORES,
        '-v',
    ]


@pytest.fixture(scope='module')
def twoframe_project() -> Path:
    frames = select_roman_pair(DOWNLOAD_ROOT)
    if len(frames) < 2:
        pytest.skip(f'need two Roman L2 cal files under {DOWNLOAD_ROOT}')
    return prepare_twoframe_project(WORK_ROOT, frames)


@pytest.fixture(scope='module')
def aligned(twoframe_project: Path) -> Path:
    from st123.scripts.align import main as align_main

    rc = align_main(
        [
            *_stage_base_args(twoframe_project),
            '--telescope',
            'roman',
            '--stamp-size',
            str(STAMP_ARCSEC),
        ]
    )
    assert rc == 0, f'align exited {rc}'
    return twoframe_project


@pytest.fixture(scope='module')
def mosaicked(aligned: Path) -> Path:
    from st123.scripts.mosaic import main as mosaic_main

    rc = mosaic_main(
        [
            *_stage_base_args(aligned),
            '--telescope',
            'roman',
            '--stamp-size',
            str(STAMP_ARCSEC),
        ]
    )
    assert rc == 0, f'mosaic exited {rc}'
    return aligned


@pytest.fixture(scope='module')
def prepped(mosaicked: Path) -> Path:
    from st123.scripts.dolphot import main as prep_main

    rc = prep_main(
        [
            *_stage_base_args(mosaicked),
            '--instruments',
            'roman',
        ]
    )
    assert rc == 0, f'dolphot-prep exited {rc}'
    return mosaicked


@pytest.fixture(scope='module')
def photometered(prepped: Path) -> Path:
    from st123.scripts.run_dolphot import main as run_main

    # run-dolphot invokes dolphot with cwd = the staging directory.
    rc = run_main(
        [
            '--base-dir',
            str(prepped),
            '--instruments',
            'roman',
            '--ncores',
            NCORES,
            '--no-write-dolphot-hdf5',
            '-v',
        ]
    )
    assert rc == 0, f'run-dolphot exited {rc}'
    return prepped


@pytest.fixture(scope='module')
def combined(photometered: Path) -> Path:
    from st123.scripts.dolphot_hdf5 import main as hdf5_main

    rc = hdf5_main(
        [
            '--base-dir',
            str(photometered),
            '--instruments',
            'roman',
            '--force',
            '-v',
        ]
    )
    assert rc == 0, f'dolphot-hdf5 exited {rc}'
    return photometered


def test_complete_roman_frames_keeps_cal_and_skips_partial(tmp_path: Path):
    short = tmp_path / 'r0_wfi01_f158_cal.asdf'
    short.write_bytes(b'0' * 10)
    grism = tmp_path / 'r9_wfi01_g150_cal.asdf'
    grism.write_bytes(b'1' * 40)
    partial = tmp_path / 'r8_wfi02_f158_cal.fits'
    partial.write_bytes(b'2' * 40)
    Path(str(partial) + '.part').write_bytes(b'x')
    full_b = tmp_path / 'r2_wfi03_f146_cal.asdf'
    full_a = tmp_path / 'r1_wfi03_f146_cal.fits'
    full_b.write_bytes(b'3' * 40)
    full_a.write_bytes(b'4' * 40)
    picked = complete_roman_frames(tmp_path, n=2, min_bytes=30)
    assert [path.name for path in picked] == [
        'r1_wfi03_f146_cal.fits',
        'r2_wfi03_f146_cal.asdf',
    ]
    assert RomanWFIDataModel.filter_from_filename(picked[0]) == 'F146'


def test_prepare_roman_project_symlinks_only_the_pair(tmp_path: Path):
    src = tmp_path / 'src'
    src.mkdir()
    frames = []
    for name in (
        'r0103301003001001001_0001_wfi03_f146_cal.asdf',
        'r0103403003001001001_0001_wfi03_f146_cal.asdf',
    ):
        path = src / name
        path.write_bytes(b'asdf')
        frames.append(path)
    base = tmp_path / 'work'
    prepare_twoframe_project(base, frames)
    stray_src = src / 'r0103303001001001001_0001_wfi01_f146_cal.asdf'
    stray_src.write_bytes(b'nope')
    stray = base / 'download' / 'Roman' / 'WFI' / 'F146' / stray_src.name
    stray.symlink_to(stray_src)
    prepare_twoframe_project(base, frames)
    linked = sorted((base / 'download' / 'Roman').rglob('*.asdf'))
    assert [path.name for path in linked] == list(PAIR)
    by_name = {path.name: path for path in linked}
    for frame in frames:
        link = by_name[frame.name]
        assert link.is_symlink()
        assert link.resolve() == frame.resolve()


@pytest.mark.slow
def test_align_anchors_both_frames(aligned: Path):
    jhat = aligned / 'reduction' / 'jhat_roman'
    fits_files = sorted(
        path for path in jhat.glob('*.fits')
        if not path.name.lower().endswith('.sky.fits')
    )
    assert len(fits_files) == 2
    assert all(path.stat().st_size >= MIN_COMPLETE_BYTES for path in fits_files)
    graph_path = aligned / 'reduction' / 'alignment_graph.json'
    assert graph_path.is_file()
    graph = json.loads(graph_path.read_text())
    edges = [
        edge for edge in graph.get('edges', [])
        if edge.get('method') == 'roman_gaia'
    ]
    assert len(edges) == 2
    for edge in edges:
        assert edge['locked'] is True
        assert int(edge.get('n_match') or 0) >= 5


@pytest.mark.slow
def test_mosaic_writes_wfi_coadd(mosaicked: Path):
    ref = mosaicked / 'reduction' / 'reference' / 'group_0' / 'ref_0'
    coadd_name = RomanWFIDataModel.l3_coadd_basename(0, 0, 'F146')
    coadd = ref / coadd_name
    wht = ref / f'wht_{coadd_name}'
    assert coadd.is_file() and wht.is_file()
    naxis = _stamp_naxis()
    with fits.open(coadd) as hdul:
        data = hdul[0].data
        hdr = hdul[0].header
        assert data.shape == (naxis, naxis)
        assert hdr['FILTER'] == 'F146'
        assert hdr['INSTRUME'] == 'WFI'
    with fits.open(wht) as hdul:
        weight = hdul[0].data
    assert int((weight > 0).sum()) > 0.05 * weight.size
    ledger = json.loads((ref / 'box.json').read_text())
    assert abs(float(ledger['stamp_arcmin']) - STAMP_ARCMIN) < 1e-6
    frames = ledger['coadds'][0]['frames']
    assert len(frames) == 2


@pytest.mark.slow
def test_dolphot_prep_writes_param(prepped: Path):
    out = prepped / 'dolphot' / 'roman_0_0'
    param = (out / 'dolphot.param').read_text().splitlines()
    assert 'UseWCS = 2' in param
    assert 'RomanVega = 0' in param
    nimg = [line for line in param if line.startswith('Nimg')]
    assert nimg and int(nimg[0].split('=')[1]) >= 1
    img0 = [line for line in param if line.startswith('img0_file')]
    assert img0 and 'wfi03_f146' in img0[0]
    science = [
        path for path in out.glob('*.fits')
        if '.sky.' not in path.name.lower() and not path.name.startswith('coadd_')
    ]
    assert len(science) >= 2


@pytest.mark.slow
def test_dolphot_run_writes_phot(photometered: Path):
    out = photometered / 'dolphot' / 'roman_0_0'
    phot = out / 'roman_0_0.phot'
    columns = out / 'roman_0_0.phot.columns'
    assert phot.is_file() and phot.stat().st_size > 0
    assert columns.is_file()
    text = columns.read_text(errors='replace')
    assert 'Signal-to-noise' in text
    assert 'Object type' in text


@pytest.mark.slow
def test_combine_catalog_has_stellar_mags(combined: Path):
    from st123.stages.photometry.catalog_check import check_dolphot_point_sources
    from st123.stages.photometry.dolphot_catalog_hdf5 import (
        read_dolphot_catalog_hdf5,
    )

    out = combined / 'dolphot' / 'roman_0_0'
    phot = out / 'roman_0_0.phot'
    h5 = out / 'roman_0_0.h5'
    assert h5.is_file()
    table = read_dolphot_catalog_hdf5(h5)
    assert len(table) > 0
    report = check_dolphot_point_sources(phot, min_stars=5)
    assert report['ok'], report
    assert 12.0 <= report['median_mag'] <= 28.0
