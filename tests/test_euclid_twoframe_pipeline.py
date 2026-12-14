"""Two downloaded Euclid VIS frames through the downstream stages.

The two helpers below run in the default suite. The align, mosaic,
DOLPHOT, and catalog tests are marked ``slow``: they need the on-disk
VIS frames and take a few minutes. The default ``pytest`` run deselects
them. To run them::

    conda activate st123
    python -m pytest -m slow tests/test_euclid_twoframe_pipeline.py -v --tb=short

Frames shorter than a full VIS MEF (truncated downloads) are ignored.
The work tree defaults to ``/data/ckilpatrick/euclid_twoframe`` and only
symlinks the two chosen files; it does not write into ``survey_validate``.
The stamp is 2 arcmin so DOLPHOT sees the detectors that cover the
target instead of every quadrant in the MEF.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import pytest
from astropy.io import fits

from st123.datamodels.euclid.vis import EuclidVISDataModel
from st123.stages.alignment.euclid_align import EUCLID_PIXEL_SCALE_ARCSEC

# Euclid Deep Field North cone used by survey_validate.sh.
RA = 269.733
DEC = 66.017
# --stamp-size is arcsec. 120 arcsec = 2 arcmin.
STAMP_ARCSEC = 120
STAMP_ARCMIN = STAMP_ARCSEC / 60.0
VIS_L3_COADD = EuclidVISDataModel.l3_coadd_basename(0, 0, 'VIS')
VIS_L3_STEM = VIS_L3_COADD[: -len('.fits')]
# Complete VIS DET MEFs are ~7.32 GB. Shorter files are truncated downloads.
MIN_COMPLETE_BYTES = 7_000_000_000
DOWNLOAD_ROOT = Path(
    os.environ.get(
        'ST123_EUCLID_DOWNLOAD',
        '/data/ckilpatrick/survey_validate/download/Euclid',
    )
)
WORK_ROOT = Path(
    os.environ.get('ST123_EUCLID_TWOFRAME_BASE', '/data/ckilpatrick/euclid_twoframe')
)
SURVEY_ROOT = Path('/data/ckilpatrick/survey_validate')
NCORES = '4'


def complete_euclid_frames(
    root: Path,
    *,
    n: int = 2,
    min_bytes: int = MIN_COMPLETE_BYTES,
) -> list[Path]:
    """Return up to *n* Euclid FITS files that finished downloading.

    A sibling ``*.fits.part`` means the download is still writing that
    product. Files under *min_bytes* are the truncated VIS products the
    archive sometimes closes early.
    """
    root = Path(root)
    if n < 1 or not root.is_dir():
        return []
    found: list[Path] = []
    for path in sorted(root.rglob('*.fits')):
        if not path.is_file():
            continue
        if path.name.startswith('.') or path.name.lower().endswith('.sky.fits'):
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


def _stamp_naxis() -> int:
    scale = EUCLID_PIXEL_SCALE_ARCSEC['VIS']
    return max(1, int(math.ceil(STAMP_ARCMIN * 60.0 / scale)))


def prepare_twoframe_project(base: Path, frames: list[Path]) -> Path:
    """Symlink *frames* under *base*/download/Euclid and drop stale inputs."""
    if len(frames) < 2:
        raise ValueError('need two Euclid frames')
    base = Path(base).expanduser().resolve()
    survey = SURVEY_ROOT.resolve()
    if base == survey or survey in base.parents:
        raise RuntimeError(
            f'refusing to stage the two-frame test inside {survey}'
        )
    resolved = [Path(p).expanduser().resolve() for p in frames]
    manifest = {
        'frames': [str(p) for p in resolved],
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
    raw = base / 'reduction' / 'raw_euclid'
    if raw.exists():
        shutil.rmtree(raw)
    keep = {p.name for p in resolved}
    jhat = base / 'reduction' / 'jhat_euclid'
    if jhat.is_dir():
        for path in jhat.glob('*.fits'):
            if path.name not in keep:
                path.unlink()
    download = base / 'download' / 'Euclid' / 'VIS'
    download.mkdir(parents=True, exist_ok=True)
    wanted = set(resolved)
    for path in list(download.rglob('*.fits')):
        try:
            current = path.resolve()
        except OSError:
            current = None
        if path.name not in keep or current not in wanted:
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
    frames = complete_euclid_frames(DOWNLOAD_ROOT, n=2)
    if len(frames) < 2:
        pytest.skip(
            f'need two complete Euclid frames under {DOWNLOAD_ROOT}'
        )
    return prepare_twoframe_project(WORK_ROOT, frames)


@pytest.fixture(scope='module')
def aligned(twoframe_project: Path) -> Path:
    from st123.scripts.align import main as align_main

    rc = align_main(
        [
            *_stage_base_args(twoframe_project),
            '--telescope',
            'euclid',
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
            'euclid',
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
            'euclid',
        ]
    )
    assert rc == 0, f'dolphot-prep exited {rc}'
    return mosaicked


@pytest.fixture(scope='module')
def photometered(prepped: Path) -> Path:
    from st123.scripts.run_dolphot import main as run_main

    # run-dolphot invokes dolphot with cwd = the staging directory, not
    # the st123 repo root.
    rc = run_main(
        [
            '--base-dir',
            str(prepped),
            '--instruments',
            'euclid',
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
            'euclid',
            '--force',
            '-v',
        ]
    )
    assert rc == 0, f'dolphot-hdf5 exited {rc}'
    return photometered


def test_complete_euclid_frames_skips_short_and_partial(tmp_path: Path):
    short = tmp_path / 'short.fits'
    short.write_bytes(b'0' * 20)
    partial = tmp_path / 'partial.fits'
    partial.write_bytes(b'1' * 50)
    Path(str(partial) + '.part').write_bytes(b'x')
    full_a = tmp_path / 'b_full.fits'
    full_b = tmp_path / 'a_full.fits'
    full_a.write_bytes(b'2' * 40)
    full_b.write_bytes(b'3' * 40)
    picked = complete_euclid_frames(tmp_path, n=2, min_bytes=30)
    assert [p.name for p in picked] == ['a_full.fits', 'b_full.fits']


def test_prepare_twoframe_project_symlinks_only_the_pair(tmp_path: Path):
    src = tmp_path / 'src'
    src.mkdir()
    frames = []
    for name in ('frame_a.fits', 'frame_b.fits'):
        path = src / name
        path.write_bytes(b'fits')
        frames.append(path)
    extra = src / 'frame_c.fits'
    extra.write_bytes(b'nope')
    base = tmp_path / 'work'
    prepare_twoframe_project(base, frames)
    # A leftover third link must not survive a second prepare.
    stray = base / 'download' / 'Euclid' / 'VIS' / extra.name
    stray.symlink_to(extra)
    prepare_twoframe_project(base, frames)
    linked = sorted((base / 'download' / 'Euclid').rglob('*.fits'))
    assert [p.name for p in linked] == ['frame_a.fits', 'frame_b.fits']
    by_name = {p.name: p for p in linked}
    for src in frames:
        link = by_name[src.name]
        assert link.is_symlink()
        assert link.resolve() == src.resolve()
    manifest = json.loads((base / 'twoframe_manifest.json').read_text())
    assert manifest['stamp_arcsec'] == STAMP_ARCSEC
    assert len(manifest['frames']) == 2


@pytest.mark.slow
def test_align_anchors_both_frames(aligned: Path):
    jhat = aligned / 'reduction' / 'jhat_euclid'
    fits_files = sorted(
        p for p in jhat.glob('*.fits') if not p.name.lower().endswith('.sky.fits')
    )
    assert len(fits_files) == 2
    assert all(p.stat().st_size >= MIN_COMPLETE_BYTES for p in fits_files)
    graph_path = aligned / 'reduction' / 'alignment_graph.json'
    assert graph_path.is_file()
    graph = json.loads(graph_path.read_text())
    edges = [
        e for e in graph.get('edges', []) if e.get('method') == 'euclid_gaia'
    ]
    assert len(edges) == 2
    for edge in edges:
        assert edge['locked'] is True
        assert int(edge.get('n_match') or 0) >= 5


@pytest.mark.slow
def test_mosaic_writes_vis_coadd(mosaicked: Path):
    ref = mosaicked / 'reduction' / 'reference' / 'group_0' / 'ref_0'
    coadd = ref / VIS_L3_COADD
    wht = ref / f'wht_{VIS_L3_COADD}'
    assert coadd.is_file() and wht.is_file()
    naxis = _stamp_naxis()
    with fits.open(coadd) as hdul:
        data = hdul[0].data
        hdr = hdul[0].header
        assert data.shape == (naxis, naxis)
        assert int(hdr['NFRAMES']) == 2
        assert hdr['FILTER'] == 'VIS'
    with fits.open(wht) as hdul:
        weight = hdul[0].data
    covered = int((weight > 0).sum())
    assert covered > 0.05 * weight.size
    ledger = json.loads((ref / 'box.json').read_text())
    assert abs(float(ledger['stamp_arcmin']) - STAMP_ARCMIN) < 1e-6
    assert abs(float(ledger['center']['ra']) - RA) < 1e-6


@pytest.mark.slow
def test_dolphot_prep_keeps_stamp_chips(prepped: Path):
    out = prepped / 'dolphot' / 'euclid_0_0'
    param = (out / 'dolphot.param').read_text().splitlines()
    assert f'img0_file = {VIS_L3_STEM}' in param
    assert 'UseWCS = 2' in param
    nimg = [line for line in param if line.startswith('Nimg')]
    assert nimg and int(nimg[0].split('=')[1]) >= 2
    chips = sorted(out.glob('*.chip*.fits'))
    assert len(chips) >= 2
    # The multi-GB MEF is only an intermediate and must not remain.
    leftovers = [
        p.name
        for p in out.glob('EUC_*.fits')
        if '.chip' not in p.name and not p.name.lower().endswith('.sky.fits')
    ]
    assert leftovers == []
    stems = {
        p.name[:-5]
        for p in (prepped / 'reduction' / 'jhat_euclid').glob('EUC_*.fits')
    }
    for stem in stems:
        assert list(out.glob(f'{stem}.chip*.fits'))


@pytest.mark.slow
def test_dolphot_run_writes_phot(photometered: Path):
    out = photometered / 'dolphot' / 'euclid_0_0'
    phot = out / 'euclid_0_0.phot'
    columns = out / 'euclid_0_0.phot.columns'
    assert phot.is_file() and phot.stat().st_size > 0
    assert columns.is_file()
    assert 'Signal-to-noise' in columns.read_text(errors='replace')
    assert 'Object type' in columns.read_text(errors='replace')


@pytest.mark.slow
def test_combine_catalog_has_stellar_mags(combined: Path):
    from st123.stages.photometry.catalog_check import check_dolphot_point_sources
    from st123.stages.photometry.dolphot_catalog_hdf5 import (
        read_dolphot_catalog_hdf5,
    )

    out = combined / 'dolphot' / 'euclid_0_0'
    phot = out / 'euclid_0_0.phot'
    h5 = out / 'euclid_0_0.h5'
    assert h5.is_file()
    table = read_dolphot_catalog_hdf5(h5)
    assert len(table) > 0
    report = check_dolphot_point_sources(phot, min_stars=5)
    assert report['ok'], report
    assert 12.0 <= report['median_mag'] <= 28.0
