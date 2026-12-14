"""Euclid dolphot-prep: staging, mask/split/calcsky order, and param writing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from st123.datamodels import EuclidDataModel
from st123.datamodels.euclid.vis import EuclidVISDataModel
from st123.scripts import dolphot as dolphot_cli
from st123.scripts import run_dolphot as rd
from st123.stages.photometry import dolphot as dolphot_mod
from st123.stages.photometry import euclid_dolphot as ed

RA, DEC = 359.4575, -32.591111
VIS_L3_COADD = EuclidVISDataModel.l3_coadd_basename(0, 0, 'VIS')
VIS_L3_STEM = VIS_L3_COADD[: -len('.fits')]


def _wcs_cards(h, crval, scale_arcsec, n):
    h['CTYPE1'], h['CTYPE2'] = 'RA---TAN', 'DEC--TAN'
    h['CRVAL1'], h['CRVAL2'] = crval
    h['CRPIX1'] = h['CRPIX2'] = n / 2.0
    h['CDELT1'], h['CDELT2'] = -scale_arcsec / 3600.0, scale_arcsec / 3600.0


def _write_coadd(path: Path):
    n = 200
    hdu = fits.PrimaryHDU(np.ones((n, n), dtype=np.float32))
    _wcs_cards(hdu.header, (RA, DEC), 0.101, n)
    hdu.header['DOL_VIS'] = -1  # already euclidprocmosaic-processed
    hdu.writeto(path)


def _write_mef(path: Path, *, inst: str, filt: str | None):
    prim = fits.PrimaryHDU()
    prim.header['TELESCOP'] = 'Euclid'
    prim.header['INSTRUME'] = inst
    if filt:
        prim.header['FILTER'] = filt
    hdus = [prim]
    # DET11 sits on the target; DET12 is ~0.3 deg away (off the stamp).
    for det, crval in (('DET11', (RA, DEC)), ('DET12', (RA, DEC + 0.3))):
        hdu = fits.ImageHDU(np.ones((40, 40), dtype=np.float32), name=f'{det}.SCI')
        _wcs_cards(hdu.header, crval, 0.3, 40)
        hdus.append(hdu)
    fits.HDUList(hdus).writeto(path)


def _project(tmp_path: Path) -> Path:
    project = tmp_path / 'ngc7793'
    ref = project / 'reduction' / 'reference' / 'group_0' / 'ref_0'
    ref.mkdir(parents=True)
    _write_coadd(ref / VIS_L3_COADD)
    jhat = project / 'reduction' / 'jhat_euclid'
    jhat.mkdir()
    _write_mef(jhat / 'EUC_VIS_frame1.fits', inst='VIS', filt=None)
    _write_mef(jhat / 'EUC_NIR_frame2.fits', inst='NISP', filt='NIR_Y')
    return project


def _fake_runner(calls: list[tuple[str, str]]):
    def fake(cmd, *, cwd=None, **_kwargs):
        tool = Path(cmd[0]).name
        calls.append((tool, cmd[1]))
        if tool == 'splitgroups':
            src = Path(cwd) / cmd[1]
            stem = src.name[:-5]
            with fits.open(src) as hdul:
                for i, hdu in enumerate(hdul[1:], start=1):
                    fits.PrimaryHDU(hdu.data, header=hdu.header).writeto(
                        Path(cwd) / f'{stem}.chip{i}.fits'
                    )

    return fake


def test_prepare_euclid_frames_stages_copies_and_writes_param(tmp_path, monkeypatch):
    project = _project(tmp_path)
    src = project / 'reduction' / 'jhat_euclid' / 'EUC_VIS_frame1.fits'
    before = src.read_bytes()
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    calls: list[tuple[str, str]] = []
    fake = _fake_runner(calls)
    monkeypatch.setattr(ed, 'run_logged_subprocess', fake)
    monkeypatch.setattr(dolphot_mod, 'run_logged_subprocess', fake)

    out = project / 'dolphot' / 'euclid_0_0'
    rc = ed.prepare_euclid_frames(
        project, out, ncores=1, ra=RA, dec=DEC, dolphot_bin=bindir
    )
    assert rc == 0
    tools = [t for t, _ in calls]
    assert tools.count('vismask') == 1 and tools.count('nispmask') == 1
    assert tools.count('splitgroups') == 2
    # Only the on-stamp chip of each frame (+ the coadd) gets a sky map.
    assert tools.count('calcsky') == 3
    for mask, name in (('vismask', 'EUC_VIS_frame1.fits'), ('nispmask', 'EUC_NIR_frame2.fits')):
        assert calls.index((mask, name)) < calls.index(('splitgroups', name))
    assert tools.index('calcsky') > max(
        i for i, t in enumerate(tools) if t == 'splitgroups'
    )
    assert src.read_bytes() == before  # jhat input never mutated

    assert not list(out.glob('EUC_*frame?.fits'))  # intermediate MEF removed
    chips = sorted(p.name for p in out.glob('*.chip*.fits'))
    assert chips == ['EUC_NIR_frame2.chip1.fits', 'EUC_VIS_frame1.chip1.fits']

    lines = (out / 'dolphot.param').read_text().splitlines()
    assert 'Nimg = 2' in lines
    assert f'img0_file = {VIS_L3_STEM}' in lines
    assert 'img1_file = EUC_NIR_frame2.chip1' in lines
    assert 'img2_file = EUC_VIS_frame1.chip1' in lines
    assert 'UseWCS = 2' in lines and 'NISPvega = 0' in lines
    assert 'img1_raper = 2' in lines  # NISP per-image override
    assert 'img2_raper' not in ' '.join(lines)  # VIS uses the img_ default


def test_prepare_euclid_frames_dry_run_and_missing_coadd(tmp_path):
    project = _project(tmp_path)
    out = project / 'dolphot' / 'euclid_0_0'
    assert ed.prepare_euclid_frames(project, out, dry_run=True, ra=RA, dec=DEC) == 0
    assert not out.exists()
    (project / 'reduction' / 'reference' / 'group_0' / 'ref_0' / VIS_L3_COADD).unlink()
    assert ed.prepare_euclid_frames(project, out) == 1


def test_euclid_params_and_wiring(tmp_path):
    assert EuclidDataModel.DOLPHOT_BASE_PARAMS['UseWCS'] == '2'
    assert EuclidDataModel.DOLPHOT_BASE_PARAMS['NISPvega'] == '0'
    assert dolphot_mod.prepare_euclid_frames is ed.prepare_euclid_frames

    out = tmp_path / 'SN' / 'dolphot' / 'euclid_0_0'
    out.mkdir(parents=True)
    (out / 'dolphot.param').write_text('Nimg = 1\n')
    for inst in ('euclid', 'vis', 'nisp'):
        runs = rd.discover_dolphot_runs(tmp_path / 'SN', instrument=inst)
        assert [r.label for r in runs] == ['euclid_0_0']


def test_dolphot_prep_cli_euclid_dispatch(tmp_path, monkeypatch):
    seen = {}

    def fake_prepare_boxes(base_dir, **kwargs):
        seen.update(base_dir=base_dir, **kwargs)
        return 0

    monkeypatch.setattr(ed, 'prepare_euclid_mosaic_boxes', fake_prepare_boxes)
    rc = dolphot_cli.main(
        ['--base-dir', str(tmp_path), '--instruments', 'euclid', '--dry-run']
    )
    assert rc == 0
    assert seen['phot_outdir_root'] == tmp_path / 'dolphot'
    assert seen['outdir_prefix'] == 'euclid'
    assert seen['dry_run'] is True


def test_prepare_euclid_mosaic_boxes_stages_each_ref(tmp_path, monkeypatch):
    project = tmp_path / 'field'
    refs = []
    for box in (0, 1):
        ref = project / 'reduction' / 'reference' / 'group_0' / f'ref_{box}'
        ref.mkdir(parents=True)
        _write_coadd(ref / EuclidVISDataModel.l3_coadd_basename(0, box, 'VIS'))
        refs.append(ref)

    calls: list[tuple[Path, Path]] = []

    def fake_prepare(base_dir, outdir, **kwargs):
        calls.append((Path(kwargs['ref_dir']), Path(outdir)))
        return 0

    monkeypatch.setattr(ed, 'prepare_euclid_frames', fake_prepare)
    rc = ed.prepare_euclid_mosaic_boxes(project, dry_run=True)
    assert rc == 0
    assert [r for r, _ in calls] == refs
    assert [o.name for _, o in calls] == ['euclid_0_0', 'euclid_0_1']


def test_frames_from_ledger_prefers_box_manifest(tmp_path):
    project = _project(tmp_path)
    ref = project / 'reduction' / 'reference' / 'group_0' / 'ref_0'
    vis = project / 'reduction' / 'jhat_euclid' / 'EUC_VIS_frame1.fits'
    from st123.stages.mosaic.box_ledger import update_dolphot_manifest

    update_dolphot_manifest(
        ref,
        refimage=ref / VIS_L3_COADD,
        frames=[vis],
        group=0,
        box=0,
        mission='euclid',
        merge=False,
    )
    # Extra jhat MEF must not be pulled in when the ledger lists only VIS.
    _write_mef(
        project / 'reduction' / 'jhat_euclid' / 'EUC_VIS_extra.fits',
        inst='VIS',
        filt=None,
    )
    from st123.stages.mosaic.box_ledger import read_box_ledger
    from st123.stages.alignment.euclid_align import build_stamp_wcs

    ledger = read_box_ledger(ref)
    stamp = build_stamp_wcs(RA, DEC, stamp_arcmin=12, pixel_scale_arcsec=0.101)
    rows = ed._frames_from_ledger(
        ledger, project / 'reduction' / 'jhat_euclid', stamp
    )
    assert [p.name for p, _k, _f in rows] == ['EUC_VIS_frame1.fits']
