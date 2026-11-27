"""Tests for mosaic script helpers and required GWCS pipeline wiring."""

from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from st123.stages.mosaic.mosaic import (
    FULL_GROUP_LABEL,
    create_coadd_mosaic,
    create_dirs,
    create_gwcs,
    edit_spec_groups,
    ensure_dataset_reference_link,
    mosaic_box_dirname,
    mosaic_coadd_basename,
    mosaic_hst_coadd_basename,
    mp_init,
    plan_mosaic_boxes,
    split_observations,
    update_path,
    write_dolphot_frame_list,
)
from st123.scripts import mosaic as mosaic_script


def test_mosaic_create_dirs(tmp_path: Path):
    out = create_dirs(str(tmp_path), n=2)
    assert set(out.keys()) == {0, 1}
    assert (tmp_path / 'reference' / 'group_0').is_dir()
    assert (tmp_path / 'reference' / 'group_1').is_dir()


def test_ensure_dataset_reference_link_from_reduction(tmp_path: Path):
    reduce = tmp_path / 'NGC3310' / 'reduction'
    reduce.mkdir(parents=True)
    linked = ensure_dataset_reference_link(str(reduce))
    assert linked is not None
    dataset_ref = tmp_path / 'NGC3310' / 'reference'
    assert dataset_ref.is_symlink()
    assert dataset_ref.resolve() == (reduce / 'reference').resolve()
    # Idempotent when already present.
    assert ensure_dataset_reference_link(str(reduce)) == str(dataset_ref)


def test_update_path():
    table = Table({'image': ['/old/a.fits', '/old/b.fits']})
    filter_table = {'F200W': table}
    updated = update_path(filter_table, '/new')
    assert list(updated['F200W']['image']) == ['/new/a.fits', '/new/b.fits']


def test_edit_spec_groups(tmp_path: Path):
    table = Table(
        {
            'image': ['/data/a.fits', '/data/b.fits', '/data/c.fits'],
            'group': [0, 0, 1],
        }
    )
    spec = tmp_path / 'spec.txt'
    # np.loadtxt with dtype=str on a single token can return a 0-d array;
    # write two names so iteration is stable.
    spec.write_text('a.fits\nb.fits\n')
    edited = edit_spec_groups(table, str(spec))
    assert edited['group'][0] == 2
    assert edited['group'][1] == 2
    assert edited['group'][2] == 1


def test_mp_init_sets_globals():
    mp_init(1, 2, ['a.fits'])
    import st123.stages.mosaic.mosaic as mosaic_mod

    assert mosaic_mod.success == 1
    assert mosaic_mod.failed == 2
    assert mosaic_mod.success_files == ['a.fits']


def test_mosaic_parser():
    parser = mosaic_script.create_parser()
    args = parser.parse_args(
        ['--basedir', '/b', '--nmax', '10', '--ncores', '2']
    )
    assert args.nmax == 10
    assert args.base_dir == '/b'
    assert args.full_group is False
    # Default --nmax when omitted (orchestrated multi-instrument runs use this).
    defaulted = parser.parse_args(
        ['--base-dir', '/b', '--instruments', 'NIRCAM', 'MIRI', 'ACS', 'WFC3']
    )
    assert defaulted.nmax == 150


def test_mosaic_parser_full_group():
    parser = mosaic_script.create_parser()
    args = parser.parse_args(['--basedir', '/b', '--full-group', '--filters', 'F770W'])
    assert args.full_group is True
    assert args.filters == 'F770W'


def test_full_group_naming_helpers():
    assert FULL_GROUP_LABEL == 'full'
    assert mosaic_box_dirname(FULL_GROUP_LABEL) == 'ref_full'
    assert mosaic_box_dirname(0) == 'ref_0'
    assert mosaic_coadd_basename(1, FULL_GROUP_LABEL, 'F770W') == (
        'coadd_1_full_miri_f770w_i2d.fits'
    )
    assert mosaic_coadd_basename(0, 'sn', 'F150W', instrument='NIRCAM') == (
        'coadd_0_sn_nircam_f150w_i2d.fits'
    )
    assert mosaic_hst_coadd_basename(0, 5, 'ACS', 'F660N') == (
        'coadd_0_5_acs_f660n_drc.fits'
    )
    assert mosaic_hst_coadd_basename(
        0, 5, 'WFC3', 'F814W', visit='iejn62'
    ) == 'coadd_0_5_wfc3_f814w_iejn62_drc.fits'
    assert mosaic_hst_coadd_basename(
        1, 'full', 'WFPC2', 'F814W'
    ) == 'coadd_1_full_wfpc2_f814w_drz.fits'
    assert mosaic_hst_coadd_basename(0, 0, 'WFC3', 'F160W') == (
        'coadd_0_0_wfc3_f160w_drz.fits'
    )


def test_jwst_coadd_name_regex_new_and_legacy():
    from st123.datamodels import InstrumentDataModel, NIRCamDataModel

    parsed = InstrumentDataModel.parse_l3_coadd_name(
        'coadd_0_sn_nircam_f150w2_i2d.fits'
    )
    assert parsed is not None
    assert parsed['instrument'] == 'nircam'
    assert parsed['filter'] == 'f150w2'
    assert parsed['extension'] == 'i2d'
    miri = InstrumentDataModel.parse_l3_coadd_name(
        'coadd_1_full_miri_f770w_i2d.fits'
    )
    assert miri is not None and miri['instrument'] == 'miri'
    legacy = InstrumentDataModel.parse_l3_coadd_name('coadd_0_sn_f200w_i2d.fits')
    assert legacy is not None
    assert legacy['instrument'] is None
    assert legacy['filter'] == 'f200w'
    hst = InstrumentDataModel.parse_l3_coadd_name(
        'coadd_0_sn_wfc3_f625w_drc.fits'
    )
    assert hst is not None
    assert hst['instrument'] == 'wfc3'
    assert hst['extension'] == 'drc'
    assert NIRCamDataModel.l3_coadd_glob() == 'coadd_*_*_nircam_*_i2d.fits'


def test_split_observations_as_full_group():
    table = Table(
        {
            'image': ['/a.fits', '/b.fits', '/c.fits'],
            'filter': ['f770w', 'f770w', 'f560w'],
        }
    )
    # Bypass S_REGION / WCS construction with synthetic polygons.
    import shapely

    pgons = np.array(
        [
            shapely.box(0, 0, 10, 10),
            shapely.box(5, 5, 15, 15),
            shapely.box(20, 0, 30, 10),
        ]
    )
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.crpix = [1, 1]
    w.wcs.cdelt = [1, 1]
    w.wcs.crval = [0, 0]
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w._naxis = [40, 40]
    split = split_observations(
        table=table, N_max=1, polygons=pgons, wcs_opt=w
    )
    split.as_full_group()
    assert len(split.split_boxes) == 1
    assert len(split.reftables) == 1
    assert len(split.reftables[0]) == 3
    assert list(split.subimages[0]) == ['/a.fits', '/b.fits', '/c.fits']


def _sample_wcs_header() -> fits.Header:
    return fits.Header(
        {
            'CRPIX1': 100.0,
            'CRPIX2': 200.0,
            'CRVAL1': 160.0,
            'CRVAL2': 45.0,
            'CDELT1': -8.64e-6,
            'CDELT2': 8.64e-6,
            'PC1_1': 1.0,
            'PC1_2': 0.0,
            'PC2_1': 0.0,
            'PC2_2': 1.0,
            'NAXIS1': 300,
            'NAXIS2': 400,
        }
    )


def test_create_gwcs_supports_jwst_update_fits_wcsinfo(tmp_path: Path):
    """Custom output_wcs must expose .crpix for jwst 1.20 resample finalize."""
    from gwcs import FITSImagingWCSTransform
    from jwst.resample.resample import ResampleImage
    from stdatamodels.jwst import datamodels

    hdr = _sample_wcs_header()
    gwcs_path = create_gwcs(outdir=str(tmp_path), sci_header=hdr)
    assert Path(gwcs_path).is_file()

    wcsobj = create_gwcs(outdir=str(tmp_path), sci_header=hdr, return_gwcs=True)
    assert isinstance(wcsobj.forward_transform, FITSImagingWCSTransform)

    model = datamodels.ImageModel((10, 10))
    model.meta.wcs = wcsobj
    ResampleImage.update_fits_wcsinfo(model)
    assert model.meta.wcsinfo.crpix1 == 100.0
    assert model.meta.wcsinfo.crpix2 == 200.0
    assert model.meta.wcsinfo.crval1 == 160.0
    assert model.meta.wcsinfo.crval2 == 45.0


def test_create_coadd_mosaic_requires_gwcs_inputs(tmp_path: Path):
    table = Table({'image': ['a.fits']})
    with pytest.raises(ValueError, match='header or wcs'):
        create_coadd_mosaic(table, outdir=str(tmp_path), filt='f150w')


def test_create_coadd_mosaic_builds_and_sets_output_wcs(tmp_path: Path):
    table = Table({'image': [str(tmp_path / 'a.fits')]})
    hdr = _sample_wcs_header()
    image3 = MagicMock()
    image3.resample = MagicMock()
    image3.tweakreg = MagicMock()
    image3.skymatch = MagicMock()
    image3.source_catalog = MagicMock()

    with (
        patch('st123.stages.mosaic.mosaic.patch_jwst_for_photutils3'),
        patch('st123.stages.mosaic.mosaic.asn_from_list') as asn_mod,
        patch('st123.stages.mosaic.mosaic.calwebb_image3.Image3Pipeline', return_value=image3),
    ):
        asn = MagicMock()
        asn.dump.return_value = ('name', '{}')
        asn_mod.asn_from_list.return_value = asn
        out = create_coadd_mosaic(
            table, outdir=str(tmp_path), filt='f150w', sci_header=hdr
        )

    # Filter-specific GWCS filename avoids collisions when multiple filters
    # share an outdir (see create_coadd_mosaic / mosaic_gwcs_{filt}.asdf).
    gwcs_path = tmp_path / 'mosaic_gwcs_f150w.asdf'
    assert gwcs_path.is_file()
    assert image3.resample.output_wcs == str(gwcs_path)
    assert out == str(tmp_path / 'out_f150w' / 'f150w_i2d.fits')
    image3.run.assert_called_once()


def test_mosaic_main_no_jhat_files(tmp_path: Path):
    rc = mosaic_script.main(['--basedir', str(tmp_path), '--ncores', '1'])
    assert rc == 1


def test_write_dolphot_frame_list(tmp_path: Path):
    import json

    ref = tmp_path / 'coadd_0_0_f150w2_i2d.fits'
    ref.write_text('x')
    frames = [tmp_path / 'a_jhat.fits', tmp_path / 'b_jhat.fits']
    for path in frames:
        path.write_text('y')
    out = write_dolphot_frame_list(
        str(tmp_path),
        refimage=str(ref),
        frames=[str(p) for p in frames],
        group=0,
        box=0,
    )
    payload = json.loads(Path(out).read_text())
    assert payload['group'] == 0 and payload['box'] == 0
    assert payload['dolphot']['ref'] == str(ref.resolve())
    assert str(frames[0].resolve()) in payload['dolphot']['frames']


def test_write_dolphot_frame_list_merges_existing(tmp_path: Path):
    import json

    hst_ref = tmp_path / 'coadd_0_sn_wfc3_f160w_drz.fits'
    hst_frame = tmp_path / 'ib2q01xaq_jhat.fits'
    i2d = tmp_path / 'coadd_0_sn_f200w_i2d.fits'
    nircam = tmp_path / 'jw_nrca1_jhat.fits'
    for p in (hst_ref, hst_frame, i2d, nircam):
        p.write_text('x')
    (tmp_path / 'dolphot_frames.txt').write_text(
        f'# group=0 box=sn\n# ref {hst_ref.resolve()}\n{hst_frame.resolve()}\n'
    )
    out = write_dolphot_frame_list(
        str(tmp_path),
        refimage=str(i2d),
        frames=[str(nircam)],
        group=0,
        box='sn',
    )
    payload = json.loads(Path(out).read_text())
    assert payload['dolphot']['ref'] == str(i2d.resolve())
    assert str(hst_frame.resolve()) in payload['dolphot']['frames']
    assert str(nircam.resolve()) in payload['dolphot']['frames']
    assert payload['box'] == 'sn'
    assert not (tmp_path / 'dolphot_frames.txt').exists()


def test_write_dolphot_frame_list_full_group(tmp_path: Path):
    import json

    ref = tmp_path / 'coadd_0_full_f770w_i2d.fits'
    ref.write_text('x')
    frame = tmp_path / 'a_jhat.fits'
    frame.write_text('y')
    out = write_dolphot_frame_list(
        str(tmp_path),
        refimage=str(ref),
        frames=[str(frame)],
        group=0,
        box=FULL_GROUP_LABEL,
    )
    payload = json.loads(Path(out).read_text())
    assert payload['box'] == 'full'


def test_apply_gwcs_removed_from_scripts_package():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module('st123.scripts.apply_gwcs')


def test_resolve_existing_box_path_under_reference(tmp_path: Path):
    """Short group_*/ref_* forms resolve under reduction/reference/."""
    reduction = tmp_path / 'reduction'
    box = reduction / 'reference' / 'group_0' / 'ref_sn'
    box.mkdir(parents=True)
    resolved = mosaic_script.resolve_existing_box_path(reduction, 'group_0/ref_sn')
    assert resolved == box.resolve()

    # Prefixed form still works.
    resolved2 = mosaic_script.resolve_existing_box_path(
        reduction, 'reference/group_0/ref_sn'
    )
    assert resolved2 == box.resolve()

    with pytest.raises(FileNotFoundError, match='tried:'):
        mosaic_script.resolve_existing_box_path(reduction, 'group_0/ref_missing')

    project = tmp_path
    from_project = mosaic_script.resolve_existing_box_path(
        project, 'group_0/ref_sn'
    )
    assert from_project == box.resolve()


def test_resolve_coverage_sky_implied_by_center_and_existing_box():
    """Custom stamps imply coverage; existing-box overlap does not."""
    from types import SimpleNamespace

    from astropy import wcs as astropy_wcs

    from st123.stages.mosaic.mosaic import MosaicBox

    # --center-ra/dec alone implies coverage at that point.
    args = SimpleNamespace(
        require_coverage=False,
        require_coverage_ra=None,
        require_coverage_dec=None,
        center_ra=70.37,
        center_dec=-2.87,
        contains_ra=None,
        contains_dec=None,
        existing_box=None,
    )
    assert mosaic_script._resolve_coverage_sky(args) == (70.37, -2.87)

    # --existing-box does not imply stamp-center coverage unless opted in.
    w = astropy_wcs.WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [185.73, 15.82]
    w.wcs.crpix = [32.5, 32.5]
    w.wcs.cdelt = [-0.001, 0.001]
    w.pixel_shape = (64, 64)
    box = MosaicBox(
        group_id=0,
        box_id='sn',
        outdir='/tmp/ref_sn',
        bbox=None,
        frames=[],
        wcs=w,
    )
    plan = SimpleNamespace(boxes=[box])
    args = SimpleNamespace(
        require_coverage=False,
        require_coverage_ra=None,
        require_coverage_dec=None,
        center_ra=None,
        center_dec=None,
        contains_ra=None,
        contains_dec=None,
        existing_box='group_0/ref_sn',
    )
    ra, dec = mosaic_script._resolve_coverage_sky(args, plan=plan, box=box)
    assert (ra, dec) == (None, None)
    args.require_coverage = True
    ra, dec = mosaic_script._resolve_coverage_sky(args, plan=plan, box=box)
    assert ra == pytest.approx(185.73, abs=1e-4)
    assert dec == pytest.approx(15.82, abs=1e-4)

    # Auto-split boxes still require the opt-in flag.
    args.existing_box = None
    args.require_coverage = False
    assert mosaic_script._resolve_coverage_sky(args, plan=plan, box=box) == (
        None,
        None,
    )


def test_plan_mosaic_boxes_smoke_with_synthetic_table(tmp_path: Path):
    """Shared planner creates group_*/ref_* dirs from a prebuilt table."""
    from st123.stages.mosaic.mosaic import MosaicPlan

    reduction = tmp_path
    ref = reduction / 'reference' / 'group_0' / 'ref_0'
    # Bypass input_list/WCS by stubbing plan internals via a tiny wrapper plan.
    # Construction of MosaicPlan + MosaicBox is the contract consumers use.
    from st123.stages.mosaic.mosaic import MosaicBox

    box = MosaicBox(
        group_id=0,
        box_id=0,
        outdir=ref,
        bbox=None,
        frames=['/fake/acs_jhat.fits', '/fake/nircam_jhat.fits'],
    )
    ref.mkdir(parents=True)
    plan = MosaicPlan(
        base_dir=reduction,
        reference_dir=reduction / 'reference',
        table=Table(),
        boxes=[box],
    )
    assert plan.boxes[0].outdir == ref
    hst_name = mosaic_hst_coadd_basename(0, 0, 'wfc3', 'f625w')
    assert (ref / hst_name).as_posix().endswith(
        'group_0/ref_0/coadd_0_0_wfc3_f625w_drc.fits'
    )


def test_assign_exclusive_box_frames_one_owner(tmp_path: Path, monkeypatch):
    """N_max ref partitions must not share JHAT frame membership."""
    from astropy.wcs import WCS

    from st123.stages.mosaic import mosaic as mosaic_mod
    from st123.stages.mosaic.mosaic import MosaicBox, assign_exclusive_box_frames

    def _wcs() -> WCS:
        w = WCS(naxis=2)
        w.wcs.crpix = [5.0, 5.0]
        w.wcs.cdelt = [-0.01, 0.01]
        w.wcs.crval = [180.0, 0.0]
        w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        w.pixel_shape = (10, 10)
        return w

    shared = ['/fake/a_jhat.fits', '/fake/b_jhat.fits', '/fake/c_jhat.fits']
    boxes = [
        MosaicBox(
            group_id=0,
            box_id=0,
            outdir=tmp_path / 'ref_0',
            bbox=None,
            frames=list(shared),
            wcs=_wcs(),
        ),
        MosaicBox(
            group_id=0,
            box_id=1,
            outdir=tmp_path / 'ref_1',
            bbox=None,
            frames=list(shared),
            wcs=_wcs(),
        ),
    ]

    # a prefers box0, b prefers box1, c ties on frac -> lower box_id (0).
    scores = {
        '/fake/a_jhat.fits': {0: 0.9, 1: 0.2},
        '/fake/b_jhat.fits': {0: 0.1, 1: 0.8},
        '/fake/c_jhat.fits': {0: 0.5, 1: 0.5},
    }

    def _fake_fracs(paths, bbox, mosaic_wcs=None, min_overlap=0.0):
        # stamp_sky_polygon is identical for both stub WCSes; disambiguate by
        # which box is currently being scored via call order.
        call_i = _fake_fracs.n  # type: ignore[attr-defined]
        _fake_fracs.n = call_i + 1  # type: ignore[attr-defined]
        box_idx = call_i % 2
        out = []
        for path in paths:
            frac = scores[str(path)][box_idx]
            if frac >= float(min_overlap):
                out.append((str(path), float(frac)))
        return out

    _fake_fracs.n = 0  # type: ignore[attr-defined]
    monkeypatch.setattr(mosaic_mod, 'frame_box_overlap_fractions', _fake_fracs)
    monkeypatch.setattr(
        mosaic_mod, 'stamp_sky_polygon', lambda _wcs: object()
    )

    assign_exclusive_box_frames(boxes, min_overlap=0.01)
    assert boxes[0].frames == ['/fake/a_jhat.fits', '/fake/c_jhat.fits']
    assert boxes[1].frames == ['/fake/b_jhat.fits']
    owned = boxes[0].frames + boxes[1].frames
    assert len(owned) == len(set(owned)) == 3


def test_collect_unaligned_hst_raw_frames(tmp_path: Path):
    from st123.stages.mosaic.hst_drizzle import collect_unaligned_hst_raw_frames

    jhat = tmp_path / 'jhat_hst'
    raw = tmp_path / 'raw'
    jhat.mkdir()
    raw.mkdir()
    (jhat / 'j8yy12pqq_jhat.fits').write_bytes(b'')
    (raw / 'j8yy12pqq_flc.fits').write_bytes(b'')
    (raw / 'u6g22801r_c0m.fits').write_bytes(b'')
    (raw / 'u6g22801r_c1m.fits').write_bytes(b'')
    extra = collect_unaligned_hst_raw_frames(jhat)
    assert [path.name for path in extra] == ['u6g22801r_c0m.fits']
