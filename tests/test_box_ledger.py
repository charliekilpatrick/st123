"""Single mosaic-box ledger (box.json) writers and readers."""

from __future__ import annotations

from pathlib import Path

from astropy.wcs import WCS

from st123.stages.mosaic.box_ledger import (
    BOX_LEDGER_NAME,
    DRIZZLE_INPUTS_DIRNAME,
    drizzle_input_name,
    parse_dolphot_from_ledger,
    purge_legacy_box_sidecars,
    read_box_ledger,
    record_coadd,
    record_staged_input,
    update_box_qa,
    update_dolphot_manifest,
    update_stamp_wcs,
)


def _tan_wcs(naxis=(32, 24)) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [10.0, -20.0]
    w.wcs.crpix = [16.0, 12.0]
    w.wcs.cdelt = [-0.001, 0.001]
    w.wcs.cunit = ['deg', 'deg']
    w.pixel_shape = (int(naxis[0]), int(naxis[1]))
    w._naxis = [int(naxis[0]), int(naxis[1])]
    return w


def test_drizzle_input_name_is_distinct():
    from st123.stages.mosaic.box_ledger import drizzle_scratch_name

    assert drizzle_input_name('iep31hj0q_flc.fits') == 'iep31hj0q_flc.driz_in.fits'
    assert drizzle_input_name('iep31hj0q_flc.driz_in.fits') == (
        'iep31hj0q_flc.driz_in.fits'
    )
    assert drizzle_scratch_name('u65wa601r_c0m.driz_in.fits') == 'u65wa601r_c0m.fits'
    assert drizzle_scratch_name('u65wa601r_c1m.driz_in.fits') == 'u65wa601r_c1m.fits'
    # drizzlepac WFPC2 DQ discovery: 4 chars before .fits must be _c0m.
    sci = drizzle_scratch_name('u65wa601r_c0m.driz_in.fits')
    indx = sci.find('.fits')
    suffix = sci[indx - 4 : indx]
    assert suffix == '_c0m'
    assert sci.replace(suffix[:3], '_c1') == 'u65wa601r_c1m.fits'
    # Broken legacy behavior with .driz_in.fits left in the AstroDrizzle cwd.
    broken = 'u65wa601r_c0m.driz_in.fits'
    b_indx = broken.find('.fits')
    b_suffix = broken[b_indx - 4 : b_indx]
    assert b_suffix == 'z_in'
    assert broken.replace(b_suffix[:3], '_c1') == 'u65wa601r_c0m.dri_c1n.fits'


def test_box_ledger_roundtrip_stamp_dolphot_qa(tmp_path: Path):
    box = tmp_path / 'ref_0'
    box.mkdir()
    path = update_stamp_wcs(box, _tan_wcs(), group=0, box=0, mission='hst')
    assert path.name == BOX_LEDGER_NAME
    assert path.parent == box.resolve()

    coadd = box / 'coadd_0_0_acs_f555w_drc.fits'
    coadd.write_bytes(b'x')
    frame = tmp_path / 'iep31hj0q_jhat.fits'
    frame.write_bytes(b'y')
    update_dolphot_manifest(
        box,
        refimage=coadd,
        frames=[frame],
        instrument='acs',
        filt='f555w',
        group=0,
        box=0,
        mission='hst',
    )
    record_coadd(
        box, coadd, instrument='acs', filt='f555w', group=0, box=0, mission='hst'
    )
    staged = box / DRIZZLE_INPUTS_DIRNAME / 'iep31hj0q_flc.driz_in.fits'
    staged.parent.mkdir()
    staged.write_bytes(b'z')
    record_staged_input(box, staged, source_path=tmp_path / 'iep31hj0q_flc.fits')
    update_box_qa(box, {'ok': True, 'reason': 'unit'}, mission='hst')

    ledger = read_box_ledger(box)
    assert ledger is not None
    assert ledger['schema'].startswith('st123.box_ledger/')
    assert ledger['created_utc']
    assert ledger['updated_utc']
    assert ledger['stamp_wcs']['naxis1'] == 32
    assert ledger['dolphot']['ref'].endswith(coadd.name)
    assert any(frame.name in p for p in ledger['dolphot']['frames'])
    assert ledger['qa']['ok'] is True
    assert ledger['staged_inputs']['files'][0]['name'] == staged.name
    assert ledger['coadds'][0]['name'] == coadd.name

    ref, frames, group, box_id = parse_dolphot_from_ledger(ledger)
    assert ref.name == coadd.name
    assert frames[0].name == frame.name
    assert group == 0
    assert box_id == 0


def test_purge_legacy_box_sidecars(tmp_path: Path):
    box = tmp_path / 'ref_0'
    box.mkdir()
    (box / 'dolphot_frames.txt').write_text('# ref x\n')
    (box / 'dolphot_frames_acs_f555w.txt').write_text('# ref x\n')
    (box / 'frame_qa.json').write_text('{}\n')
    (box / 'astrometric_frame_qa.json').write_text('{}\n')
    (box / 'stamp_wcs.fits').write_bytes(b'x')
    (box / 'coadd_0_0_acs_f555w_astrodrizzle.log').write_text('log')
    removed = purge_legacy_box_sidecars(box)
    assert 'dolphot_frames.txt' in removed
    assert 'frame_qa.json' in removed
    assert not (box / 'dolphot_frames.txt').exists()
    assert not (box / 'stamp_wcs.fits').exists()
    assert not (box / 'coadd_0_0_acs_f555w_astrodrizzle.log').exists()
    update_box_qa(box, {'ok': True}, mission='hst')
    assert (box / BOX_LEDGER_NAME).is_file()
