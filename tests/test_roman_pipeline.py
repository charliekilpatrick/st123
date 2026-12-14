"""Roman download filters, DOLPHOT params, and catalog magnitude checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from st123.datamodels.roman.roman import RomanDataModel
from st123.datamodels.roman.wfi import RomanWFIDataModel
from st123.scripts import download as download_script
from st123.scripts.utils.options import (
    default_instruments_for_telescope,
    resolve_photometry_instrument,
)
from st123.stages.download.roman import (
    filter_roman_observations,
    filter_roman_products,
    is_roman_cal_filename,
)
from st123.stages.photometry.catalog_check import check_dolphot_point_sources
from st123.stages.photometry.dolphot import write_paramfile


def test_exposure_mid_mjd_averages_start_and_end():
    from st123.stages.alignment.roman_align import _exposure_mid_mjd

    class _Exposure:
        start_time = '2026-10-14T20:22:14.490'
        end_time = '2026-10-14T20:23:24.065'

    mid = _exposure_mid_mjd(_Exposure())
    assert mid is not None
    # 2026-10-14 is MJD ~61000. The midpoint sits between the two times.
    assert 61000.0 < mid < 62000.0

    class _WithMid:
        mid_time = '2026-10-14T20:22:49.277'

    direct = _exposure_mid_mjd(_WithMid())
    assert direct is not None
    assert 61000.0 < direct < 62000.0


def test_roman_cal_filename_keeps_imaging_and_drops_grism():
    assert is_roman_cal_filename(
        'r001_0005_wfi06_f158_cal.asdf'
    )
    assert is_roman_cal_filename('r001_0005_wfi01_f062_cal.fits')
    assert not is_roman_cal_filename('r001_0005_wfi06_g150_cal.asdf')
    assert not is_roman_cal_filename('r001_0005_wfi06_f158_i2d.asdf')
    assert not is_roman_cal_filename('r001_0005_wfi06_f158_uncal.asdf')


def test_filter_roman_observations_keeps_wfi_imaging():
    tab = Table(
        {
            'obs_collection': ['Roman', 'HST', 'Roman', 'Roman'],
            'instrument_name': ['WFI', 'WFC3', 'WFI', 'WFI'],
            'filters': ['F158', 'F814W', 'G150', 'F062'],
            'dataproduct_type': ['image', 'image', 'image', 'image'],
            'intentType': ['science', 'science', 'science', 'calibration'],
            'dataRights': ['PUBLIC', 'PUBLIC', 'PUBLIC', 'PUBLIC'],
            't_min': [1.0, 2.0, 3.0, 4.0],
        }
    )
    out = filter_roman_observations(tab, allowed_filters=['F158'])
    assert len(out) == 1
    assert str(out['filters'][0]) == 'F158'


def test_filter_roman_products_respects_filter_whitelist():
    tab = Table(
        {
            'productType': ['SCIENCE', 'SCIENCE', 'SCIENCE'],
            'productFilename': [
                'r1_wfi02_f158_cal.asdf',
                'r1_wfi02_f062_cal.asdf',
                'r1_wfi02_f158_i2d.asdf',
            ],
        }
    )
    out = filter_roman_products(tab, allowed_filters=['F158'])
    assert list(out['productFilename']) == ['r1_wfi02_f158_cal.asdf']


def test_parse_telescopes_accepts_roman():
    assert download_script.parse_telescopes(['roman']) == ['roman']
    assert download_script.infer_telescopes_from_instruments(['WFI']) == ['roman']
    assert default_instruments_for_telescope('roman') == ['WFI']
    assert resolve_photometry_instrument(['wfi']) == 'roman'
    with pytest.raises(ValueError, match='Unsupported telescope'):
        download_script.parse_telescopes(['spitzer'])


def test_roman_dolphot_params_are_vega_and_use_wcs(tmp_path: Path):
    assert RomanDataModel.DOLPHOT_BASE_PARAMS['RomanVega'] == '0'
    assert RomanDataModel.DOLPHOT_BASE_PARAMS['UseWCS'] == '2'
    assert RomanWFIDataModel.DOLPHOT_IMAGE_PARAMS['raper'] == '2'
    dest = tmp_path
    param = write_paramfile(
        dest / 'dolphot.param',
        refimage=dest / 'ref_wfi06_f158.fits',
        images=[dest / 'sci_wfi07_f158.fits'],
        global_params=dict(RomanDataModel.DOLPHOT_BASE_PARAMS),
        image_kinds=['wfi'],
    )
    text = param.read_text()
    assert 'img0_file = ref_wfi06_f158' in text
    assert 'img1_raper = 2' in text
    assert 'RomanVega = 0' in text
    assert 'Nimg = 1' in text


def test_catalog_check_accepts_stellar_vega_mags(tmp_path: Path):
    phot = tmp_path / 'roman_0_0.phot'
    columns = tmp_path / 'roman_0_0.phot.columns'
    columns.write_text(
        '\n'.join(
            [
                '1. Extension (zero for base image)',
                '2. Chip',
                '3. Object X position',
                '4. Object Y position',
                '5. Chi for fit',
                '6. Signal-to-noise',
                '7. Object sharpness',
                '8. Object roundness',
                '9. Direction of major axis',
                '10. Crowding',
                '11. Object type (1=bright star, 2=faint)',
                '17. Instrumental VEGAMAG magnitude, WFI_F158',
                '18. Magnitude uncertainty, WFI_F158',
            ]
        )
        + '\n'
    )
    # 20 columns; mag lives at 1-based 17 -> index 16. Pad the rest.
    rows = []
    for mag, snr, typ in (
        (21.5, 20.0, 1),
        (22.0, 12.0, 1),
        (23.4, 6.0, 2),
        (28.0, 1.0, 1),  # below SNR cut
        (99.999, 40.0, 1),  # sentinel, ignored
        (22.2, 8.0, 1),
        (21.8, 15.0, 1),
        (22.5, 9.0, 2),
        (22.1, 11.0, 1),
        (21.9, 13.0, 1),
        (22.4, 7.0, 1),
        (22.6, 6.5, 2),
        (5.0, 50.0, 4),  # not a star
    ):
        row = np.zeros(20)
        row[5] = snr
        row[10] = typ
        row[16] = mag
        rows.append(row)
    np.savetxt(phot, np.vstack(rows))
    report = check_dolphot_point_sources(phot, min_stars=8)
    assert report['ok'], report
    assert 21.0 < report['median_mag'] < 23.5

    # All sentinels must fail closed.
    bad = rows[0].copy()
    bad[5] = 30
    bad[10] = 1
    bad[16] = 99.999
    np.savetxt(phot, np.vstack([bad] * 12))
    report = check_dolphot_point_sources(phot, min_stars=8)
    assert report['ok'] is False


def test_layout_roman_tiles_caps_field_at_six_arcmin():
    from st123.stages.mosaic.roman_coadd import (
        ROMAN_MAX_STAMP_ARCMIN,
        layout_roman_tiles,
    )

    small = layout_roman_tiles(2.0)
    assert small == [(0.0, 0.0, 2.0)]

    tiles = layout_roman_tiles(56.0)
    assert tiles
    assert all(side <= ROMAN_MAX_STAMP_ARCMIN + 1e-9 for _dra, _ddec, side in tiles)
    half = 28.0
    for x in np.linspace(-half + 0.05, half - 0.05, 12):
        for y in np.linspace(-half + 0.05, half - 0.05, 12):
            assert any(
                abs(x - dra) <= side / 2.0 + 1e-6 and abs(y - ddec) <= side / 2.0 + 1e-6
                for dra, ddec, side in tiles
            )


def test_subdivide_roman_members_chunks_when_spatial_split_stops():
    from st123.stages.mosaic.roman_coadd import subdivide_roman_members

    members = [f'f{i:03d}' for i in range(25)]

    def covers(_member, _dra, _ddec, _side):
        return True

    pieces = subdivide_roman_members(
        0.0,
        0.0,
        6.0,
        members,
        covers,
        max_frames=10,
        min_arcmin=6.0,
    )
    assert [len(chunk) for _dra, _ddec, _side, chunk in pieces] == [10, 10, 5]
    assert all(side == 6.0 for _dra, _ddec, side, _chunk in pieces)

    split = subdivide_roman_members(
        0.0,
        0.0,
        6.0,
        members,
        covers,
        max_frames=10,
        min_arcmin=1.5,
    )
    assert split
    assert all(side <= 1.5 + 1e-9 for _dra, _ddec, side, _chunk in split)
    assert all(len(chunk) <= 10 for _dra, _ddec, _side, chunk in split)
    assert sum(len(chunk) for _dra, _ddec, _side, chunk in split) == 16 * 25
