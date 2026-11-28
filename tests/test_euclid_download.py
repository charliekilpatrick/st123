"""Unit tests for ESA Euclid download helpers."""

from __future__ import annotations

from astropy.table import Table

from st123.stages.download.euclid import (
    filter_calibrated_frame_table,
    instrument_for_filter,
    is_imaging_calibrated_product,
    normalize_euclid_filter,
)


def test_normalize_euclid_filter_aliases():
    assert normalize_euclid_filter('VIS') == 'VIS'
    assert normalize_euclid_filter('IE') == 'VIS'
    assert normalize_euclid_filter('NIR_Y') == 'NIR_Y'
    assert normalize_euclid_filter('YE') == 'NIR_Y'
    assert normalize_euclid_filter('J') == 'NIR_J'
    assert normalize_euclid_filter('HE') == 'NIR_H'


def test_instrument_for_filter():
    assert instrument_for_filter('VIS') == 'VIS'
    assert instrument_for_filter('NIR_Y') == 'NISP'
    assert instrument_for_filter('NIR_H') == 'NISP'


def test_is_imaging_calibrated_product():
    assert is_imaging_calibrated_product('DpdVisCalibratedQuadFrame')
    assert is_imaging_calibrated_product('DpdNirCalibratedFrame')
    assert not is_imaging_calibrated_product('DpdMerBksMosaic')


def test_filter_calibrated_frame_table_gates():
    tab = Table(
        rows=[
            {
                'product_type': 'DpdVisCalibratedQuadFrame',
                'filter_name': 'VIS',
                'instrument_name': 'VIS',
                'file_name': 'a.fits',
            },
            {
                'product_type': 'DpdNirCalibratedFrame',
                'filter_name': 'NIR_Y',
                'instrument_name': 'NISP',
                'file_name': 'b.fits',
            },
            {
                'product_type': 'DpdMerBksMosaic',
                'filter_name': 'VIS',
                'instrument_name': 'VIS',
                'file_name': 'c.fits',
            },
        ]
    )
    kept = filter_calibrated_frame_table(tab)
    assert len(kept) == 2
    nisp_only = filter_calibrated_frame_table(tab, instruments=['NISP'])
    assert len(nisp_only) == 1
    assert str(nisp_only[0]['filter_name']) == 'NIR_Y'
    y_only = filter_calibrated_frame_table(tab, allowed_filters=['NIR_Y'])
    assert len(y_only) == 1


def test_euclid_datamodel_dolphot_defaults():
    from st123.datamodels import EuclidDataModel

    params = EuclidDataModel.DOLPHOT_BASE_PARAMS
    assert params.get('UseWCS') == '2'
    assert params.get('NISPvega') == '0'
    assert params.get('NoiseMult') == '0.125'
    sky = EuclidDataModel.CALCSKY_PARAMS
    assert sky.get('rin') == 10.0
    assert sky.get('rout') == 25.0
