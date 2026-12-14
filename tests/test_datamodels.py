"""Datamodel class hierarchy and factory."""

from __future__ import annotations

from pathlib import Path

import pytest
from astropy.io import fits

import numpy as np

from st123.datamodels import (
    ACSDataModel,
    ACSHRCDataModel,
    ACSWFCDataModel,
    EuclidNIRDataModel,
    EuclidVISDataModel,
    HSTDataModel,
    InstrumentDataModel,
    JWSTDataModel,
    MIRIDataModel,
    NIRCamDataModel,
    RomanWFIDataModel,
    WFC3IRDataModel,
    WFC3UVISDataModel,
    WFPC2DataModel,
    classify_image_kind,
    open_datamodel,
)
from st123.datamodels.euclid.euclid import EuclidDataModel
from st123.datamodels.roman.roman import RomanDataModel


def _write(path: Path, **hdr) -> Path:
    fits.PrimaryHDU(header=fits.Header(hdr)).writeto(path, overwrite=True)
    return path


def test_open_datamodel_nircam(tmp_path: Path):
    path = _write(
        tmp_path / 'jw_nrc_cal.fits',
        TELESCOP='JWST',
        INSTRUME='NIRCAM',
        DETECTOR='NRCA1',
    )
    model = open_datamodel(path)
    assert isinstance(model, NIRCamDataModel)
    assert model.is_jwst
    assert model.image_kind == 'short'


def test_open_datamodel_nircam_long(tmp_path: Path):
    path = _write(
        tmp_path / 'jw_nrclong_cal.fits',
        TELESCOP='JWST',
        INSTRUME='NIRCAM',
        DETECTOR='NRCBLONG',
    )
    assert open_datamodel(path).image_kind == 'long'


def test_open_datamodel_miri(tmp_path: Path):
    path = _write(tmp_path / 'jw_miri_cal.fits', TELESCOP='JWST', INSTRUME='MIRI')
    model = open_datamodel(path)
    assert isinstance(model, MIRIDataModel)
    assert model.image_kind == 'miri'


def test_open_datamodel_hst_detectors(tmp_path: Path):
    wfc = open_datamodel(
        _write(
            tmp_path / 'a_flc.fits',
            TELESCOP='HST',
            INSTRUME='ACS',
            DETECTOR='WFC',
        )
    )
    hrc = open_datamodel(
        _write(
            tmp_path / 'b_flt.fits',
            TELESCOP='HST',
            INSTRUME='ACS',
            DETECTOR='HRC',
        )
    )
    uvis = open_datamodel(
        _write(
            tmp_path / 'c_flc.fits',
            TELESCOP='HST',
            INSTRUME='WFC3',
            DETECTOR='UVIS',
        )
    )
    ir = open_datamodel(
        _write(
            tmp_path / 'd_flt.fits',
            TELESCOP='HST',
            INSTRUME='WFC3',
            DETECTOR='IR',
        )
    )
    wfpc2 = open_datamodel(
        _write(tmp_path / 'e_c0m.fits', TELESCOP='HST', INSTRUME='WFPC2')
    )
    assert isinstance(wfc, ACSWFCDataModel)
    assert isinstance(hrc, ACSHRCDataModel)
    assert isinstance(uvis, WFC3UVISDataModel)
    assert isinstance(ir, WFC3IRDataModel)
    assert isinstance(wfpc2, WFPC2DataModel)
    assert wfc.image_kind == 'acs'
    assert hrc.image_kind == 'acs'
    assert uvis.image_kind == 'wfc3'
    assert ir.image_kind == 'wfc3_ir'
    assert wfpc2.image_kind == 'wfpc2'


def test_classify_image_kind_filename_tokens():
    assert classify_image_kind('x_nrcb1_jhat.fits') == 'short'
    assert classify_image_kind('x_nrcblong_jhat.fits') == 'long'
    assert classify_image_kind('x_mirimage_jhat.fits') == 'miri'
    assert classify_image_kind('r0001_0001_wfi06_f184_cal.asdf') == 'wfi'
    assert classify_image_kind('euclid_nisp_nir_j.fits') == 'nisp'
    assert classify_image_kind('euclid_vis_ie.fits') == 'vis'


def test_open_datamodel_euclid_and_roman(tmp_path: Path):
    from st123.datamodels import (
        EuclidNIRDataModel,
        EuclidVISDataModel,
        RomanWFIDataModel,
    )

    vis = open_datamodel(
        _write(
            tmp_path / 'euclid_vis_cal.fits',
            TELESCOP='Euclid',
            INSTRUME='VIS',
            FILTER='VIS',
        )
    )
    nisp = open_datamodel(
        _write(
            tmp_path / 'euclid_nisp_cal.fits',
            TELESCOP='Euclid',
            INSTRUME='NISP',
            FILTER='NIR_J',
            FWA_POS='J',
            GWA_POS='OPEN',
        )
    )
    wfi = open_datamodel(
        _write(
            tmp_path / 'r0001_0001_wfi06_f158_cal.fits',
            TELESCOP='Roman',
            INSTRUME='WFI',
            FILTER='F158',
            DETECTOR='WFI06',
        )
    )
    assert isinstance(vis, EuclidVISDataModel)
    assert vis.is_euclid
    assert vis.image_kind == 'vis'
    assert vis.wavelength_um == pytest.approx(0.725)
    assert isinstance(nisp, EuclidNIRDataModel)
    assert nisp.filter_name == 'je'
    assert nisp.is_imaging()
    assert nisp.wavelength_um == pytest.approx(1.367)
    assert isinstance(wfi, RomanWFIDataModel)
    assert wfi.is_roman
    assert wfi.filter_name == 'f158'
    assert wfi.wavelength_um == pytest.approx(1.577)
    asdf_name = tmp_path / 'r0012301008002013005_0005_wfi06_f184_cal.asdf'
    asdf_model = open_datamodel(asdf_name)
    assert isinstance(asdf_model, RomanWFIDataModel)
    assert asdf_model.filter_name == 'f184'
    assert asdf_model.is_imaging()
    assert classify_image_kind(asdf_name) == 'wfi'


def test_instrument_from_path_dispatches(tmp_path: Path):
    path = _write(
        tmp_path / 'jw_nrc_cal.fits',
        TELESCOP='JWST',
        INSTRUME='NIRCAM',
    )
    model = InstrumentDataModel.from_path(path)
    assert isinstance(model, NIRCamDataModel)
    assert isinstance(model, JWSTDataModel)
    assert isinstance(model, InstrumentDataModel)


def test_hst_generic_for_unknown_detector(tmp_path: Path):
    path = _write(
        tmp_path / 'sbc_flt.fits',
        TELESCOP='HST',
        INSTRUME='ACS',
        DETECTOR='SBC',
    )
    model = open_datamodel(path)
    assert isinstance(model, HSTDataModel)
    assert not isinstance(model, ACSWFCDataModel)
    assert not isinstance(model, ACSHRCDataModel)
    assert model.image_kind == 'acs'


def test_as_datamodel_identity(tmp_path: Path):
    from st123.datamodels import as_datamodel

    path = _write(
        tmp_path / 'jw_nrc_cal.fits',
        TELESCOP='JWST',
        INSTRUME='NIRCAM',
        FILTER='F150W',
        DETECTOR='NRCA1',
    )
    model = open_datamodel(path)
    assert as_datamodel(model) is model
    again = as_datamodel(path)
    assert isinstance(again, NIRCamDataModel)
    assert again.filter_name == 'f150w'
    assert again.instrument_name == 'nircam'
    assert again.keyword('FILTER') == 'F150W'
    assert again.sci_wcs().naxis == 2


def test_nircam_science_filter_prefers_pupil_wheel():
    assert NIRCamDataModel.science_filter('F444W', 'F405N') == 'f405n'
    assert NIRCamDataModel.science_filter('F150W2', 'F164N') == 'f164n'
    assert NIRCamDataModel.science_filter('F322W2', 'F323N') == 'f323n'
    assert NIRCamDataModel.science_filter('F444W', 'CLEAR') == 'f444w'
    assert NIRCamDataModel.science_filter('F150W2', 'CLEARP') == 'f150w2'
    assert NIRCamDataModel.science_filter('F200W', None) == 'f200w'
    assert NIRCamDataModel.science_filter('F150W', 'GRISMR') == 'f150w'
    with pytest.raises(KeyError):
        NIRCamDataModel.science_filter(None, 'CLEAR')


def test_nircam_filter_name_uses_pupil_not_filter_keyword(tmp_path: Path):
    path = _write(
        tmp_path / 'jw_nrcblong_f444w_f405n.fits',
        TELESCOP='JWST',
        INSTRUME='NIRCAM',
        DETECTOR='NRCBLONG',
        FILTER='F444W',
        PUPIL='F405N',
    )
    model = open_datamodel(path)
    assert isinstance(model, NIRCamDataModel)
    assert model.keyword('FILTER') == 'F444W'
    assert model.pupil == 'F405N'
    assert model.filter_name == 'f405n'
    assert NIRCamDataModel.l3_coadd_basename(0, 'sn', model.filter_name) == (
        'coadd_0_sn_nircam_f405n_i2d.fits'
    )

    wide = _write(
        tmp_path / 'jw_nrcblong_f444w.fits',
        TELESCOP='JWST',
        INSTRUME='NIRCAM',
        DETECTOR='NRCBLONG',
        FILTER='F444W',
        PUPIL='CLEAR',
    )
    assert open_datamodel(wide).filter_name == 'f444w'


def test_wfpc2_c0m_c1m_one_datamodel(tmp_path: Path):
    sci = tmp_path / 'u9ob0101m_c0m.fits'
    dq = tmp_path / 'u9ob0101m_c1m.fits'
    pri = fits.PrimaryHDU(
        header=fits.Header(
            {'TELESCOP': 'HST', 'INSTRUME': 'WFPC2', 'FILTNAM1': 'F814W'}
        )
    )
    sci_h = fits.Header(
        {
            'CRPIX1': 8.0,
            'CRPIX2': 8.0,
            'CRVAL1': 180.0,
            'CRVAL2': 0.0,
            'CD1_1': -1e-5,
            'CD1_2': 0.0,
            'CD2_1': 0.0,
            'CD2_2': 1e-5,
            'CTYPE1': 'RA---TAN',
            'CTYPE2': 'DEC--TAN',
        }
    )
    fits.HDUList(
        [pri, fits.ImageHDU(np.ones((16, 16), dtype=np.float32), header=sci_h, name='SCI')]
    ).writeto(sci)
    fits.HDUList(
        [
            fits.PrimaryHDU(header=fits.Header({'TELESCOP': 'HST', 'INSTRUME': 'WFPC2'})),
            fits.ImageHDU(np.zeros((16, 16), dtype=np.int16), name='SCI'),
        ]
    ).writeto(dq)

    from_sci = open_datamodel(sci)
    from_dq = open_datamodel(dq)
    assert isinstance(from_sci, WFPC2DataModel)
    assert isinstance(from_dq, WFPC2DataModel)
    assert from_sci.path.resolve() == sci.resolve()
    assert from_dq.path.resolve() == sci.resolve()
    assert from_sci.dq_path.resolve() == dq.resolve()
    assert from_dq.dq_path.resolve() == dq.resolve()
    assert from_sci.has_dq()
    assert from_sci.filter_name == 'f814w'
    with from_sci.open() as hdul:
        sci_hdu = hdul['SCI']
        dq_arr = from_sci.matching_dq_array(hdul, sci_hdu, 1)
    assert dq_arr.shape == (16, 16)
    with from_sci.open() as hdul:
        assert hdul[0].header.get('ST123SAN') is True
    assert dq_arr.shape == (16, 16)
    assert from_sci.exptime is None
    assert from_sci.distortion_keywords()['CTYPE1'] == 'RA---TAN'
    poly = from_sci.sky_polygon()
    assert len(poly.exterior.coords) >= 4


def test_datamodel_metadata_accessors(tmp_path: Path):
    from st123.datamodels import as_datamodel, as_datamodels, path_of
    from st123.utils import helpers

    path = tmp_path / 'jw_nrc_cal.fits'
    data = np.ones((8, 8), dtype=np.float32)
    primary = fits.PrimaryHDU(
        header=fits.Header(
            {
                'TELESCOP': 'JWST',
                'INSTRUME': 'NIRCAM',
                'FILTER': 'F150W',
                'DETECTOR': 'NRCA1',
                'MODULE': 'A',
                'EFFEXPTM': 42.0,
                'VISIT_ID': 'V009',
                'PUPIL': 'CLEAR',
                'DATE-OBS': '2024-01-02',
                'TIME-OBS': '03:04:05',
                'IDCTAB': 'n/a',
            }
        )
    )
    sci_h = fits.Header(
        {
            'CRPIX1': 4.0,
            'CRPIX2': 4.0,
            'CRVAL1': 10.0,
            'CRVAL2': 20.0,
            'CD1_1': -1e-5,
            'CD1_2': 0.0,
            'CD2_1': 0.0,
            'CD2_2': 1e-5,
            'CTYPE1': 'RA---TAN-SIP',
            'CTYPE2': 'DEC--TAN-SIP',
            'A_ORDER': 2,
            'B_ORDER': 2,
            'S_REGION': (
                'POLYGON ICRS 10.0 20.0 10.01 20.0 10.01 20.01 10.0 20.01'
            ),
            'PHOTPLAM': 15000.0,
            'MJD-AVG': 60300.5,
        }
    )
    fits.HDUList(
        [primary, fits.ImageHDU(data, header=sci_h, name='SCI')]
    ).writeto(path)

    model = as_datamodel(path)
    assert model.exptime == 42.0
    assert model.wavelength_um == pytest.approx(1.5)
    assert model.visit_id == 'V009'
    assert model.obs_datetime == '2024-01-02T03:04:05'
    assert model.mjd == pytest.approx(60300.5)
    assert model.pupil == 'CLEAR'
    assert 'POLYGON ICRS' in model.s_region
    assert model.distortion_keywords()['A_ORDER'] == 2
    with model.open() as hdul:
        assert hdul[0].header.get('ST123SAN') is True
    assert helpers.get_filter(model) == 'f150w'
    assert helpers.get_instrument(model) == 'nircam'
    assert path_of(model) == path
    models = as_datamodels([model, path])
    assert models[0] is model
    assert isinstance(models[1], NIRCamDataModel)


def test_wavelength_um_from_photometric_headers(tmp_path: Path):
    missing = _write(tmp_path / 'no_wave.fits', TELESCOP='JWST', INSTRUME='MIRI')
    assert open_datamodel(missing).wavelength_um == float('inf')

    microns = _write(
        tmp_path / 'wavelen.fits',
        TELESCOP='JWST',
        INSTRUME='MIRI',
        WAVELEN=7.7,
    )
    assert open_datamodel(microns).wavelength_um == pytest.approx(7.7)

    angstroms = _write(
        tmp_path / 'hst_photplam.fits',
        TELESCOP='HST',
        INSTRUME='WFC3',
        DETECTOR='UVIS',
        PHOTPLAM=8140.0,
    )
    assert open_datamodel(angstroms).wavelength_um == pytest.approx(0.814)


def test_l3_coadd_basename_is_datamodel_driven():
    assert NIRCamDataModel.L3_EXTENSION == 'i2d'
    assert MIRIDataModel.L3_EXTENSION == 'i2d'
    assert ACSDataModel.L3_EXTENSION == 'drc'
    assert WFC3UVISDataModel.L3_EXTENSION == 'drc'
    assert WFC3IRDataModel.L3_EXTENSION == 'drz'
    assert WFPC2DataModel.L3_EXTENSION == 'drz'
    assert EuclidDataModel.L3_EXTENSION == 'i2d'
    assert EuclidVISDataModel.L3_EXTENSION == 'i2d'
    assert EuclidNIRDataModel.L3_EXTENSION == 'i2d'
    assert RomanDataModel.L3_EXTENSION == 'i2d'
    assert RomanWFIDataModel.L3_EXTENSION == 'i2d'

    assert NIRCamDataModel.l3_instrument_token() == 'nircam'
    assert MIRIDataModel.l3_instrument_token() == 'miri'
    assert ACSDataModel.l3_instrument_token() == 'acs'
    assert EuclidVISDataModel.l3_instrument_token() == 'vis'
    assert EuclidNIRDataModel.l3_instrument_token() == 'nisp'
    assert RomanWFIDataModel.l3_instrument_token() == 'wfi'

    assert NIRCamDataModel.l3_coadd_basename(0, 'sn', 'F150W2') == (
        'coadd_0_sn_nircam_f150w2_i2d.fits'
    )
    assert MIRIDataModel.l3_coadd_basename(0, 'sn', 'F770W') == (
        'coadd_0_sn_miri_f770w_i2d.fits'
    )
    assert ACSDataModel.l3_coadd_basename(0, 'sn', 'F814W') == (
        'coadd_0_sn_acs_f814w_drc.fits'
    )
    assert WFC3IRDataModel.l3_coadd_basename(0, 0, 'F160W') == (
        'coadd_0_0_wfc3_f160w_drz.fits'
    )
    assert WFPC2DataModel.l3_coadd_basename(
        1, 'full', 'F814W', visit='u6ea09'
    ) == 'coadd_1_full_wfpc2_f814w_u6ea09_drz.fits'
    assert EuclidVISDataModel.l3_coadd_basename(0, 0, 'VIS') == (
        'coadd_0_0_vis_vis_i2d.fits'
    )
    assert EuclidNIRDataModel.l3_coadd_basename(0, 1, 'YE') == (
        'coadd_0_1_nisp_ye_i2d.fits'
    )
    assert EuclidDataModel.l3_coadd_basename_for_filter(0, 2, 'NIR_J') == (
        'coadd_0_2_nisp_je_i2d.fits'
    )
    assert RomanWFIDataModel.l3_coadd_basename(0, 0, 'F146') == (
        'coadd_0_0_wfi_f146_i2d.fits'
    )

    assert NIRCamDataModel.l3_coadd_glob() == 'coadd_*_*_nircam_*_i2d.fits'
    assert MIRIDataModel.l3_coadd_glob() == 'coadd_*_*_miri_*_i2d.fits'
    assert EuclidVISDataModel.l3_coadd_glob(filter_name='VIS') == (
        'coadd_*_*_vis_vis_i2d.fits'
    )
    assert RomanWFIDataModel.l3_coadd_glob() == 'coadd_*_*_wfi_*_i2d.fits'
    parsed = InstrumentDataModel.parse_l3_coadd_name(
        'coadd_0_sn_nircam_f150w2_i2d.fits'
    )
    assert parsed is not None
    assert parsed['instrument'] == 'nircam'
    assert parsed['filter'] == 'f150w2'
    assert parsed['extension'] == 'i2d'
    legacy = InstrumentDataModel.parse_l3_coadd_name('coadd_0_sn_f200w_i2d.fits')
    assert legacy is not None
    assert legacy['instrument'] is None
    assert legacy['filter'] == 'f200w'

    assert InstrumentDataModel.class_for_l3('NIRCAM') is NIRCamDataModel
    assert InstrumentDataModel.class_for_l3('nrc') is NIRCamDataModel
    assert InstrumentDataModel.class_for_l3('MIRI') is MIRIDataModel
    assert InstrumentDataModel.class_for_l3(None, filter_name='F770W') is MIRIDataModel
    assert InstrumentDataModel.class_for_l3('WFC3', filter_name='F160W') is (
        WFC3IRDataModel
    )
    assert InstrumentDataModel.class_for_l3('WFC3', filter_name='F814W') is (
        WFC3UVISDataModel
    )
    assert InstrumentDataModel.class_for_l3('WFPC2') is WFPC2DataModel
    assert InstrumentDataModel.class_for_l3('VIS') is EuclidVISDataModel
    assert InstrumentDataModel.class_for_l3('WFI') is RomanWFIDataModel
    with pytest.raises(ValueError):
        JWSTDataModel.l3_instrument_token()
    with pytest.raises(ValueError):
        InstrumentDataModel.class_for_l3()


def _tan_sci(shape, crval):
    ny, nx = shape
    hdr = fits.Header(
        {
            'CRPIX1': (nx + 1) / 2.0,
            'CRPIX2': (ny + 1) / 2.0,
            'CRVAL1': crval[0],
            'CRVAL2': crval[1],
            'CD1_1': -0.1 / 3600.0,
            'CD1_2': 0.0,
            'CD2_1': 0.0,
            'CD2_2': 0.1 / 3600.0,
            'CTYPE1': 'RA---TAN',
            'CTYPE2': 'DEC--TAN',
        }
    )
    return fits.ImageHDU(np.ones(shape, dtype=np.float32), header=hdr, name='SCI')


def test_sky_polygon_covers_every_wfpc2_chip(tmp_path: Path):
    """The footprint is the whole detector, not the first SCI chip."""
    path = tmp_path / 'u6eaa301r_c0m.fits'
    pri = fits.PrimaryHDU(
        header=fits.Header(
            {
                'TELESCOP': 'HST',
                'INSTRUME': 'WFPC2',
                'FILTNAM1': 'F814W',
            }
        )
    )
    # PC-sized chip and a WF chip offset by 100 arcsec. First-chip-only
    # area misses the second chip.
    fits.HDUList(
        [pri, _tan_sci((800, 800), (150.0, 2.0)), _tan_sci((800, 800), (150.03, 2.0))]
    ).writeto(path)
    poly = open_datamodel(path).sky_polygon()
    assert poly.geom_type == 'MultiPolygon'
    assert poly.area > 0
    one_path = tmp_path / 'one_c0m.fits'
    fits.HDUList(
        [pri, _tan_sci((800, 800), (150.0, 2.0))]
    ).writeto(one_path)
    assert poly.area > open_datamodel(one_path).sky_polygon().area * 1.5
    assert len(open_datamodel(path).readout_chips()) == 2


def test_readout_chips_acs_wfc_and_wfc3_subarray(tmp_path: Path):
    """Two ACS/WFC chips count. A UVIS subarray ignores a full-frame S_REGION."""
    pri = fits.PrimaryHDU(
        header=fits.Header({'TELESCOP': 'HST', 'INSTRUME': 'ACS', 'FILTER1': 'F814W'})
    )
    chip1 = _tan_sci((2048, 4096), (344.30, -41.03))
    # Second chip is offset by more than its width so the union is both
    # detectors, not a single overlapping footprint.
    chip2 = _tan_sci((2048, 4096), (344.55, -41.03))
    chip1.header['CCDCHIP'] = 1
    chip2.header['CCDCHIP'] = 2
    chip1.header['EXTVER'] = 1
    chip2.header['EXTVER'] = 2
    acs = tmp_path / 'jey348lpq_flc.fits'
    fits.HDUList([pri, chip1, chip2]).writeto(acs)
    chips = open_datamodel(acs).readout_chips()
    assert len(chips) == 2
    assert {c['ccdchip'] for c in chips} == {1, 2}
    one = open_datamodel(acs).readout_chips()[0]['polygon'].area
    # Both chips enter the epoch footprint. Adjacent chips union to one
    # polygon; a gap leaves a MultiPolygon. Either way the area is both.
    assert open_datamodel(acs).sky_polygon().area > one * 1.5

    # 512x512 UVIS window. The header S_REGION claims the full chip.
    sub_pri = fits.PrimaryHDU(
        header=fits.Header(
            {
                'TELESCOP': 'HST',
                'INSTRUME': 'WFC3',
                'FILTER': 'F438W',
                'DETECTOR': 'UVIS',
                'SUBARRAY': True,
                'APERTURE': 'UVIS2-C512C-SUB',
            }
        )
    )
    window = _tan_sci((512, 512), (344.37, -40.99))
    window.header['S_REGION'] = (
        'POLYGON ICRS 344.0 -41.2 344.8 -41.2 344.8 -40.6 344.0 -40.6'
    )
    sub = tmp_path / 'ifpv04q3q_flc.fits'
    fits.HDUList([sub_pri, window]).writeto(sub)
    model = open_datamodel(sub)
    got = model.readout_chips()
    assert len(got) == 1
    assert got[0]['shape'] == (512, 512)
    # Window is 512 * 0.1 arcsec on a side (~0.014 deg). The bogus
    # S_REGION is 0.8 x 0.6 deg, so a WCS footprint is far smaller.
    assert model.sky_polygon().area < 0.01


def test_readout_chips_skip_euclid_dq_layers(tmp_path: Path):
    """NISP ``DET*.SCI`` is a chip. The matching ``*.DQ`` layer is not."""
    pri = fits.PrimaryHDU(
        header=fits.Header({'TELESCOP': 'EUCLID', 'INSTRUME': 'NISP', 'FILTER': 'Y'})
    )
    sci = _tan_sci((2040, 2040), (150.0, 2.0))
    sci.header['EXTNAME'] = 'DET11.SCI'
    sci.header['EXTVER'] = 1
    dq = fits.ImageHDU(np.zeros((2040, 2040), dtype=np.int16), name='DET11.DQ')
    path = tmp_path / 'nisp_y.fits'
    fits.HDUList([pri, sci, dq]).writeto(path)
    chips = open_datamodel(path).readout_chips()
    assert len(chips) == 1
    assert chips[0]['extname'] == 'DET11.SCI'

