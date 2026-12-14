"""Unit tests for DOLPHOT artificial star tests (ASTs)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from st123.stages.photometry import dolphot_ast as ast


def test_write_ast_paramfile_preserves_science_globals(tmp_path: Path):
    science = tmp_path / 'dolphot.param'
    science.write_text(
        'Nimg = 2\n'
        'img0_file = ref\n'
        'img1_file = a\n'
        'FitSky = 2\n'
        'Force1 = 1\n'
        'UseWCS = 2\n'
        'ACSuseCTE = 0\n'
        'WFC3useCTE = 0\n'
        'WFPC2useCTE = 1\n'
    )
    out = ast.write_ast_paramfile(
        science,
        tmp_path / 'dolphot_ast.param',
        config=ast.AstParamConfig(
            fake_stars='fakelist.txt',
            fake_out='ast.fake',
            use_phot='run.phot',
            fake_match=2.5,
        ),
    )
    text = out.read_text()
    assert 'FitSky = 2' in text
    assert 'Force1 = 1' in text
    assert 'UseWCS = 2' in text
    assert 'ACSuseCTE = 0' in text
    assert 'FakeStars = fakelist.txt' in text
    assert 'FakeOut = ast.fake' in text
    assert 'UsePhot = run.phot' in text
    assert 'FakeMatch = 2.5' in text
    assert 'RandomFake = 1' in text


def test_apply_gst_cuts_phat_like():
    snr = np.array([10.0, 3.0, 8.0, 20.0])
    sharp = np.array([0.01, 0.01, 0.5, 0.02])
    crowd = np.array([0.1, 0.1, 0.1, 3.0])
    typ = np.array([1, 1, 1, 1])
    mag = np.array([20.0, 21.0, 22.0, 19.0])
    mask = ast.apply_gst_cuts(snr, sharp, crowd, typ, mag, cuts=ast.GstCuts.phat())
    assert mask.tolist() == [True, False, False, False]


def test_completeness_and_limits_tiny_catalog():
    rng = np.random.default_rng(0)
    mag_in = np.linspace(18.0, 27.0, 400)
    # Bright complete, faint incomplete.
    p = 1.0 / (1.0 + np.exp((mag_in - 24.5) / 0.35))
    recovered_raw = rng.random(mag_in.shape) < p
    recovered_gst = recovered_raw & (rng.random(mag_in.shape) < 0.9)
    mag_out = mag_in + rng.normal(0.0, 0.05, size=mag_in.shape)
    mag_out = np.where(recovered_raw, mag_out, 99.999)
    magerr = np.full(mag_in.shape, 0.04)
    result = ast.analyze_recovery_arrays(
        mag_in,
        mag_out,
        magerr,
        recovered_raw,
        recovered_gst,
        camera='ACS',
        filter='F555W',
        bin_width=0.5,
        ab_vega_offset=0.0,
    )
    assert result.n_injected == 400
    assert result.n_recovered_raw > 50
    assert result.mag_50_gst is not None
    assert 23.0 < result.mag_50_gst < 26.0
    assert result.mag_80_gst is not None
    assert result.mag_80_gst < result.mag_50_gst
    assert result.error_floor is not None
    assert result.error_floor.a > 0.5


def test_fit_error_floor_recovers_injected_model():
    rng = np.random.default_rng(1)
    n = 800
    sigma = rng.uniform(0.01, 0.08, size=n)
    a_true, s0_true = 1.3, 0.03
    sigma_true = np.sqrt((a_true * sigma) ** 2 + s0_true**2)
    delta = rng.normal(0.0, 1.0, size=n) * sigma_true
    fit = ast.fit_error_floor(delta, sigma, min_stars=100)
    assert fit is not None
    assert fit.a == pytest.approx(a_true, rel=0.35)
    assert fit.sigma_0 == pytest.approx(s0_true, abs=0.04)
    calibrated = ast.apply_error_floor_to_sigma(sigma, fit)
    pull = delta / calibrated
    assert abs(ast._nmad(pull) - 1.0) < 0.15


def test_parse_fake_catalog_simple(tmp_path: Path):
    nimg = 2
    # prefix = 4 + 2*nimg = 8; recovered object block 12 cols; pad extras
    lines = []
    for i in range(5):
        # input
        parts = [0, 1, 10.0 + i, 20.0 + i]
        for j in range(nimg):
            parts.extend([100.0, 20.0 + 0.1 * i + 0.01 * j])
        # recovered (object cols) -- SNR>0 for first 3
        snr = 10.0 if i < 3 else 0.0
        rec = [0, 1, 10.1 + i, 20.1 + i, 1.0, snr, 0.01, 0.0, 0, 0.1, 1, 1]
        rec.extend([0.0] * 4)
        parts.extend(rec)
        lines.append(' '.join(str(x) for x in parts))
    fake = tmp_path / 'ast.fake'
    fake.write_text('\n'.join(lines) + '\n')
    parsed = ast.parse_fake_catalog_simple(fake, nimg=nimg)
    assert parsed['ext'].shape == (5,)
    assert parsed['mag_in_img'].shape == (5, 2)
    assert int(np.count_nonzero(parsed['recovered_raw'])) == 3

    table = ast.load_fake_recovery_table(
        fake,
        nimg=nimg,
        mag_in_image_index0=0,
        mag_out_col0=4,  # chi; not a mag -- exercise path
        cuts=ast.GstCuts(snr_min=4.0, sharp2_max=0.1, crowd_max=2.25, type_max=1),
    )
    assert table['mag_in'].shape == (5,)


def test_write_stratified_fakelist(tmp_path: Path):
    # Tiny fake FITS for placement.
    from astropy.io import fits

    chip = tmp_path / 'chip1.fits'
    fits.PrimaryHDU(np.zeros((64, 64), dtype=np.float32)).writeto(chip)
    frames = [
        ast.FrameMeta(
            index_1based=1,
            base='chip1',
            path=chip,
            camera='ACS',
            filter='F555W',
            dol_tag=1.0,
            chip=1,
            zp_ab=25.0,
            photflam=1e-19,
            photplam=5300.0,
            exptime=100.0,
        ),
        ast.FrameMeta(
            index_1based=2,
            base='chip2',
            path=chip,
            camera='ACS',
            filter='F814W',
            dol_tag=1.0,
            chip=1,
            zp_ab=25.0,
            photflam=1e-19,
            photplam=8000.0,
            exptime=100.0,
        ),
    ]
    out = ast.write_stratified_fakelist(
        tmp_path / 'fakelist.txt',
        frames,
        nstar=20,
        mag_min=20.0,
        mag_max=24.0,
        seed=7,
        fake_pad=2.0,
    )
    rows = [ln for ln in out.read_text().splitlines() if ln.strip()]
    assert len(rows) >= 20
    # ext chip x y + ACS F555W + ACS F814W (table order)
    cols = rows[0].split()
    assert len(cols) >= 6


def test_write_stratified_fakelist_img0_overlap(tmp_path: Path):
    """FakeStars XY must be img0 pixels that land on place_on FOV."""
    from astropy.io import fits
    from astropy.wcs import WCS

    def _wcs_header(crval1: float, crval2: float, naxis: int = 64) -> fits.Header:
        hdr = fits.Header()
        hdr['NAXIS'] = 2
        hdr['NAXIS1'] = naxis
        hdr['NAXIS2'] = naxis
        hdr['CTYPE1'] = 'RA---TAN'
        hdr['CTYPE2'] = 'DEC--TAN'
        hdr['CRPIX1'] = naxis / 2.0
        hdr['CRPIX2'] = naxis / 2.0
        hdr['CRVAL1'] = crval1
        hdr['CRVAL2'] = crval2
        hdr['CD1_1'] = -0.05 / 3600.0
        hdr['CD1_2'] = 0.0
        hdr['CD2_1'] = 0.0
        hdr['CD2_2'] = 0.05 / 3600.0
        return hdr

    # img0 covers a larger field; sci chip covers only the left half in sky.
    ref = tmp_path / 'ref.fits'
    sci = tmp_path / 'sci.fits'
    fits.PrimaryHDU(
        np.zeros((80, 80), dtype=np.float32),
        header=_wcs_header(210.0, 54.0, naxis=80),
    ).writeto(ref)
    # Shift CRPIX so sci FOV maps to x<40 on the reference.
    sci_hdr = _wcs_header(210.0, 54.0, naxis=40)
    # Match sky at ref pixel (20,40) to sci center.
    wref = WCS(_wcs_header(210.0, 54.0, naxis=80), naxis=2)
    sky = wref.pixel_to_world(20.0, 40.0)
    sci_hdr['CRVAL1'] = float(sky.ra.deg)
    sci_hdr['CRVAL2'] = float(sky.dec.deg)
    sci_hdr['CRPIX1'] = 20.0
    sci_hdr['CRPIX2'] = 20.0
    fits.PrimaryHDU(np.zeros((40, 40), dtype=np.float32), header=sci_hdr).writeto(sci)

    frames = [
        ast.FrameMeta(
            index_1based=1,
            base='sci',
            path=sci,
            camera='WFC3',
            filter='F555W',
            dol_tag=1.0,
            chip=1,
            zp_ab=25.0,
            photflam=1e-19,
            photplam=5300.0,
            exptime=100.0,
        )
    ]
    out = ast.write_stratified_fakelist(
        tmp_path / 'fakelist.txt',
        frames,
        nstar=40,
        mag_min=20.0,
        mag_max=24.0,
        seed=3,
        fake_pad=2.0,
        place_on=frames,
        ref_path=ref,
        filt1='F555W',
        filt2='F555W',
    )
    rows = [ln.split() for ln in out.read_text().splitlines() if ln.strip()]
    assert len(rows) == 40
    xs = np.array([float(r[2]) for r in rows])
    ys = np.array([float(r[3]) for r in rows])
    assert np.all(xs >= 0.0) and np.all(xs <= 80.0)
    assert np.all(ys >= 0.0) and np.all(ys <= 80.0)
    # Overlap filter should concentrate stars near the sci footprint (leftish).
    assert float(np.median(xs)) < 45.0


def test_diagnose_camera_tags_warns_when_untagged():
    frames = [
        ast.FrameMeta(
            index_1based=1,
            base='a',
            path=Path('a.fits'),
            camera='ACS',
            filter='F555W',
            dol_tag=None,
            chip=1,
            zp_ab=None,
            photflam=None,
            photplam=None,
            exptime=None,
        )
    ]
    diag = ast.diagnose_camera_tags(frames)
    assert diag['ok'] is False
    assert diag['warnings']


def test_prepare_ast_workdir_symlinks(tmp_path: Path):
    science = tmp_path / 'hst_0_0'
    science.mkdir()
    (science / 'dolphot.param').write_text(
        'Nimg = 1\nimg0_file = ref\nimg1_file = sci\nFitSky = 2\nForce1 = 1\n'
    )
    (science / 'hst_0_0.phot').write_text('0 1 1 1 1 10 0 0 0 0.1 1 1\n')
    (science / 'hst_0_0.phot.info').write_text('1 sets of output data\nsci\n  52000.0\n')
    (science / 'sci.fits').write_text('not-a-real-fits')
    ast_dir = tmp_path / 'ast'
    staged = ast.prepare_ast_workdir(science, ast_dir, phot_out='hst_0_0.phot')
    assert staged['param'].is_file()
    assert 'FakeStars' in staged['param'].read_text()
    assert (ast_dir / 'hst_0_0.phot').exists()
    assert (ast_dir / 'sci.fits').exists()


def test_run_ast_dolphot_refuses_repo_root(tmp_path: Path):
    # Simulate a repo root layout.
    (tmp_path / 'pyproject.toml').write_text('[project]\nname="st123"\n')
    (tmp_path / 'st123').mkdir()
    with pytest.raises(RuntimeError, match='repo root'):
        ast.run_ast_dolphot(tmp_path, phot_out='x.phot', dry_run=True)


def test_cli_prepare_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from st123.scripts import dolphot_ast as cli

    science = tmp_path / 'hst_0_0'
    science.mkdir()
    (science / 'dolphot.param').write_text(
        'Nimg = 1\n'
        'img0_file = ref\n'
        'img1_file = sci\n'
        'FitSky = 2\n'
        'Force1 = 1\n'
        'UseWCS = 2\n'
        'ACSuseCTE = 0\n'
        'WFC3useCTE = 0\n'
        'WFPC2useCTE = 1\n'
    )
    (science / 'hst_0_0.phot').write_text(
        '\n'.join(
            '0 1 {x} {y} 1.0 12.0 0.01 0.0 0 0.2 1 1'.format(x=10 + i, y=20 + i)
            for i in range(30)
        )
        + '\n'
    )
    (science / 'hst_0_0.phot.info').write_text('1 sets of output data\nsci\n  52000.0\n')
    from astropy.io import fits

    fits.PrimaryHDU(
        np.zeros((32, 32), dtype=np.float32),
        header=fits.Header(
            {
                'INSTRUME': 'ACS',
                'FILTER': 'F555W',
                'FILTER1': 'F555W',
                'FILTER2': 'CLEAR2L',
                'PHOTFLAM': 1.9e-19,
                'PHOTPLAM': 5360.0,
                'EXPTIME': 100.0,
                'DOL_ACS': 1,
                'CCDCHIP': 1,
            }
        ),
    ).writeto(science / 'sci.fits')

    rc = cli.main(
        [
            '--dir',
            str(science),
            '--mode',
            'prepare',
            '--ast-nstar',
            '12',
            '--dry-run',
            '-v',
        ]
    )
    assert rc == 0
    assert (science / 'ast' / 'fakelist.txt').is_file()
    assert (science / 'ast' / 'dolphot_ast.param').is_file()


def test_find_combined_filter_mag_cols(tmp_path: Path):
    from st123.scripts.dolphot_ast import _find_combined_filter_mag_cols

    cols = tmp_path / 'run.phot.columns'
    cols.write_text(
        '17. Instrumental VEGAMAG magnitude, ACS_F555W\n'
        '18. Transformed UBVRI magnitude, ACS_F555W\n'
        '19. Magnitude uncertainty, ACS_F555W\n'
        '43. Instrumental VEGAMAG magnitude, WFC3_F555W\n'
        '44. Transformed UBVRI magnitude, WFC3_F555W\n'
        '45. Magnitude uncertainty, WFC3_F555W\n'
    )
    mag, err, label = _find_combined_filter_mag_cols(cols, 'WFC3', 'F555W')
    assert label == 'WFC3_F555W'
    assert mag == 42
    assert err == 44


def test_snr_threshold_and_per_image_limit():
    # Bright detection stays detected; faint SNR maps to a brighter limit.
    det = ast.per_image_detection_and_limit(
        22.0, 0.05, 12.0, 0, snr_min=4.0, ast_limit_ab=26.0
    )
    assert det['detected'] is True
    assert np.isnan(det['mag_limit'])
    assert det['magerr_cal'] == pytest.approx(0.05, rel=0.01)

    floor = ast.ErrorFloorFit(a=1.5, sigma_0=0.02, n_stars=100, camera='ACS', filter='F555W')
    det2 = ast.per_image_detection_and_limit(
        22.0, 0.05, 12.0, 0, snr_min=4.0, error_floor=floor
    )
    assert det2['magerr_cal'] > 0.05

    nondet = ast.per_image_detection_and_limit(
        25.5, 0.4, 2.0, 0, snr_min=4.0, ast_limit_ab=26.0
    )
    assert nondet['detected'] is False
    # SNR extrapolates to m + 2.5 log10(2/4) = 25.5 - 0.752 = 24.75; AST=26
    # -> conservative min = 24.75
    assert nondet['mag_limit'] == pytest.approx(
        ast.snr_threshold_limit_abmag(25.5, 2.0, snr_min=4.0), abs=1e-6
    )


def test_apply_ast_calibration_to_measurements():
    from astropy.table import Table

    tab = Table(
        rows=[
            {
                'instrument': 'ACS',
                'filter': 'F555W',
                'mag': 21.0,
                'magerr': 0.03,
                'snr': 20.0,
                'flag': 0,
            },
            {
                'instrument': 'ACS',
                'filter': 'F555W',
                'mag': 26.0,
                'magerr': 0.5,
                'snr': 2.0,
                'flag': 0,
            },
        ]
    )
    floor = ast.ErrorFloorFit(a=1.2, sigma_0=0.01, n_stars=50, camera='ACS', filter='F555W')
    out = ast.apply_ast_calibration_to_measurements(
        tab,
        floors=[floor],
        limits_ab={('ACS', 'F555W'): 25.5},
        snr_min=4.0,
    )
    assert bool(out['detected'][0]) is True
    assert bool(out['detected'][1]) is False
    assert np.isfinite(out['magerr_cal'][0])
    assert np.isfinite(out['mag_limit'][1])


@pytest.mark.slow
def test_mini_ast_optional_slow():
    """Optional host test: skip unless DOLPHOT + a tiny prepared run exist."""
    pytest.skip('mini on-sky AST reserved for host validation roots')
