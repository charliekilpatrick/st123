"""Guards for the large-archive failures Mari hit in Dec 2026."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from astropy.io import fits
from astropy.io.fits.card import Undefined

from st123.datamodels.undefined_cards import (
    replace_undefined_cards,
    stage_fits_without_undefined,
)
from st123.stages.mosaic.hst_drizzle import drizzle_scratch_dir, mosaic_run_lock
from st123.stages.photometry.dolphot import (
    MosaicPhotJob,
    assign_phot_outdir_override,
)
from st123.utils.resources import cap_workers


def _tiny_fits(path: Path) -> None:
    hdr = fits.Header()
    hdr['TDDALPHA'] = Undefined()
    fits.PrimaryHDU(header=hdr).writeto(path)


def test_replace_undefined_cards_writes_zero(tmp_path: Path):
    path = tmp_path / 'frame.fits'
    _tiny_fits(path)
    keys = replace_undefined_cards(path)
    assert keys == ['TDDALPHA']
    with fits.open(path) as hdul:
        assert hdul[0].header['TDDALPHA'] == 0.0
        assert isinstance(hdul[0].header['TDDALPHA'], float)


def test_stage_fits_without_undefined_leaves_clean_file(tmp_path: Path):
    src = tmp_path / 'clean.fits'
    fits.PrimaryHDU().writeto(src)
    staged = stage_fits_without_undefined(src, tmp_path / 'work')
    assert staged == src.resolve()


def test_stage_fits_without_undefined_copies(tmp_path: Path):
    src = tmp_path / 'raw.fits'
    _tiny_fits(src)
    staged = stage_fits_without_undefined(src, tmp_path / 'work')
    assert staged.parent == (tmp_path / 'work').resolve()
    with fits.open(src) as hdul:
        assert isinstance(hdul[0].header.cards['TDDALPHA'].value, Undefined)
    with fits.open(staged) as hdul:
        assert hdul[0].header['TDDALPHA'] == 0.0


def test_cap_workers_drops_to_one_when_ram_is_tight():
    with patch(
        'st123.utils.resources.available_ram_bytes',
        return_value=2 * 1024 ** 3,
    ):
        assert cap_workers(8, 40) == 1


def test_cap_workers_keeps_request_when_ram_is_free():
    with patch(
        'st123.utils.resources.available_ram_bytes',
        return_value=64 * 1024 ** 3,
    ):
        assert cap_workers(8, 40) == 8
        assert cap_workers(8, 3) == 3


def test_assign_phot_outdir_keeps_multi_box_dirs(tmp_path: Path):
    jobs = []
    for group in (0, 1):
        jobs.append(
            MosaicPhotJob(
                group=group,
                box=0,
                refimage=tmp_path / f'ref_{group}.fits',
                frames=(),
                phot_outdir=tmp_path / f'hst_{group}_0',
                frame_list=tmp_path / 'frames.txt',
            )
        )
    kept, note = assign_phot_outdir_override(jobs, tmp_path / 'dolphot' / 'hst_0_0')
    assert note
    assert [job.phot_outdir for job in kept] == [
        tmp_path / 'hst_0_0',
        tmp_path / 'hst_1_0',
    ]


def test_assign_phot_outdir_overrides_single_box(tmp_path: Path):
    job = MosaicPhotJob(
        group=0,
        box=0,
        refimage=tmp_path / 'ref.fits',
        frames=(),
        phot_outdir=tmp_path / 'hst_0_0',
        frame_list=tmp_path / 'frames.txt',
    )
    out = tmp_path / 'custom'
    kept, note = assign_phot_outdir_override([job], out)
    assert note is None
    assert kept[0].phot_outdir == out


def test_drizzle_scratch_dir_includes_pid(tmp_path: Path):
    path = drizzle_scratch_dir(tmp_path, 'coadd_0_0_acs_f814w', pid=4242)
    assert path.name == '.drizzle_scratch_4242_coadd_0_0_acs_f814w'


def test_mosaic_run_lock_rejects_a_second_holder(tmp_path: Path):
    with mosaic_run_lock(tmp_path):
        with pytest.raises(RuntimeError, match='already running'):
            with mosaic_run_lock(tmp_path):
                pass
