#!/usr/bin/env python3
"""Artificial star tests (ASTs) for finished DOLPHOT photometry directories."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from st123.scripts.utils.options import (
    add_ast_args,
    add_base_dir,
    add_common_runtime,
    add_filters,
    add_instruments_arg,
    configure_logging_from_args,
    create_parser as build_parser,
    resolve_photometry_instrument,
)
from st123.utils.logging import shutdown_logging

logger = logging.getLogger(__name__)


def create_parser() -> argparse.ArgumentParser:
    parser = build_parser(
        description=(
            'Artificial star tests on finished DOLPHOT runs. Stages an AST '
            'workdir (FakeStars / FakeOut / UsePhot), injects stratified fake '
            'stars, runs dolphot, and writes completeness + error-floor '
            'products. Never runs dolphot with cwd in the st123 repo root.'
        ),
    )
    add_base_dir(
        parser,
        required=False,
        help=(
            'Project root. Used with --instruments to discover finished '
            'dolphot dirs when --dir is omitted.'
        ),
    )
    add_instruments_arg(
        parser,
        default=['hst'],
        help=(
            'Instrument filter for discovery (hst|acs|wfc3|wfpc2|nircam|...). '
            'Alias: --instrument.'
        ),
    )
    add_filters(parser, help='Optional camera-agnostic filter list (F555W,F814W).')
    add_ast_args(parser)
    add_common_runtime(parser, ncores=True, ncores_default=1, plot=True, verbose=True, dry_run=True)
    return parser


def _discover_runs(args: argparse.Namespace) -> list[Path]:
    if args.dirs:
        return [Path(p).expanduser().resolve() for p in args.dirs]
    if not args.base_dir:
        raise SystemExit('provide --base-dir or --dir')
    from st123.scripts.run_dolphot import discover_dolphot_runs

    instrument = getattr(args, 'instrument', None) or resolve_photometry_instrument(
        args.instruments
    )
    runs = discover_dolphot_runs(args.base_dir, instrument=instrument)
    return [r.outdir for r in runs]


def _parse_filters(args: argparse.Namespace) -> list[str] | None:
    raw = getattr(args, 'filters', None)
    if not raw:
        return None
    return [p.strip().upper() for p in str(raw).split(',') if p.strip()]


def _prepare_one(science_dir: Path, args: argparse.Namespace) -> dict[str, Path]:
    from st123.stages.photometry.dolphot_ast import (
        diagnose_camera_tags,
        estimate_crowding_percentiles,
        inventory_run_frames,
        prepare_ast_workdir,
        run_fakelist,
        select_representative_frames,
        write_stratified_fakelist,
    )

    ast_outdir = (
        Path(args.ast_outdir).expanduser().resolve()
        if args.ast_outdir
        else (science_dir / 'ast')
    )
    phot_name = f'{science_dir.name}.phot'
    staged = prepare_ast_workdir(
        science_dir,
        ast_outdir,
        phot_out=phot_name,
        fake_match=float(args.fake_match),
    )
    # Re-write param with caller FakePad.
    from st123.stages.photometry.dolphot_ast import AstParamConfig, write_ast_paramfile

    write_ast_paramfile(
        science_dir / 'dolphot.param',
        staged['param'],
        config=AstParamConfig(
            fake_stars=staged['fake_stars'].name,
            fake_out=staged['fake_out'].name,
            fake_match=float(args.fake_match),
            fake_pad=int(args.fake_pad),
            use_phot=phot_name,
        ),
    )

    frames = inventory_run_frames(science_dir)
    diag = diagnose_camera_tags(frames)
    diag_path = ast_outdir / 'camera_tags.json'
    diag_path.write_text(json.dumps(diag, indent=2) + '\n')
    for warning in diag.get('warnings', []):
        logger.warning('%s', warning)

    filt_allow = _parse_filters(args)
    place_on = None
    if int(args.subset_nimg) > 0:
        place_on = select_representative_frames(
            frames,
            filters=filt_allow,
            n_per_group=int(args.subset_nimg),
        )
        logger.info(
            'Placing ASTs on %d representative frames (subset-nimg=%d); '
            'FakeStars columns still match full Nimg=%d',
            len(place_on),
            int(args.subset_nimg),
            len(frames),
        )

    crowd = estimate_crowding_percentiles(science_dir / phot_name)
    crowd_path = ast_outdir / 'crowding_percentiles.json'
    crowd_path.write_text(json.dumps(crowd, indent=2) + '\n')
    crowd_levels = [crowd.get('p25', 0.0), crowd.get('p50', 0.0), crowd.get('p75', 0.0)]

    if args.use_fakelist_binary:
        # fakelist wants camera-qualified names for HST modules when possible.
        f1 = str(args.ast_filt1)
        f2 = str(args.ast_filt2)
        cam0 = (place_on or frames)[0].camera if (place_on or frames) else 'ACS'
        if '_' not in f1:
            f1 = f'{cam0}_{args.ast_filt1}'
        if '_' not in f2:
            f2 = f'{cam0}_{args.ast_filt2}'
        run_fakelist(
            phot_name,
            f1,
            f2,
            float(args.ast_mag_min),
            float(args.ast_mag_max),
            float(args.ast_color_min),
            float(args.ast_color_max),
            outfile=staged['fake_stars'],
            nstar=int(args.ast_nstar),
            seed=int(args.ast_seed),
            cwd=ast_outdir,
            dolphot_bin=args.dolphot_bin,
        )
    else:
        from st123.stages.photometry.dolphot_ast import resolve_img0_path

        ref_path = resolve_img0_path(science_dir)
        write_stratified_fakelist(
            staged['fake_stars'],
            frames,
            nstar=int(args.ast_nstar),
            mag_min=float(args.ast_mag_min),
            mag_max=float(args.ast_mag_max),
            color_min=float(args.ast_color_min),
            color_max=float(args.ast_color_max),
            filt1=str(args.ast_filt1),
            filt2=str(args.ast_filt2),
            seed=int(args.ast_seed),
            fake_pad=float(args.fake_pad),
            crowd_levels=crowd_levels,
            dolphot_bin=args.dolphot_bin,
            place_on=place_on,
            ref_path=ref_path,
        )
    logger.info('Wrote fakelist %s (%s)', staged['fake_stars'], staged['fake_stars'].stat().st_size)
    return staged


def _run_one(staged: dict[str, Path], science_dir: Path, args: argparse.Namespace) -> int:
    from st123.stages.photometry.dolphot_ast import run_ast_dolphot

    phot_name = f'{science_dir.name}.phot'
    return run_ast_dolphot(
        staged['outdir'],
        phot_out=phot_name,
        param_file='dolphot_ast.param',
        ncores=int(getattr(args, 'ncores', 1) or 1),
        dolphot_bin=args.dolphot_bin,
        dry_run=bool(getattr(args, 'dry_run', False)),
    )


def _analyze_one(staged: dict[str, Path], science_dir: Path, args: argparse.Namespace) -> int:
    from st123.stages.photometry.dolphot import parse_param_image_list
    from st123.stages.photometry.dolphot_ast import (
        GstCuts,
        ab_vega_offset_from_frame,
        analyze_recovery_arrays,
        inventory_run_frames,
        load_fake_recovery_table,
        plot_ast_diagnostics,
        write_ast_products,
    )

    fake_path = staged['fake_out']
    if not fake_path.is_file():
        # Default FakeOut name if prepare used a different staging root.
        alt = staged['outdir'] / 'ast.fake'
        if alt.is_file():
            fake_path = alt
        else:
            logger.error('missing FakeOut %s', fake_path)
            return 1

    _ref, bases = parse_param_image_list(science_dir / 'dolphot.param')
    nimg = len(bases)
    frames = inventory_run_frames(science_dir)
    cuts = GstCuts(
        snr_min=float(args.ast_snr_min),
        crowd_max=float(args.ast_crowd_max),
        sharp2_max=float(args.ast_sharp2_max),
    )
    filt_allow = _parse_filters(args)
    want_filts = {
        str(args.ast_filt1).upper(),
        str(args.ast_filt2).upper(),
    }
    if filt_allow:
        want_filts.update(filt_allow)

    # One analysis per (camera, filter). Prefer combined CAM_FILT columns
    # (survive partial chip overlap); fall back to the per-chip column with
    # the most GST recoveries in that group.
    seen: set[tuple[str, str]] = set()
    products_root = staged['outdir'] / 'products'
    products_root.mkdir(parents=True, exist_ok=True)
    columns = science_dir / f'{science_dir.name}.phot.columns'
    n_ok = 0
    import numpy as np

    for fr in frames:
        key = (fr.camera, fr.filter)
        if key in seen:
            continue
        if fr.filter.upper() not in want_filts:
            continue
        seen.add(key)
        group = [f for f in frames if (f.camera, f.filter) == key]
        img_index0 = fr.index_1based - 1

        mag_col, magerr_col, col_label = _resolve_ast_mag_cols(
            columns, fr.camera, fr.filter, group, fake_path, nimg=nimg, cuts=cuts
        )
        if mag_col is None:
            logger.warning(
                'No instrumental mag column for %s %s; skipping', fr.camera, fr.filter
            )
            continue

        parsed = load_fake_recovery_table(
            fake_path,
            nimg=nimg,
            mag_in_image_index0=img_index0,
            mag_out_col0=mag_col,
            magerr_out_col0=magerr_col,
            cuts=cuts,
        )
        mag_in = parsed['mag_in']
        mag_out = parsed['mag_out']
        magerr = parsed['magerr']
        recovered_raw = parsed['recovered_raw']
        recovered_gst = parsed['recovered_gst']

        offset = ab_vega_offset_from_frame(fr)
        result = analyze_recovery_arrays(
            mag_in,
            mag_out,
            magerr,
            recovered_raw,
            recovered_gst,
            camera=fr.camera,
            filter=fr.filter,
            ab_vega_offset=offset,
        )
        paths = write_ast_products(result, products_root)
        if getattr(args, 'plot', False):
            pull = None
            gst = recovered_gst
            sig = magerr
            ok = gst & np.isfinite(sig) & (sig > 0)
            if result.error_floor is not None:
                from st123.stages.photometry.dolphot_ast import apply_error_floor_to_sigma

                sig_use = apply_error_floor_to_sigma(sig, result.error_floor)
            else:
                sig_use = sig
            pull_vals = (mag_out - mag_in) / sig_use
            pull = (mag_in[ok], pull_vals[ok])
            plot_ast_diagnostics(
                result,
                products_root / f'ast_{fr.camera}_{fr.filter}.png'.lower(),
                pulls=pull,
            )
        logger.info(
            'AST %s %s (%s): N=%d raw=%d gst=%d mag50_gst=%s mag80_gst=%s floor=%s',
            fr.camera,
            fr.filter,
            col_label,
            result.n_injected,
            result.n_recovered_raw,
            result.n_recovered_gst,
            result.mag_50_gst,
            result.mag_80_gst,
            None
            if result.error_floor is None
            else f'a={result.error_floor.a:.3f},s0={result.error_floor.sigma_0:.4f}',
        )
        logger.info('Wrote %s', paths.get('summary'))
        n_ok += 1
    return 0 if n_ok else 1


def _parse_columns_file(columns_path: Path) -> list[tuple[int, str]]:
    if not columns_path.is_file():
        return []
    lines: list[tuple[int, str]] = []
    with columns_path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line or '. ' not in line:
                continue
            num, _, desc = line.partition('. ')
            try:
                idx1 = int(num)
            except ValueError:
                continue
            lines.append((idx1, desc))
    return lines


def _magerr_for_label(
    lines: list[tuple[int, str]], label: str, mag_idx0: int
) -> int:
    for idx1, desc in lines:
        if desc.startswith(f'Magnitude uncertainty, {label}'):
            return idx1 - 1
    for idx1, desc in lines:
        if label in desc and desc.startswith('Magnitude uncertainty,'):
            return idx1 - 1
    return mag_idx0 + 1


def _find_instrumental_mag_cols(
    columns_path: Path, image_base: str
) -> tuple[int | None, int | None]:
    """
    Return 0-based (mag, magerr) columns for *image_base* in the phot record.

    HST camera modules insert a transformed UBVRI column between instrumental
    VEGAMAG and magnitude uncertainty, so magerr is mag_index+2 in that case.
    """
    lines = _parse_columns_file(columns_path)
    if not lines:
        return None, None
    mag_idx0: int | None = None
    for idx1, desc in lines:
        if image_base not in desc:
            continue
        if desc.startswith(f'Instrumental VEGAMAG magnitude, {image_base}'):
            mag_idx0 = idx1 - 1
            break
        if desc.startswith(f'Instrumental magnitude, {image_base}'):
            mag_idx0 = idx1 - 1
            break
        if 'Instrumental' in desc and 'magnitude' in desc and 'Transformed' not in desc:
            mag_idx0 = idx1 - 1
            break
    if mag_idx0 is None:
        return None, None
    return mag_idx0, _magerr_for_label(lines, image_base, mag_idx0)


def _find_combined_filter_mag_cols(
    columns_path: Path, camera: str, filt: str
) -> tuple[int | None, int | None, str]:
    """Return combined ``CAM_FILT`` instrumental mag/err columns when present."""
    lines = _parse_columns_file(columns_path)
    if not lines:
        return None, None, ''
    label = f'{str(camera).upper()}_{str(filt).upper()}'
    mag_idx0: int | None = None
    for idx1, desc in lines:
        if desc.startswith(f'Instrumental VEGAMAG magnitude, {label}'):
            mag_idx0 = idx1 - 1
            break
        if desc.startswith(f'Instrumental magnitude, {label}'):
            mag_idx0 = idx1 - 1
            break
    if mag_idx0 is None:
        return None, None, label
    return mag_idx0, _magerr_for_label(lines, label, mag_idx0), label


def _resolve_ast_mag_cols(
    columns_path: Path,
    camera: str,
    filt: str,
    group: list,
    fake_path: Path,
    *,
    nimg: int,
    cuts,
) -> tuple[int | None, int | None, str]:
    """
    Prefer combined CAM_FILT columns; else the per-chip column with most GST hits.
    """
    from st123.stages.photometry.dolphot_ast import load_fake_recovery_table

    mag_c, err_c, label = _find_combined_filter_mag_cols(columns_path, camera, filt)
    if mag_c is not None:
        return mag_c, err_c, label

    best: tuple[int, int | None, int | None, str] = (-1, None, None, '')
    for fr in group:
        mag_i, err_i = _find_instrumental_mag_cols(columns_path, fr.base)
        if mag_i is None:
            continue
        parsed = load_fake_recovery_table(
            fake_path,
            nimg=nimg,
            mag_in_image_index0=fr.index_1based - 1,
            mag_out_col0=mag_i,
            magerr_out_col0=err_i,
            cuts=cuts,
        )
        n_gst = int(parsed['recovered_gst'].sum())
        if n_gst > best[0]:
            best = (n_gst, mag_i, err_i, fr.base)
    return best[1], best[2], best[3] or f'{camera}_{filt}'


def main(argv: list[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)
    # Prefer dataset logging root over the st123 checkout cwd.
    if not getattr(args, 'base_dir', None) and args.dirs:
        # .../target/dolphot/hst_0_0 -> .../target
        probe = Path(args.dirs[0]).expanduser().resolve()
        if probe.parent.name.lower() == 'dolphot':
            args.base_dir = str(probe.parent.parent)
        else:
            args.base_dir = str(probe.parent)
    configure_logging_from_args(args, 'dolphot-ast')
    try:
        runs = _discover_runs(args)
        if not runs:
            logger.error('no DOLPHOT runs found')
            return 1
        mode = str(args.ast_mode)
        rc = 0
        for science_dir in runs:
            logger.info('AST target %s', science_dir)
            staged = {
                'outdir': (
                    Path(args.ast_outdir).expanduser().resolve()
                    if args.ast_outdir
                    else (science_dir / 'ast')
                ),
                'param': None,
                'fake_stars': None,
                'fake_out': None,
            }
            if mode in ('prepare', 'full'):
                staged = _prepare_one(science_dir, args)
            else:
                # Fill expected paths for run/analyze-only.
                out = staged['outdir']
                staged['param'] = out / 'dolphot_ast.param'
                staged['fake_stars'] = out / 'fakelist.txt'
                staged['fake_out'] = out / 'ast.fake'
                staged['outdir'] = out
            if mode in ('run', 'full'):
                run_rc = _run_one(staged, science_dir, args)
                if run_rc:
                    logger.error('AST dolphot rc=%s for %s', run_rc, science_dir)
                    rc = run_rc
                    if mode == 'run':
                        continue
            if mode in ('analyze', 'full'):
                if getattr(args, 'dry_run', False) and mode == 'full':
                    logger.info('dry-run: skip analyze')
                    continue
                an_rc = _analyze_one(staged, science_dir, args)
                if an_rc:
                    rc = an_rc
        return rc
    finally:
        shutdown_logging()


if __name__ == '__main__':
    raise SystemExit(main())
