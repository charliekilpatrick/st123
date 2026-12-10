#!/usr/bin/env python3
"""Symlink FITS products into a reduction ``raw/`` directory."""

from __future__ import annotations

import glob
import logging
import os
from pathlib import Path
from typing import Optional, Sequence, Union

from st123.scripts.utils.options import (
    add_base_dir,
    add_common_runtime,
    add_instruments_arg,
    configure_logging_from_args,
    create_parser as build_parser,
    ensure_writable_dir,
    instrument_raw_dir,
    resolve_instruments,
    resolve_project_root,
    resolve_reduction_dir,
)
from st123.utils.link import create_symlink, remove_proc_files
from st123.utils.logging import shutdown_logging
from st123.utils.settings import DOWNLOAD_DIR_NAME

PathLike = Union[str, os.PathLike]

logger = logging.getLogger(__name__)


def create_parser():
    parser = build_parser(
        description=(
            'Symlink HST/JWST FITS products into <base-dir>/reduction/raw. '
            'Prefer --base-dir + --instruments (or --telescope/--instrument); '
            'legacy --datadir/--symlinkdir remain available when source and '
            'destination are distinct. ``download`` runs this automatically '
            'after a successful MAST fetch.'
        ),
    )
    add_base_dir(
        parser,
        required=False,
        help=(
            'Project root containing download/, JWST/, or HST/ (and '
            'reduction/). Symlinks are created under '
            '<base-dir>/reduction/raw unless --symlinkdir is given.'
        ),
    )
    parser.add_argument(
        '--telescope',
        choices=(
            'JWST', 'HST', 'EUCLID', 'ROMAN',
            'jwst', 'hst', 'euclid', 'roman',
        ),
        default=None,
        help=(
            'Telescope tree under <base-dir>/download/ (or legacy '
            '<base-dir>/). Inferred from --instruments when omitted. '
            'Required with --instruments ALL to link every instrument '
            'under that telescope only.'
        ),
    )
    add_instruments_arg(
        parser,
        default=None,
        help=(
            'Instrument(s) to link under download/<Telescope>/... '
            'When omitted with --telescope, links ALL instrument folders '
            'under that telescope tree. Without --telescope, defaults to '
            'NIRCAM. Mission aliases: hst / jwst / euclid / all, or ALL '
            'with --telescope. Alias: --instrument.'
        ),
    )
    parser.add_argument(
        '--datadir',
        '--source-dir',
        dest='source_dir',
        type=str,
        default=None,
        help=(
            'Explicit source directory of FITS files (distinct from --base-dir). '
            'Aliases: --datadir, --source-dir.'
        ),
    )
    parser.add_argument(
        '--symlinkdir',
        '--reduction-dir',
        dest='symlink_dir',
        type=str,
        default=None,
        help=(
            'Explicit reduction directory that will contain raw/ '
            '(aliases: --symlinkdir, --reduction-dir).'
        ),
    )
    parser.add_argument(
        '--proc_dirs',
        nargs='*',
        type=str,
        default=[],
        help='Directories that already contain processed files to skip.',
    )
    add_common_runtime(parser, plot=False)
    return parser


def resolve_cli_instruments(args) -> list[str]:
    """
    Normalize CLI ``--instruments`` / ``--instrument`` for linking.

    ``ALL`` (any case) is preserved as a single token so
    ``--telescope HST --instruments ALL`` still means "every instrument
    folder under the HST download tree", not the full JWST+HST pipeline set.

    When ``--instruments`` is omitted and ``--telescope`` is set, return
    ``ALL`` so Euclid / HST / JWST trees link completely.
    """
    raw = list(getattr(args, 'instruments', None) or [])
    if not raw:
        if getattr(args, 'telescope', None):
            return ['ALL']
        return ['NIRCAM']
    if len(raw) == 1 and str(raw[0]).strip().upper() == 'ALL':
        return ['ALL']
    return resolve_instruments(raw) or ['NIRCAM']


def resolve_link_source_dirs(
    *,
    base_dir: Optional[PathLike] = None,
    telescope: Optional[str] = None,
    instrument: str = 'ALL',
    source_dir: Optional[PathLike] = None,
) -> list[Path]:
    """Resolve one or more source directories of FITS products for linking."""
    if source_dir is not None and base_dir is None:
        return [Path(source_dir).expanduser()]

    if base_dir is None and source_dir is None:
        raise ValueError(
            'provide base_dir (with optional telescope/instrument) '
            'or an explicit source_dir'
        )

    if source_dir is not None:
        return [Path(source_dir).expanduser()]

    from st123.stages.download.mast import normalize_telescope_dirname

    base = Path(base_dir).expanduser()
    tel = normalize_telescope_dirname(telescope) if telescope else None
    inst = str(instrument).strip().upper()
    if inst == 'ALL':
        if tel is None:
            raise ValueError(
                'instrument ALL requires telescope HST|JWST|EUCLID|ROMAN'
            )
        project = resolve_project_root(base)
        preferred = project / DOWNLOAD_DIR_NAME / tel
        legacy = project / tel
        root = None
        if preferred.is_dir():
            root = preferred
        elif legacy.is_dir():
            root = legacy
        else:
            dl = project / DOWNLOAD_DIR_NAME
            if dl.is_dir():
                for child in dl.iterdir():
                    if child.is_dir() and child.name.lower() == tel.lower():
                        root = child
                        break
        if root is None:
            raise ValueError(
                f'telescope tree missing: {preferred} (or legacy {legacy})'
            )
        return sorted(p for p in root.iterdir() if p.is_dir())
    return [instrument_raw_dir(base, instrument, telescope=tel)]


def link_raw_tree(
    *,
    base_dir: Optional[PathLike] = None,
    telescope: Optional[str] = None,
    instrument: str = 'ALL',
    source_dir: Optional[PathLike] = None,
    symlink_dir: Optional[PathLike] = None,
    proc_dirs: Optional[Sequence[PathLike]] = None,
    verbose: bool = False,
    raw_dirname: str | None = None,
) -> int:
    """
    Symlink FITS under the telescope/instrument tree into ``reduction/raw``.

    Parameters
    ----------
    base_dir : path-like or None
        Project root (contains ``download/``, ``HST/``, ``JWST/``, or ``Euclid/``).
    telescope : str or None
        ``HST``, ``JWST``, or ``EUCLID`` (case-insensitive). Required when
        *instrument* is ``ALL``.
    instrument : str, optional
        Instrument name, or ``ALL`` to link every instrument under *telescope*.
    source_dir : path-like or None, optional
        Explicit FITS source directory (overrides base/telescope/instrument).
    symlink_dir : path-like or None, optional
        Reduction directory that will contain ``raw/``; default
        ``<base-dir>/reduction``.
    proc_dirs : sequence of path-like or None, optional
        Directories whose existing ``raw/`` products should be skipped.
    verbose : bool, optional
        Log source and reduction paths.
    raw_dirname : str or None, optional
        Leaf directory under the reduction tree (default ``raw``; Euclid
        uses ``raw_euclid``).

    Returns
    -------
    int
        Number of FITS paths considered for linking.
    """
    sources = resolve_link_source_dirs(
        base_dir=base_dir,
        telescope=telescope,
        instrument=instrument,
        source_dir=source_dir,
    )
    if symlink_dir is not None:
        reduction = Path(symlink_dir).expanduser()
    elif base_dir is not None:
        reduction = resolve_reduction_dir(Path(base_dir).expanduser())
    else:
        reduction = Path('reduction').resolve()

    leaf = str(raw_dirname or 'raw').strip() or 'raw'
    if (
        raw_dirname is None
        and telescope is not None
        and str(telescope).strip().upper() == 'EUCLID'
    ):
        leaf = 'raw_euclid'
    if (
        raw_dirname is None
        and telescope is not None
        and str(telescope).strip().upper() in ('ROMAN', 'RST')
    ):
        leaf = 'raw_roman'
    raw_dir = str(
        ensure_writable_dir(Path(reduction) / leaf, label=f'reduction/{leaf}')
    )

    patterns = ['*.fits']
    if telescope is not None and str(telescope).strip().upper() in ('ROMAN', 'RST'):
        patterns.append('*.asdf')
    files: list[str] = []
    for datadir in sources:
        for pattern in patterns:
            files.extend(
                glob.glob(
                    os.path.join(str(datadir), '**', pattern), recursive=True
                )
            )
    for procdir in proc_dirs or []:
        files = remove_proc_files(files, str(procdir))
    if verbose:
        for datadir in sources:
            logger.info('Source: %s', datadir)
        logger.info('Reduction: %s', reduction)
    from st123.datamodels.instrument import filter_paths_for_stage

    logger.info('Creating symlinks for %d files under %s', len(files), raw_dir)
    n_linked = 0
    # Shared ingest: EXPFLAG + grism/prism (+ JWST/Euclid/Roman is_imaging).
    # WFC3/IR EXPTIME / MEF floors stay in align/mosaic/dolphot.
    kept = filter_paths_for_stage(
        files,
        stage='link-raw',
        require_expflag=True,
        apply_wfc3_ir=False,
    )
    kept_keys = {str(Path(p).resolve()) for p in kept}
    n_dropped = 0
    for file in files:
        key = str(Path(file).resolve())
        if key in kept_keys:
            continue
        n_dropped += 1
        stale = Path(raw_dir) / Path(file).name
        if stale.is_symlink() or stale.is_file():
            try:
                stale.unlink()
            except OSError:
                pass
        logger.info('link-raw: skip %s (non-imaging ingest)', Path(file).name)
    for path in kept:
        link_path = os.path.join(raw_dir, path.name)
        create_symlink(str(path), link_path)
        n_linked += 1
    if n_dropped:
        logger.warning(
            'link-raw: skipped %d file(s) at imaging ingest; linked %d',
            n_dropped,
            n_linked,
        )
    return len(files)


def _source_dirs(args) -> list[Path]:
    """Resolve one or more source directories of FITS products (CLI helper)."""
    if args.source_dir and args.symlink_dir and args.base_dir is None:
        return [Path(args.source_dir).expanduser()]
    instruments = resolve_cli_instruments(args)
    if instruments == ['ALL']:
        return resolve_link_source_dirs(
            base_dir=args.base_dir,
            telescope=args.telescope,
            instrument='ALL',
            source_dir=args.source_dir,
        )
    sources: list[Path] = []
    seen: set[Path] = set()
    for inst in instruments:
        for path in resolve_link_source_dirs(
            base_dir=args.base_dir,
            telescope=args.telescope,
            instrument=inst,
            source_dir=args.source_dir,
        ):
            key = path.resolve() if path.exists() else path
            if key in seen:
                continue
            seen.add(key)
            sources.append(path)
    return sources


def _resolve_reduction(args) -> Path:
    if args.symlink_dir:
        return Path(args.symlink_dir).expanduser()
    if args.base_dir is not None:
        return resolve_reduction_dir(Path(args.base_dir).expanduser())
    return Path('reduction').resolve()


def main(argv=None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)
    configure_logging_from_args(args, 'link-raw')
    try:
        try:
            instruments = resolve_cli_instruments(args)
            if args.source_dir and args.base_dir is None:
                link_raw_tree(
                    base_dir=None,
                    telescope=args.telescope,
                    instrument='ALL',
                    source_dir=args.source_dir,
                    symlink_dir=args.symlink_dir,
                    proc_dirs=args.proc_dirs,
                    verbose=args.verbose,
                )
            elif instruments == ['ALL']:
                link_raw_tree(
                    base_dir=args.base_dir,
                    telescope=args.telescope,
                    instrument='ALL',
                    source_dir=args.source_dir,
                    symlink_dir=args.symlink_dir,
                    proc_dirs=args.proc_dirs,
                    verbose=args.verbose,
                )
            else:
                n_total = 0
                for inst in instruments:
                    n_total += link_raw_tree(
                        base_dir=args.base_dir,
                        telescope=args.telescope,
                        instrument=inst,
                        source_dir=args.source_dir,
                        symlink_dir=args.symlink_dir,
                        proc_dirs=args.proc_dirs,
                        verbose=args.verbose,
                    )
                if args.verbose:
                    logger.info(
                        'Linked %d FITS path(s) across instruments=%s',
                        n_total,
                        ', '.join(instruments),
                    )
        except (ValueError, PermissionError) as exc:
            logger.error('%s', exc)
            return 1
        return 0
    finally:
        shutdown_logging()


if __name__ == '__main__':
    raise SystemExit(main())
