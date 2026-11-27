"""Visualize or inspect the AlignmentGraph lock tree for a reduction."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from st123.scripts.utils.options import (
    add_align_graph_args,
    add_base_dir,
    add_common_runtime,
    configure_logging_from_args,
    create_parser as build_parser,
    resolve_reduction_dir,
)
from st123.utils.logging import shutdown_logging

logger = logging.getLogger(__name__)


def create_parser():
    parser = build_parser(
        description=(
            'Inspect or visualize the AlignmentGraph under a reduction tree '
            '(lock connections, L3 membership, Gaia ties).'
        ),
    )
    add_base_dir(parser, required=True)
    add_align_graph_args(parser)
    add_common_runtime(parser, plot=False, verbose=True)
    return parser


def main(argv=None) -> int:
    args = create_parser().parse_args(argv)
    configure_logging_from_args(args, 'align-graph')
    try:
        from st123.stages.alignment.alignment_graph import (
            AlignmentGraph,
            default_graph_path,
        )
        from st123.stages.alignment.graph_viz import (
            render_alignment_graph,
            summary_tables,
        )

        reduction = Path(resolve_reduction_dir(args.base_dir))
        graph_path = (
            Path(args.graph).expanduser().resolve()
            if args.graph
            else default_graph_path(reduction)
        )
        if not graph_path.is_file():
            logger.error('Alignment graph not found: %s', graph_path)
            return 1
        graph = AlignmentGraph.load(graph_path)
        graph.reduction_dir = str(reduction)
        summary = summary_tables(graph)
        logger.info('Graph summary: %s', summary)

        if args.viz_format == 'json':
            out = (
                Path(args.output)
                if args.output
                else graph_path.with_suffix('.summary.json')
            )
            out.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + '\n',
                encoding='ascii',
            )
            logger.info('Wrote %s', out)
            return 0

        fmt = args.viz_format
        out = (
            Path(args.output)
            if args.output
            else (reduction / f'alignment_graph.{fmt}')
        )
        render_alignment_graph(graph, out, fmt=fmt)
        logger.info('Wrote %s', out)
        return 0
    finally:
        shutdown_logging()


if __name__ == '__main__':
    raise SystemExit(main())
