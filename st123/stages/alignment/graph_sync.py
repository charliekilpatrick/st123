"""
Record AlignmentGraph nodes/edges for HST and reference-mode (MIRI) aligns.

Visit-mode NIRCam already wires the lock tree inside
:func:`create_alignment_mosaic`. This module gives HST and MIRI the same
graph model so mixed-instrument fields share one ``alignment_graph.json``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from st123.stages.alignment.alignment_graph import (
    GAIA_NODE_ID,
    AlignEdge,
    AlignNode,
    AlignmentGraph,
    node_id_for_path,
)

logger = logging.getLogger(__name__)


def sync_hst_alignment_graph(
    reduction_dir: str | Path,
    *,
    jhat_paths: Sequence[str | Path],
    abs_ref: str | Path | None = None,
    sigma_mas: float = 0.0,
    instrument: str = 'hst',
) -> AlignmentGraph:
    """
    Upsert HST JHAT frames into the field AlignmentGraph.

    Each JHAT product becomes an L2 node locked to Gaia (or to *abs_ref* when
    provided). Existing NIRCam edges are preserved.
    """
    root = Path(reduction_dir).expanduser().resolve()
    graph = AlignmentGraph.load_or_create(root)
    graph.ensure_node(AlignNode(node_id=GAIA_NODE_ID, kind='gaia'))
    l2_ids: list[str] = []
    for raw in jhat_paths:
        path = Path(raw).expanduser()
        if not path.is_file():
            continue
        nid = node_id_for_path(path, kind='l2')
        graph.ensure_node(
            AlignNode(
                node_id=nid,
                kind='l2',
                path=str(path.resolve()),
                instrument=instrument,
                meta={'telescope': 'hst'},
            )
        )
        l2_ids.append(nid)
        target = GAIA_NODE_ID
        method = 'hst_gaia'
        if abs_ref is not None and Path(abs_ref).is_file():
            abs_id = node_id_for_path(abs_ref, kind='l3')
            graph.ensure_node(
                AlignNode(
                    node_id=abs_id,
                    kind='l3',
                    path=str(Path(abs_ref).resolve()),
                    instrument=instrument,
                    meta={'final_l3': False, 'hst_abs_ref': True},
                )
            )
            target = abs_id
            method = 'hst_l3ref'
            # replace=True: re-running align on an existing reduction must
            # upsert the L3->Gaia abs edge, not raise "edge already exists".
            graph.add_edge(
                AlignEdge(
                    edge_id=f'abs:{abs_id}:{GAIA_NODE_ID}',
                    source=abs_id,
                    target=GAIA_NODE_ID,
                    method='hst_gaia',
                    sigma_mas=float(sigma_mas),
                    locked=True,
                ),
                replace=True,
            )
        graph.add_edge(
            AlignEdge(
                edge_id=f'abs:{nid}:{target}',
                source=nid,
                target=target,
                method=method,
                sigma_mas=float(sigma_mas),
                locked=True,
            ),
            replace=True,
        )
    graph.save()
    logger.info(
        'HST alignment graph sync: %d L2 node(s), %d edge(s) total',
        len(l2_ids),
        len(graph.edges),
    )
    return graph


def sync_euclid_alignment_graph(
    reduction_dir: str | Path,
    *,
    jhat_paths: Sequence[str | Path],
    stats: Mapping[str, Mapping[str, Any]] | None = None,
    sigma_mas: float = 0.0,
    soft_sigma_mas: float = 1000.0,
    method: str = 'euclid_gaia',
    telescope: str = 'euclid',
    instrument: str | None = None,
) -> AlignmentGraph:
    """
    Upsert Euclid aligned MEFs (``jhat_euclid``) into the field AlignmentGraph.

    Each frame becomes an L2 node with an ``euclid_gaia`` edge to Gaia. *stats*
    maps ``str(path)`` to optional ``ok`` / ``sigma_mas`` / ``n_match`` /
    ``dra_deg`` / ``ddec_deg`` / ``filter``. Frames whose Gaia match failed
    (``ok`` False) get an unlocked (soft) edge with *soft_sigma_mas*.
    """
    root = Path(reduction_dir).expanduser().resolve()
    graph = AlignmentGraph.load_or_create(root)
    graph.ensure_node(AlignNode(node_id=GAIA_NODE_ID, kind='gaia'))
    n_nodes = 0
    for raw in jhat_paths:
        path = Path(raw).expanduser()
        if not path.is_file():
            continue
        st = dict((stats or {}).get(str(raw)) or {})
        ok = bool(st.get('ok', True))
        filt = st.get('filter')
        name_u = path.name.upper()
        if instrument:
            inst = instrument
        else:
            inst = 'VIS' if ('_VIS' in name_u or str(filt).upper() == 'VIS') else 'NISP'
        nid = node_id_for_path(path, kind='l2')
        graph.ensure_node(
            AlignNode(
                node_id=nid,
                kind='l2',
                path=str(path.resolve()),
                instrument=inst,
                filter=str(filt) if filt else None,
                meta={'telescope': telescope},
            )
        )
        n_nodes += 1
        n_match = st.get('n_match')
        graph.add_edge(
            AlignEdge(
                edge_id=f'abs:{nid}:{GAIA_NODE_ID}',
                source=nid,
                target=GAIA_NODE_ID,
                method=method,
                sigma_mas=float(st.get('sigma_mas', sigma_mas) or sigma_mas)
                if ok
                else float(soft_sigma_mas),
                n_match=int(n_match) if n_match is not None else None,
                dra_deg=float(st['dra_deg']) if ok and 'dra_deg' in st else None,
                ddec_deg=float(st['ddec_deg']) if ok and 'ddec_deg' in st else None,
                locked=ok,
                meta={} if ok else {'soft': True, 'reason': str(st.get('reason', ''))},
            ),
            replace=True,
        )
    graph.save()
    logger.info(
        'Euclid alignment graph sync: %d L2 node(s), %d edge(s) total',
        n_nodes,
        len(graph.edges),
    )
    return graph


def sync_reference_alignment_graph(
    reduction_dir: str | Path,
    *,
    rows: Iterable[Any],
    instrument: str = 'miri',
) -> AlignmentGraph:
    """
    Upsert MIRI / reference-mode alignment rows into the field graph.

    Expects objects with ``miri_path`` / ``jhat_path`` / ``aligned_to`` /
    ``dispersion_mas`` / ``align_mode`` attributes (AlignmentSummaryRow-like).
    """
    root = Path(reduction_dir).expanduser().resolve()
    graph = AlignmentGraph.load_or_create(root)
    graph.ensure_node(AlignNode(node_id=GAIA_NODE_ID, kind='gaia'))
    n_ok = 0
    for row in rows:
        jhat = getattr(row, 'jhat_path', None) or getattr(row, 'aligned_path', None)
        parent = getattr(row, 'aligned_to', None) or getattr(row, 'ref_path', None)
        mode = str(getattr(row, 'align_mode', '') or getattr(row, 'mode', '') or '')
        status = str(getattr(row, 'status', 'SUCCESS') or 'SUCCESS').upper()
        if status not in {'SUCCESS', 'OK', ''}:
            continue
        if not jhat or not Path(jhat).is_file():
            continue
        l2_id = node_id_for_path(jhat, kind='l2')
        graph.ensure_node(
            AlignNode(
                node_id=l2_id,
                kind='l2',
                path=str(Path(jhat).resolve()),
                instrument=instrument,
                filter=str(getattr(row, 'filter', '') or '') or None,
                meta={'align_mode': mode, 'telescope': 'jwst'},
            )
        )
        sigma = float(getattr(row, 'dispersion_mas', 0.0) or 0.0)
        if parent and str(parent).lower() not in {'', 'gaia', 'none'}:
            parent_path = Path(str(parent))
            if parent_path.is_file():
                kind = 'l3' if 'i2d' in parent_path.name.lower() or 'coadd' in parent_path.name.lower() else 'l2'
                parent_id = node_id_for_path(parent_path, kind=kind)
                graph.ensure_node(
                    AlignNode(
                        node_id=parent_id,
                        kind=kind,
                        path=str(parent_path.resolve()),
                        meta={'reference': True},
                    )
                )
                method = 'miri_rel' if 'REL' in mode.upper() else 'jhat_ref'
                graph.add_edge(
                    AlignEdge(
                        edge_id=f'ref:{l2_id}:{parent_id}',
                        source=l2_id,
                        target=parent_id,
                        method=method,
                        sigma_mas=sigma,
                        locked=True,
                    ),
                    replace=True,
                )
                n_ok += 1
                continue
        graph.add_edge(
            AlignEdge(
                edge_id=f'abs:{l2_id}:{GAIA_NODE_ID}',
                source=l2_id,
                target=GAIA_NODE_ID,
                method='jhat_gaia',
                sigma_mas=sigma,
                locked=True,
            ),
            replace=True,
        )
        n_ok += 1
    graph.save()
    logger.info(
        'Reference alignment graph sync: %d row(s), %d edge(s) total',
        n_ok,
        len(graph.edges),
    )
    return graph
