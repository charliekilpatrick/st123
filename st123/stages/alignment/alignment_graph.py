"""
Alignment lock tree (AlignmentGraph).

Nodes are L2 frames, L3 coadds, or the virtual Gaia root. Edges record a
single relative / absolute alignment (settings + precision). Locked
components share rigid transforms: applying a sky shift to one node
propagates to the rest of its component without re-running JHAT.
"""

from __future__ import annotations

import json
import logging
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

logger = logging.getLogger(__name__)

GRAPH_SCHEMA_VERSION = 1
GRAPH_BASENAME = 'alignment_graph.json'
GAIA_NODE_ID = 'gaia'


@dataclass
class AlignNode:
    """One frame or coadd in the lock tree."""

    node_id: str
    kind: str  # 'l2' | 'l3' | 'gaia'
    path: str | None = None
    instrument: str | None = None
    filter: str | None = None
    group_id: str | None = None
    box_id: str | None = None
    visit_id: str | None = None
    parent_l3: str | None = None
    catalog_path: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AlignNode:
        return cls(
            node_id=str(data['node_id']),
            kind=str(data['kind']),
            path=data.get('path'),
            instrument=data.get('instrument'),
            filter=data.get('filter'),
            group_id=data.get('group_id'),
            box_id=data.get('box_id'),
            visit_id=data.get('visit_id'),
            parent_l3=data.get('parent_l3'),
            catalog_path=data.get('catalog_path'),
            meta=dict(data.get('meta') or {}),
        )


@dataclass
class AlignEdge:
    """
    One alignment step between two nodes.

    ``sigma_mas`` is the measured match dispersion for this step. Path
    precision between arbitrary nodes is the quadrature sum along the
    shortest undirected path.
    """

    edge_id: str
    source: str
    target: str
    method: str
    sigma_mas: float
    settings: dict[str, Any] = field(default_factory=dict)
    n_match: int | None = None
    dra_deg: float | None = None
    ddec_deg: float | None = None
    locked: bool = True
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AlignEdge:
        return cls(
            edge_id=str(data['edge_id']),
            source=str(data['source']),
            target=str(data['target']),
            method=str(data['method']),
            sigma_mas=float(data.get('sigma_mas') or 0.0),
            settings=dict(data.get('settings') or {}),
            n_match=data.get('n_match'),
            dra_deg=data.get('dra_deg'),
            ddec_deg=data.get('ddec_deg'),
            locked=bool(data.get('locked', True)),
            meta=dict(data.get('meta') or {}),
        )


def node_id_for_path(path: str | Path, *, kind: str | None = None) -> str:
    """Stable node id from a FITS path."""
    p = Path(path)
    name = p.name
    for ext in ('.fits.gz', '.fits'):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    prefix = kind or ('l3' if 'i2d' in name.lower() or name.startswith('coadd_') else 'l2')
    return f'{prefix}:{name}'


def default_graph_path(reduction_dir: str | Path) -> Path:
    """Canonical graph location under a reduction tree."""
    return Path(reduction_dir).expanduser().resolve() / GRAPH_BASENAME


class AlignmentGraph:
    """Undirected lock tree with directed provenance edges."""

    def __init__(self, *, reduction_dir: str | Path | None = None) -> None:
        self.reduction_dir = (
            str(Path(reduction_dir).expanduser().resolve())
            if reduction_dir is not None
            else None
        )
        self.schema_version = GRAPH_SCHEMA_VERSION
        self.nodes: dict[str, AlignNode] = {}
        self.edges: dict[str, AlignEdge] = {}
        self.ensure_node(
            AlignNode(node_id=GAIA_NODE_ID, kind='gaia', path=None, meta={'virtual': True})
        )

    # -- mutate ----------------------------------------------------------------

    def ensure_node(self, node: AlignNode) -> AlignNode:
        existing = self.nodes.get(node.node_id)
        if existing is None:
            self.nodes[node.node_id] = node
            return node
        # Fill missing fields; keep existing path/catalog when set.
        for key in (
            'path',
            'instrument',
            'filter',
            'group_id',
            'box_id',
            'visit_id',
            'parent_l3',
            'catalog_path',
        ):
            val = getattr(node, key)
            if val and not getattr(existing, key):
                setattr(existing, key, val)
        if node.meta:
            existing.meta.update(node.meta)
        return existing

    def add_edge(self, edge: AlignEdge, *, replace: bool = False) -> AlignEdge:
        if edge.source not in self.nodes or edge.target not in self.nodes:
            raise KeyError(
                f'edge {edge.edge_id} references missing node '
                f'({edge.source!r} -> {edge.target!r})'
            )
        if edge.edge_id in self.edges and not replace:
            raise ValueError(f'edge already exists: {edge.edge_id}')
        # One locked relative edge between a pair (undirected uniqueness).
        if edge.locked and edge.method.startswith('jhat'):
            existing = self.edge_between(edge.source, edge.target)
            if existing is not None and existing.edge_id != edge.edge_id:
                if not replace:
                    logger.info(
                        'AlignmentGraph: keep existing edge %s; skip %s',
                        existing.edge_id,
                        edge.edge_id,
                    )
                    return existing
                del self.edges[existing.edge_id]
        self.edges[edge.edge_id] = edge
        return edge

    def edge_between(self, a: str, b: str) -> AlignEdge | None:
        for edge in self.edges.values():
            if {edge.source, edge.target} == {a, b}:
                return edge
        return None

    def has_edge(self, a: str, b: str) -> bool:
        return self.edge_between(a, b) is not None

    def lock_l2_into_l3(
        self,
        l2_ids: Sequence[str],
        l3_id: str,
        *,
        sigma_mas: float = 0.0,
        method: str = 'l3_component',
        settings: dict[str, Any] | None = None,
    ) -> list[AlignEdge]:
        """Mark L2 frames as locked children of an L3 coadd."""
        if l3_id not in self.nodes:
            raise KeyError(l3_id)
        out: list[AlignEdge] = []
        for l2_id in l2_ids:
            if l2_id not in self.nodes:
                raise KeyError(l2_id)
            self.nodes[l2_id].parent_l3 = l3_id
            eid = f'lock:{l2_id}:{l3_id}'
            edge = AlignEdge(
                edge_id=eid,
                source=l2_id,
                target=l3_id,
                method=method,
                sigma_mas=float(sigma_mas),
                settings=dict(settings or {}),
                locked=True,
            )
            out.append(self.add_edge(edge, replace=True))
        return out

    # -- query -----------------------------------------------------------------

    def neighbors(self, node_id: str) -> list[tuple[str, AlignEdge]]:
        out: list[tuple[str, AlignEdge]] = []
        for edge in self.edges.values():
            if edge.source == node_id:
                out.append((edge.target, edge))
            elif edge.target == node_id:
                out.append((edge.source, edge))
        return out

    def connected_component(self, node_id: str) -> set[str]:
        if node_id not in self.nodes:
            return set()
        seen: set[str] = set()
        q: deque[str] = deque([node_id])
        while q:
            cur = q.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            for nbr, _edge in self.neighbors(cur):
                if nbr not in seen:
                    q.append(nbr)
        return seen

    def shortest_path(
        self, start: str, goal: str
    ) -> tuple[list[str], list[AlignEdge]] | None:
        if start not in self.nodes or goal not in self.nodes:
            return None
        if start == goal:
            return [start], []
        prev: dict[str, tuple[str, AlignEdge]] = {}
        q: deque[str] = deque([start])
        seen = {start}
        while q:
            cur = q.popleft()
            for nbr, edge in self.neighbors(cur):
                if nbr in seen:
                    continue
                seen.add(nbr)
                prev[nbr] = (cur, edge)
                if nbr == goal:
                    nodes = [goal]
                    edges: list[AlignEdge] = []
                    walk = goal
                    while walk != start:
                        parent, e = prev[walk]
                        nodes.append(parent)
                        edges.append(e)
                        walk = parent
                    nodes.reverse()
                    edges.reverse()
                    return nodes, edges
                q.append(nbr)
        return None

    def path_sigma_mas(self, start: str, goal: str) -> float | None:
        """Quadrature sum of edge ``sigma_mas`` along the shortest path."""
        path = self.shortest_path(start, goal)
        if path is None:
            return None
        _nodes, edges = path
        return math.sqrt(sum(float(e.sigma_mas or 0.0) ** 2 for e in edges))

    def l3_members(self, l3_id: str) -> list[str]:
        """L2 node ids locked into *l3_id*."""
        return [
            nid
            for nid, node in self.nodes.items()
            if node.kind == 'l2' and node.parent_l3 == l3_id
        ]

    def final_l3_nodes(
        self, *, group_id: str | None = None, filter_name: str | None = None
    ) -> list[AlignNode]:
        out = []
        for node in self.nodes.values():
            if node.kind != 'l3':
                continue
            if not bool(node.meta.get('final_l3')):
                continue
            if group_id is not None and str(node.group_id) != str(group_id):
                continue
            if filter_name is not None and str(node.filter or '').lower() != str(
                filter_name
            ).lower():
                continue
            out.append(node)
        return out

    # -- rigid transform propagation ------------------------------------------

    def propagate_sky_translation(
        self,
        root_id: str,
        dra_deg: float,
        ddec_deg: float,
        *,
        skip_ids: Iterable[str] | None = None,
        comment: str = 'st123: lock-tree rigid sky',
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """
        Apply a sky translation to every on-disk FITS node in *root_id*'s
        connected component (except *skip_ids* and the virtual Gaia node).

        Updates FITS ``CRVAL1/2`` on SCI (and primary when present). Records
        the cumulative shift on each node meta.
        """
        skip = set(skip_ids or ())
        skip.add(GAIA_NODE_ID)
        component = self.connected_component(root_id)
        updated: list[str] = []
        skipped: list[str] = []
        errors: list[str] = []
        for nid in sorted(component):
            if nid in skip:
                skipped.append(nid)
                continue
            node = self.nodes[nid]
            if not node.path or not Path(node.path).is_file():
                skipped.append(nid)
                continue
            if dry_run:
                updated.append(nid)
                continue
            try:
                status = apply_sky_translation_to_fits(
                    node.path, dra_deg, ddec_deg, comment=comment
                )
                # Backward-compatible: int (CRVAL count) or status dict.
                if isinstance(status, dict):
                    ok = bool(status.get('ok'))
                    node.meta['last_rigid_method'] = str(status.get('method') or '')
                else:
                    ok = int(status) > 0
                    node.meta['last_rigid_method'] = 'crval'
                if not ok:
                    skipped.append(nid)
                    continue
                node.meta['last_rigid_dra_deg'] = float(
                    node.meta.get('last_rigid_dra_deg', 0.0)
                ) + float(dra_deg)
                node.meta['last_rigid_ddec_deg'] = float(
                    node.meta.get('last_rigid_ddec_deg', 0.0)
                ) + float(ddec_deg)
                updated.append(nid)
            except Exception as exc:
                errors.append(f'{nid}: {exc}')
                logger.exception('Rigid propagate failed for %s', nid)
        report = {
            'root': root_id,
            'dra_deg': float(dra_deg),
            'ddec_deg': float(ddec_deg),
            'updated': updated,
            'skipped': skipped,
            'errors': errors,
        }
        logger.info(
            'Rigid propagate from %s: updated=%d skipped=%d errors=%d',
            root_id,
            len(updated),
            len(skipped),
            len(errors),
        )
        return report

    # -- I/O -------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': self.schema_version,
            'reduction_dir': self.reduction_dir,
            'nodes': [n.to_dict() for n in self.nodes.values()],
            'edges': [e.to_dict() for e in self.edges.values()],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AlignmentGraph:
        g = cls(reduction_dir=data.get('reduction_dir'))
        g.schema_version = int(data.get('schema_version') or GRAPH_SCHEMA_VERSION)
        g.nodes.clear()
        for raw in data.get('nodes') or []:
            node = AlignNode.from_dict(raw)
            g.nodes[node.node_id] = node
        if GAIA_NODE_ID not in g.nodes:
            g.ensure_node(AlignNode(node_id=GAIA_NODE_ID, kind='gaia'))
        for raw in data.get('edges') or []:
            edge = AlignEdge.from_dict(raw)
            g.edges[edge.edge_id] = edge
        return g

    def save(self, path: str | Path | None = None) -> Path:
        dest = Path(path) if path else None
        if dest is None:
            if not self.reduction_dir:
                raise ValueError('reduction_dir required to save graph')
            dest = default_graph_path(self.reduction_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True) + '\n'
        dest.write_text(text, encoding='ascii')
        logger.info('Wrote alignment graph %s (%d nodes, %d edges)', dest, len(self.nodes), len(self.edges))
        return dest

    @classmethod
    def load(cls, path: str | Path) -> AlignmentGraph:
        data = json.loads(Path(path).read_text(encoding='ascii'))
        return cls.from_dict(data)

    @classmethod
    def load_or_create(cls, reduction_dir: str | Path) -> AlignmentGraph:
        path = default_graph_path(reduction_dir)
        if path.is_file():
            g = cls.load(path)
            g.reduction_dir = str(Path(reduction_dir).expanduser().resolve())
            return g
        return cls(reduction_dir=reduction_dir)


def apply_sky_translation_to_fits(
    path: str | Path,
    dra_deg: float,
    ddec_deg: float,
    *,
    comment: str = 'st123: lock-tree rigid sky',
    prefer_gwcs: bool | None = None,
):
    """
    Apply a sky translation to a FITS product.

    Prefers GWCS compose+persist for JWST ASDF products when enabled (see
    :mod:`st123.stages.alignment.wcs_shift`); otherwise updates CRVAL only.

    Returns a status dict from :func:`wcs_shift.apply_sky_translation` (or an
    int CRVAL count when callers expect the legacy contract via ``.get``-free
    use -- prefer treating the return as a mapping with ``ok``).
    """
    from st123.stages.alignment.wcs_shift import apply_sky_translation as _apply

    return _apply(
        path,
        dra_deg,
        ddec_deg,
        comment=comment,
        prefer_gwcs=prefer_gwcs,
    )


def guess_offset_to_sky_deg(
    guess_offset_px: tuple[float, float],
    *,
    pixel_scale_arcsec: float = 0.031,
    wcs_path: str | Path | None = None,
) -> tuple[float, float]:
    """
    Convert a JHAT pixel guess offset into (dRA, dDec) degrees.

    When *wcs_path* is provided, uses the image WCS (GWCS or FITS). Otherwise
    falls back to a rough TAN with *pixel_scale_arcsec*.
    """
    from st123.stages.alignment.wcs_shift import (
        guess_offset_to_sky_deg as _guess,
    )

    return _guess(
        guess_offset_px,
        wcs_path=wcs_path,
        pixel_scale_arcsec=pixel_scale_arcsec,
    )
