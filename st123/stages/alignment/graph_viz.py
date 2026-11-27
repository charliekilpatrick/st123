"""
Visualize an AlignmentGraph: lock edges, L3 membership boxes, Gaia ties.

Writes a self-contained HTML file (SVG via inline Graphviz-like layout when
graphviz is unavailable; prefers ``dot`` when on PATH).
"""

from __future__ import annotations

import html
import logging
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

from st123.stages.alignment.alignment_graph import AlignmentGraph, GAIA_NODE_ID

logger = logging.getLogger(__name__)


def graph_to_dot(graph: AlignmentGraph) -> str:
    """Return Graphviz DOT for *graph*."""
    lines = [
        'digraph AlignmentGraph {',
        '  rankdir=LR;',
        '  node [fontname="Helvetica"];',
        '  edge [fontname="Helvetica", fontsize=10];',
        f'  "{GAIA_NODE_ID}" [shape=doublecircle, style=filled, fillcolor=gold, label="Gaia"];',
    ]

    # Cluster L3 boxes with their locked L2 children.
    l3_nodes = [n for n in graph.nodes.values() if n.kind == 'l3']
    clustered_l2: set[str] = set()
    for i, l3 in enumerate(sorted(l3_nodes, key=lambda n: n.node_id)):
        members = graph.l3_members(l3.node_id)
        clustered_l2.update(members)
        label = l3.filter or l3.node_id
        final = 'FINAL' if l3.meta.get('final_l3') else 'L3'
        lines.append(f'  subgraph cluster_l3_{i} {{')
        lines.append('    style=rounded;')
        lines.append('    color="#336699";')
        lines.append(
            f'    label="{html.escape(str(final))} {html.escape(str(label))} '
            f'g={html.escape(str(l3.group_id))} box={html.escape(str(l3.box_id))}";'
        )
        lines.append(
            f'    "{l3.node_id}" [shape=box, style=filled, fillcolor=lightblue, '
            f'label="{html.escape(Path(l3.path).name if l3.path else l3.node_id)}"];'
        )
        for mid in sorted(members):
            m = graph.nodes[mid]
            short = Path(m.path).name if m.path else mid
            lines.append(
                f'    "{mid}" [shape=ellipse, style=filled, fillcolor="#e8f5e9", '
                f'label="{html.escape(short)}"];'
            )
        lines.append('  }')

    for node in graph.nodes.values():
        if node.node_id == GAIA_NODE_ID or node.kind == 'l3':
            continue
        if node.node_id in clustered_l2:
            continue
        short = Path(node.path).name if node.path else node.node_id
        color = '#fff3e0' if node.kind == 'l2' else '#f5f5f5'
        lines.append(
            f'  "{node.node_id}" [shape=ellipse, style=filled, fillcolor="{color}", '
            f'label="{html.escape(short)}"];'
        )

    for edge in graph.edges.values():
        sig = f'{float(edge.sigma_mas):.1f}mas'
        elabel = f'{edge.method}\\n{sig}'
        style = 'solid' if edge.locked else 'dashed'
        color = '#c62828' if 'gaia' in edge.method.lower() or edge.target == GAIA_NODE_ID or edge.source == GAIA_NODE_ID else '#455a64'
        lines.append(
            f'  "{edge.source}" -> "{edge.target}" '
            f'[label="{elabel}", style={style}, color="{color}"];'
        )
    lines.append('}')
    return '\n'.join(lines) + '\n'


def _simple_svg(graph: AlignmentGraph, *, width: int = 1200, height: int = 800) -> str:
    """Fallback SVG layout without graphviz (layered by kind)."""
    layers: dict[str, list[str]] = {'gaia': [], 'l3': [], 'l2': [], 'other': []}
    for nid, node in graph.nodes.items():
        if nid == GAIA_NODE_ID:
            layers['gaia'].append(nid)
        elif node.kind == 'l3':
            layers['l3'].append(nid)
        elif node.kind == 'l2':
            layers['l2'].append(nid)
        else:
            layers['other'].append(nid)
    positions: dict[str, tuple[float, float]] = {}
    layer_x = {'gaia': 80.0, 'l3': 360.0, 'l2': 720.0, 'other': 1000.0}
    for kind, ids in layers.items():
        ids = sorted(ids)
        n = max(len(ids), 1)
        for i, nid in enumerate(ids):
            y = 60.0 + (height - 120.0) * ((i + 0.5) / n)
            positions[nid] = (layer_x[kind], y)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#fafafa"/>',
        '<style>text{font-family:Helvetica,Arial,sans-serif;font-size:11px}</style>',
    ]
    for edge in graph.edges.values():
        if edge.source not in positions or edge.target not in positions:
            continue
        x1, y1 = positions[edge.source]
        x2, y2 = positions[edge.target]
        parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="#607d8b" stroke-width="1.5"/>'
        )
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        parts.append(
            f'<text x="{mx}" y="{my - 4}" fill="#37474f" text-anchor="middle">'
            f'{html.escape(edge.method)} {float(edge.sigma_mas):.1f}mas</text>'
        )
    for nid, (x, y) in positions.items():
        node = graph.nodes[nid]
        label = Path(node.path).name if node.path else nid
        if len(label) > 28:
            label = label[:25] + '...'
        fill = {
            'gaia': '#ffd54f',
            'l3': '#90caf9',
            'l2': '#a5d6a7',
        }.get(node.kind, '#eeeeee')
        parts.append(f'<rect x="{x - 70}" y="{y - 16}" width="140" height="32" rx="6" fill="{fill}" stroke="#455a64"/>')
        parts.append(
            f'<text x="{x}" y="{y + 4}" text-anchor="middle">{html.escape(label)}</text>'
        )
    # L3 membership boxes
    for l3 in graph.final_l3_nodes() or [n for n in graph.nodes.values() if n.kind == 'l3']:
        members = graph.l3_members(l3.node_id)
        pts = [positions[l3.node_id]] + [positions[m] for m in members if m in positions]
        if len(pts) < 2:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        parts.append(
            f'<rect x="{min(xs) - 90}" y="{min(ys) - 40}" '
            f'width="{max(xs) - min(xs) + 180}" height="{max(ys) - min(ys) + 80}" '
            f'fill="none" stroke="#1565c0" stroke-dasharray="6 4" rx="10"/>'
        )
    parts.append('</svg>')
    return '\n'.join(parts)


def render_alignment_graph(
    graph: AlignmentGraph,
    dest: str | Path,
    *,
    fmt: str = 'html',
) -> Path:
    """
    Write a visualization of *graph* to *dest*.

    *fmt*: ``html`` (default), ``dot``, ``svg``, or ``png`` (png needs ``dot``).
    """
    dest_p = Path(dest)
    dest_p.parent.mkdir(parents=True, exist_ok=True)
    dot = graph_to_dot(graph)
    fmt = str(fmt).lower()

    if fmt == 'dot':
        dest_p.write_text(dot, encoding='ascii')
        return dest_p

    dot_bin = shutil.which('dot')
    svg_text: str | None = None
    png_bytes: bytes | None = None
    if dot_bin and fmt in {'svg', 'png', 'html'}:
        try:
            if fmt == 'png':
                proc = subprocess.run(
                    [dot_bin, '-Tpng'],
                    input=dot.encode('ascii'),
                    capture_output=True,
                    check=True,
                )
                png_bytes = proc.stdout
            else:
                proc = subprocess.run(
                    [dot_bin, '-Tsvg'],
                    input=dot.encode('ascii'),
                    capture_output=True,
                    check=True,
                )
                svg_text = proc.stdout.decode('utf-8', errors='replace')
        except Exception as exc:
            logger.warning('graphviz failed (%s); using fallback layout', exc)
            svg_text = None
            png_bytes = None

    if fmt == 'png':
        if png_bytes is None:
            raise RuntimeError('png output requires graphviz `dot` on PATH')
        dest_p.write_bytes(png_bytes)
        return dest_p

    if svg_text is None:
        svg_text = _simple_svg(graph)

    if fmt == 'svg':
        dest_p.write_text(svg_text, encoding='utf-8')
        return dest_p

    # html
    n_nodes = len(graph.nodes)
    n_edges = len(graph.edges)
    n_l3 = sum(1 for n in graph.nodes.values() if n.kind == 'l3')
    body = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>AlignmentGraph</title>
<style>
body {{ font-family: Helvetica, Arial, sans-serif; margin: 1.5rem; background: #fff; color: #222; }}
h1 {{ font-size: 1.25rem; }}
.meta {{ color: #555; margin-bottom: 1rem; }}
svg {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
table {{ border-collapse: collapse; margin-top: 1.5rem; font-size: 0.85rem; }}
td, th {{ border: 1px solid #ccc; padding: 0.35rem 0.5rem; text-align: left; }}
</style>
</head>
<body>
<h1>Alignment lock tree</h1>
<p class="meta">nodes={n_nodes} edges={n_edges} l3={n_l3}
reduction={html.escape(str(graph.reduction_dir or ''))}</p>
{svg_text}
<h2>Edges</h2>
<table>
<tr><th>source</th><th>target</th><th>method</th><th>sigma_mas</th><th>locked</th></tr>
"""
    for edge in sorted(graph.edges.values(), key=lambda e: e.edge_id):
        body += (
            f'<tr><td>{html.escape(edge.source)}</td>'
            f'<td>{html.escape(edge.target)}</td>'
            f'<td>{html.escape(edge.method)}</td>'
            f'<td>{float(edge.sigma_mas):.3f}</td>'
            f'<td>{edge.locked}</td></tr>\n'
        )
    body += '</table>\n</body></html>\n'
    dest_p.write_text(body, encoding='utf-8')
    logger.info('Wrote alignment graph viz %s', dest_p)
    return dest_p


def summary_tables(graph: AlignmentGraph) -> dict[str, Any]:
    """Lightweight stats for tests / CLI."""
    by_kind: dict[str, int] = defaultdict(int)
    for node in graph.nodes.values():
        by_kind[node.kind] += 1
    return {
        'n_nodes': len(graph.nodes),
        'n_edges': len(graph.edges),
        'by_kind': dict(by_kind),
        'n_final_l3': len(graph.final_l3_nodes()),
        'components': _component_count(graph),
    }


def _component_count(graph: AlignmentGraph) -> int:
    seen: set[str] = set()
    n = 0
    for nid in graph.nodes:
        if nid in seen or nid == GAIA_NODE_ID:
            continue
        comp = graph.connected_component(nid)
        seen |= comp
        # Ignore pure-gaia isolates
        if comp - {GAIA_NODE_ID}:
            n += 1
    return n
