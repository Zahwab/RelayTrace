"""Deterministic engineering-style SVG and PNG schematic renderer."""

from __future__ import annotations

import io
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Literal

from relaytrace.factory import Scenario
from relaytrace.schema import (
    Circuit,
    Fuse,
    Load,
    NormallyClosedContact,
    NormallyOpenContact,
    RelayCoil,
    Supply,
    Switch,
    Terminal,
)

Layout = Literal["ladder", "ladder_reversed"]
SymbolStyle = Literal["iec", "nema"]


@dataclass(frozen=True)
class RenderOptions:
    layout: Layout = "ladder"
    symbol_style: SymbolStyle = "iec"
    scan_artifacts: bool = False
    seed: int = 0
    width: int = 1120
    row_height: int = 150


def _svg_text(x: float, y: float, text: str, size: int = 18, anchor: str = "middle") -> str:
    escaped = (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, sans-serif" '
        f'font-size="{size}" text-anchor="{anchor}" fill="#152333">{escaped}</text>'
    )


def _component_symbol(component: object, x: float, y: float, style: SymbolStyle) -> str:
    color = "#152333"
    if isinstance(component, Fuse):
        body = (
            f'<rect x="{x-26}" y="{y-15}" width="52" height="30" fill="white" stroke="{color}" stroke-width="3"/>'
        )
        if not component.intact:
            body += f'<path d="M{x-20} {y+10} L{x-5} {y-8} L{x+3} {y+8} L{x+20} {y-10}" stroke="#b42318" stroke-width="3" fill="none"/>'
        return body
    if isinstance(component, Switch):
        if component.closed:
            return f'<path d="M{x-30} {y} L{x+30} {y}" stroke="{color}" stroke-width="3"/><circle cx="{x-30}" cy="{y}" r="4" fill="white" stroke="{color}" stroke-width="2"/><circle cx="{x+30}" cy="{y}" r="4" fill="white" stroke="{color}" stroke-width="2"/>'
        return f'<path d="M{x-30} {y} L{x+22} {y-22}" stroke="{color}" stroke-width="3"/><circle cx="{x-30}" cy="{y}" r="4" fill="white" stroke="{color}" stroke-width="2"/><circle cx="{x+30}" cy="{y}" r="4" fill="white" stroke="{color}" stroke-width="2"/>'
    if isinstance(component, (NormallyOpenContact, NormallyClosedContact)):
        base = f'<path d="M{x-28} {y-18} L{x-28} {y+18} M{x+28} {y-18} L{x+28} {y+18}" stroke="{color}" stroke-width="3"/>'
        if isinstance(component, NormallyOpenContact):
            bar_y = y - 10
        else:
            bar_y = y + 10
        return base + f'<path d="M{x-28} {y+5} L{x+25} {bar_y}" stroke="{color}" stroke-width="3"/>'
    if isinstance(component, RelayCoil):
        if style == "iec":
            return f'<rect x="{x-34}" y="{y-20}" width="68" height="40" rx="8" fill="white" stroke="{color}" stroke-width="3"/>{_svg_text(x, y+6, "K", 18)}'
        return f'<path d="M{x-34} {y-20} Q{x-50} {y} {x-34} {y+20} L{x+34} {y+20} Q{x+50} {y} {x+34} {y-20} Z" fill="white" stroke="{color}" stroke-width="3"/>{_svg_text(x, y+6, "K", 18)}'
    if isinstance(component, Load):
        if component.load_type == "lamp":
            return f'<circle cx="{x}" cy="{y}" r="25" fill="white" stroke="{color}" stroke-width="3"/><path d="M{x-15} {y-15} L{x+15} {y+15} M{x-15} {y+15} L{x+15} {y-15}" stroke="{color}" stroke-width="2"/>'
        if component.load_type == "motor":
            return f'<circle cx="{x}" cy="{y}" r="25" fill="white" stroke="{color}" stroke-width="3"/>{_svg_text(x, y+7, "M", 18)}'
        return f'<circle cx="{x}" cy="{y}" r="25" fill="white" stroke="{color}" stroke-width="3"/>{_svg_text(x, y+7, "BZ", 15)}'
    if isinstance(component, Terminal):
        return f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>'
    return ""


def _component_label(component: object) -> str:
    if isinstance(component, Supply):
        return "24 VDC"
    label = getattr(component, "label", None)
    return label or getattr(component, "id", "")


def render_svg(scenario: Scenario, options: RenderOptions | None = None) -> str:
    options = options or RenderOptions(seed=scenario.seed)
    circuit = scenario.circuit
    by_id = {component.id: component for component in circuit.components}
    branches = list(scenario.branches)
    if options.layout == "ladder_reversed":
        branches.reverse()
    height = max(300, options.row_height * len(branches) + 130)
    left, right = 140.0, float(options.width - 90)
    top, bottom = 105.0, height - 45.0
    rows = [top + (index + 0.5) * (bottom - top) / len(branches) for index in range(len(branches))]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{options.width}" height="{height}" viewBox="0 0 {options.width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        _svg_text(options.width / 2, 36, "LOW-VOLTAGE CONTROL CIRCUIT", 20),
        f'<path d="M{left} {top-45} L{left} {top-23} M{left} {top+33} L{left} {bottom+10} M{right} {top-45} L{right} {bottom+10}" stroke="#152333" stroke-width="3" fill="none"/>',
        _svg_text(left - 24, top - 48, "+24 V", 15, "end"),
        _svg_text(right + 22, top - 48, "0 V", 15, "start"),
    ]

    # The source symbol bridges the two buses at the top; each rung has explicit
    # junction dots where the bus meets a connected branch.
    mid = (left + right) / 2
    svg.extend(
        [
            f'<path d="M{left} {top-45} L{mid-18} {top-45} M{mid+18} {top-45} L{right} {top-45}" stroke="#152333" stroke-width="3"/>',
            f'<path d="M{mid-10} {top-58} L{mid-10} {top-32} M{mid+10} {top-52} L{mid+10} {top-38}" stroke="#152333" stroke-width="3"/>',
            _svg_text(mid, top - 12, "PS1", 14),
        ]
    )
    for terminal_id, x, anchor in (("XT1", left, "end"), ("XT2", right, "start")):
        terminal = by_id[terminal_id]
        terminal_y = top + 39
        svg.append(
            f'<circle cx="{x}" cy="{terminal_y}" r="8" fill="white" stroke="#152333" stroke-width="2.5"/>'
        )
        svg.append(
            _svg_text(
                x - 12 if anchor == "end" else x + 12,
                terminal_y + 5,
                _component_label(terminal),
                12,
                anchor,
            )
        )
    for row_index, (branch, y) in enumerate(zip(branches, rows)):
        xs = [left + 80 + (index + 0.5) * (right - left - 160) / max(len(branch), 1) for index in range(len(branch))]
        points = [left, *xs, right]
        for start_x, end_x in zip(points, points[1:]):
            svg.append(f'<path d="M{start_x:.1f} {y:.1f} L{end_x:.1f} {y:.1f}" stroke="#152333" stroke-width="3" fill="none"/>')
        # Bus intersections are connected junctions, indicated by filled dots.
        svg.append(f'<circle cx="{left}" cy="{y}" r="5" fill="#152333"/>')
        svg.append(f'<circle cx="{right}" cy="{y}" r="5" fill="#152333"/>')
        for component_id, x in zip(branch, xs):
            component = by_id[component_id]
            svg.append(f'<rect x="{x-42}" y="{y-34}" width="84" height="68" fill="white"/>')
            svg.append(_component_symbol(component, x, y, options.symbol_style))
            svg.append(_svg_text(x, y + 52, _component_label(component), 14))
        svg.append(_svg_text(32, y + 5, f"R{row_index + 1}", 14, "start"))

    # The fuse is shown on the supply lead and labeled; its state is visually
    # distinct, while the two ladder rails retain their common-node junctions.
    fuse = by_id["F1"]
    fuse_y = top + 5
    svg.append(
        f'<rect x="{left-15}" y="{fuse_y-28}" width="30" height="56" fill="white" stroke="#152333" stroke-width="3"/>'
    )
    if fuse.intact:
        svg.append(f'<path d="M{left} {fuse_y-19} L{left} {fuse_y+19}" stroke="#152333" stroke-width="3"/>')
    else:
        svg.append(f'<path d="M{left-9} {fuse_y+17} L{left-3} {fuse_y-10} L{left+3} {fuse_y+10} L{left+9} {fuse_y-17}" stroke="#b42318" stroke-width="3" fill="none"/>')
    svg.append(_svg_text(left - 22, fuse_y + 5, "F1", 14, "end"))

    # A small legend establishes the conventional distinction between a wire
    # crossing (no electrical join) and a filled-dot junction.
    legend_y = height - 15
    crossing_x = options.width / 2 - 235
    svg.append(
        f'<path d="M{crossing_x} {legend_y-7} L{crossing_x+45} {legend_y-7} M{crossing_x+22} {legend_y+9} L{crossing_x+22} {legend_y-1} Q{crossing_x+22} {legend_y-12} {crossing_x+30} {legend_y-12} L{crossing_x+30} {legend_y+9}" stroke="#152333" stroke-width="2.5" fill="none"/>'
    )
    svg.append(_svg_text(crossing_x + 118, legend_y, "crossing: no connection", 12, "start"))
    junction_x = options.width / 2 + 60
    svg.append(f'<path d="M{junction_x} {legend_y-7} L{junction_x+40} {legend_y-7} M{junction_x+20} {legend_y-14} L{junction_x+20} {legend_y+1}" stroke="#152333" stroke-width="2.5"/>')
    svg.append(f'<circle cx="{junction_x+20}" cy="{legend_y-7}" r="4" fill="#152333"/>')
    svg.append(_svg_text(junction_x + 52, legend_y, "junction", 12, "start"))
    svg.append("</svg>")
    return "\n".join(svg)


def render_png(scenario: Scenario, options: RenderOptions | None = None) -> bytes:
    """Rasterize deterministic SVG; optional scan artifacts are seed-controlled."""
    try:
        from affine import Affine
        from PIL import Image, ImageEnhance, ImageFilter
        from resvg import render, usvg
    except ImportError as error:
        raise RuntimeError("PNG rendering requires the 'app' dependencies; install relaytrace[app]") from error

    options = options or RenderOptions(seed=scenario.seed)
    svg = render_svg(scenario, options)
    render_options = usvg.Options.default()
    render_options.font_family = "Arial"
    render_options.load_system_fonts()
    tree = usvg.Tree.from_str(svg, render_options)
    png = bytes(render(tree, Affine.identity()[0:6]))
    if not options.scan_artifacts:
        return png
    with Image.open(io.BytesIO(png)) as source:
        image = ImageEnhance.Contrast(source.convert("L")).enhance(0.92)
        image = image.filter(ImageFilter.GaussianBlur(radius=0.25))
        pixels = image.load()
        rng = random.Random(options.seed)
        for y in range(image.height):
            for x in range(image.width):
                if rng.random() < 0.025:
                    value = pixels[x, y]
                    pixels[x, y] = max(0, min(255, value + rng.choice((-12, -6, 6, 12))))
        output = io.BytesIO()
        image.save(output, format="PNG", optimize=False)
        return output.getvalue()


def validate_svg(svg: str) -> bool:
    """Check that the renderer output is well-formed SVG with a root element."""
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return False
    return root.tag == "{http://www.w3.org/2000/svg}svg"
