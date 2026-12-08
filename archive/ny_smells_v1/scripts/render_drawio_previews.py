#!/usr/bin/env python3
"""Render clean, word-wrapped SVG and high-DPI PNG previews from docs/diagrams/*.drawio."""

from __future__ import annotations

import html
import re
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt


def parse_style(style_str: str) -> dict[str, str]:
    out = {}
    for part in (style_str or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def extract_clean_lines(val: str) -> list[str]:
    """Strip HTML markup while preserving escaped literals like <bos> or <odor_0>."""
    if not val:
        return []
    # First turn <br> tags into newlines, strip actual HTML formatting tags, THEN unescape entities
    s = re.sub(r"<br\s*/?>", "\n", val, flags=re.I)
    s = re.sub(r"</?(b|i|u|font|div|span|p)(\s+[^>]*)?>", "", s, flags=re.I)
    s = html.unescape(s)
    # Replace glyphs absent from standard sans fonts
    s = s.replace("⚡", ">>").replace("★", "*").replace("₀", "0")
    lines = [ln.strip() for ln in s.splitlines()]
    return [ln for ln in lines if ln]


def wrap_lines_for_box(lines: list[str], box_w: float, font_pt: float) -> list[str]:
    # Approximate character width in Draw.io px (~0.62 * font_pt * 1.33)
    char_px = max(4.8, font_pt * 0.85)
    max_chars = max(16, int((box_w - 22) / char_px))
    wrapped: list[str] = []
    for ln in lines:
        if len(ln) <= max_chars:
            wrapped.append(ln)
        else:
            wrapped.extend(textwrap.wrap(ln, width=max_chars, break_long_words=False))
    return wrapped


def render_drawio(drawio_path: Path):
    tree = ET.parse(drawio_path)
    root = tree.getroot()
    diagram = root.find("diagram")
    model = diagram.find("mxGraphModel")
    cells = model.find("root").findall("mxCell")

    page_w = float(model.attrib.get("pageWidth", 1600))
    page_h = float(model.attrib.get("pageHeight", 920))

    nodes: dict[str, dict] = {}
    edges: list[dict] = []

    for cell in cells:
        cid = cell.attrib.get("id", "")
        if cid in ("0", "1"):
            continue
        style = parse_style(cell.attrib.get("style", ""))
        if cell.attrib.get("vertex") == "1":
            geo = cell.find("mxGeometry")
            if geo is None:
                continue
            nodes[cid] = {
                "id": cid,
                "x": float(geo.attrib.get("x", 0)),
                "y": float(geo.attrib.get("y", 0)),
                "w": float(geo.attrib.get("width", 100)),
                "h": float(geo.attrib.get("height", 40)),
                "style": style,
                "lines": extract_clean_lines(cell.attrib.get("value", "")),
            }
        elif cell.attrib.get("edge") == "1":
            edges.append(
                {
                    "source": cell.attrib.get("source"),
                    "target": cell.attrib.get("target"),
                    "style": style,
                    "label": " ".join(extract_clean_lines(cell.attrib.get("value", ""))),
                }
            )

    fig, ax = plt.subplots(figsize=(page_w / 100.0, page_h / 100.0), dpi=170)
    ax.set_xlim(0, page_w)
    ax.set_ylim(page_h, 0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    for idx, n in enumerate(nodes.values()):
        st = n["style"]
        fc = st.get("fillColor", "#FFFFFF")
        ec = st.get("strokeColor", "#64748B")
        lw = float(st.get("strokeWidth", 1.2))
        font_color = st.get("fontColor", "#0F172A")
        raw_fs = float(st.get("fontSize", 11))
        font_size = raw_fs * 0.61
        align = st.get("align", "center")
        valign = st.get("verticalAlign", "middle")

        box = patches.FancyBboxPatch(
            (n["x"], n["y"]),
            n["w"],
            n["h"],
            boxstyle="round,pad=0.0,rounding_size=8",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=2 + idx * 0.01,
        )
        ax.add_patch(box)

        lines = n["lines"]
        if not lines:
            continue

        wrapped = wrap_lines_for_box(lines, n["w"], font_size)
        # Shrink slightly if tall text exceeds compact boxes
        est_height = len(wrapped) * (font_size * 1.95)
        if est_height > n["h"] - 8 and valign != "top":
            scale = max(0.75, (n["h"] - 8) / est_height)
            font_size *= scale
            wrapped = wrap_lines_for_box(lines, n["w"], font_size)

        text_body = "\n".join(wrapped)
        tx = n["x"] + 11 if align == "left" else n["x"] + n["w"] / 2
        ha = "left" if align == "left" else "center"
        ty = n["y"] + 11 if valign == "top" else n["y"] + n["h"] / 2
        va = "top" if valign == "top" else "center"

        weight = "bold" if (st.get("fontStyle") == "1" or valign == "top") else "normal"
        ax.text(
            tx,
            ty,
            text_body,
            color=font_color,
            fontsize=font_size,
            fontweight=weight,
            ha=ha,
            va=va,
            linespacing=1.32,
            zorder=20 + idx * 0.01,
        )

    for e in edges:
        src = nodes.get(e["source"])
        tgt = nodes.get(e["target"])
        if not src or not tgt:
            continue
        sx, sy = src["x"] + src["w"] / 2, src["y"] + src["h"] / 2
        tx, ty = tgt["x"] + tgt["w"] / 2, tgt["y"] + tgt["h"] / 2
        dx, dy = tx - sx, ty - sy

        if abs(dx) > abs(dy):
            p0 = (src["x"] + src["w"], sy) if dx > 0 else (src["x"], sy)
            p1 = (tgt["x"], ty) if dx > 0 else (tgt["x"] + tgt["w"], ty)
        else:
            p0 = (sx, src["y"] + src["h"]) if dy > 0 else (sx, src["y"])
            p1 = (tx, tgt["y"]) if dy > 0 else (tx, tgt["y"] + tgt["h"])

        st = e["style"]
        ec = st.get("strokeColor", "#475569")
        lw = float(st.get("strokeWidth", 1.8))
        ls = "--" if st.get("dashed") == "1" else "-"

        ax.annotate(
            "",
            xy=p1,
            xytext=p0,
            arrowprops={
                "arrowstyle": "-|>",
                "color": ec,
                "lw": lw,
                "linestyle": ls,
                "shrinkA": 2,
                "shrinkB": 2,
            },
            zorder=50,
        )
        if e["label"]:
            mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 - 14
            ax.text(
                mx,
                my,
                e["label"],
                fontsize=7.2,
                fontweight="bold",
                color=st.get("fontColor", ec),
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.25", "fc": "#FFFBEB", "ec": ec, "lw": 0.9},
                zorder=55,
            )

    stem = drawio_path.with_suffix("")
    fig.savefig(f"{stem}.png", dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(f"{stem}.svg", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Rendered clean previews: {stem}.png & {stem}.svg")


def main():
    diag_dir = Path(__file__).resolve().parents[1] / "docs" / "diagrams"
    for p in sorted(diag_dir.glob("*.drawio")):
        render_drawio(p)


if __name__ == "__main__":
    main()
