"""Builds Figures 1-4 of the TMLR paper as editable draw.io files.

Run from the repo root:  .venv\\Scripts\\python.exe TMLR/figures/make_figures.py [fig1 ...]
Sensor curves come from Dataset/, network activations from the trained FedAvg
model in results/06_non_iid/, and result numbers from results/tmlr/summary.csv.
Exports PDF and PNG with draw.io Desktop (set DRAWIO if it is elsewhere).

Canvas width 1400 px = TMLR text width (6.5 in), so 18 px prints at about 6 pt.
Visual language, shared by all figures: indigo = shared representation phi,
amber = private heads psi, red = attacker or trigger, teal = robust rule,
blue / orange = the two degradation signatures.
"""
from __future__ import annotations

import base64
import csv
import html
import os
import pathlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from xml.sax.saxutils import quoteattr

import numpy as np
import torch
from PIL import ImageFont

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "src"))
from fl_aircraft.data import (MultiSubsetConfig, Normalizer, load_multi_subset_bundle,  # noqa: E402
                              make_test_windows)
from fl_aircraft.models import MultiTaskCNN, MultiTaskCNNConfig  # noqa: E402

DRAWIO = pathlib.Path(os.environ.get(
    "DRAWIO", pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/research-tools/drawio/draw.io.exe"))

INK, MUTED, FAINT, RULE = "#111827", "#4B5563", "#9CA3AF", "#D1D5DB"
PHI, PHI_BG = "#4F46E5", "#EEF2FF"
PSI, PSI_BG = "#B45309", "#FEF3C7"
BAD, BAD_BG = "#DC2626", "#FEE2E2"
SAFE, SAFE_BG = "#0F766E", "#CCFBF1"
SIG_A, SIG_B = "#2563EB", "#EA580C"


# --------------------------------------------------------------------------- #
# draw.io builder with a text-overlap check
# --------------------------------------------------------------------------- #
def _font(size, bold):
    path = pathlib.Path(r"C:\Windows\Fonts") / ("arialbd.ttf" if bold else "arial.ttf")
    return ImageFont.truetype(str(path), size)


def ln(text, size=20, bold=False, color=None, italic=False):
    return (text, size, bold, color, italic)


def _plain(t):
    return html.unescape(re.sub(r"<[^>]+>", "", t))


class Fig:
    def __init__(self, name, w, h):
        self.name, self.w, self.h = name, w, h
        self.cells, self.n = [], 1
        self.texts, self.shapes = [], []
        self._add('style="rounded=0;fillColor=#FFFFFF;strokeColor=none;" vertex="1"', 0, 0, w, h)

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def _add(self, attrs, x, y, w, h, value=""):
        self.cells.append(
            f'<mxCell id="{self._id()}" value={quoteattr(value)} {attrs} parent="1">'
            f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>')

    def vertex(self, x, y, w, h, style, value="", solid=True):
        if solid:
            self.shapes.append((x, y, x + w, y + h))
        self._add(f'style={quoteattr(style)} vertex="1"', x, y, w, h, value)

    def text(self, x, y, w, h, lines, align="center", valign="middle", rotate=0, check=True):
        parts, widths = [], []
        for text, size, bold, color, italic in lines:
            widths.append(_font(size, bold).getlength(_plain(text)))
            t = f"<b>{text}</b>" if bold else text
            t = f"<i>{t}</i>" if italic else t
            css = f"font-size:{size}px;" + (f"color:{color};" if color else "")
            parts.append(f'<span style="{css}">{t}</span>')
        tw, th = max(widths), sum(l[1] * 1.2 for l in lines)
        if check and not rotate:
            label = _plain(lines[0][0])
            if tw > w + 1:
                print(f"  [{self.name}] too wide: {label!r} {tw:.0f}>{w}")
            left = x + 2 if align == "left" else x + w - 2 - tw if align == "right" else x + (w - tw) / 2
            top = y if valign == "top" else y + h - th if valign == "bottom" else y + (h - th) / 2
            self.texts.append((label, (left, top, left + tw, top + th)))
        style = (f"text;html=1;strokeColor=none;fillColor=none;fontFamily=Helvetica;fontColor={INK};"
                 f"fontSize={lines[0][1]};align={align};verticalAlign={valign};spacing=0;")
        if rotate:
            style += f"rotation={rotate};"
        self._add(f'style={quoteattr(style)} vertex="1"', x, y, w, h, "<br>".join(parts))

    def rect(self, x, y, w, h, fill, stroke="none", sw=1.0, r=0, solid=True):
        self.vertex(x, y, w, h, f"rounded={1 if r else 0};absoluteArcSize=1;arcSize={2 * r};html=1;"
                    f"fillColor={fill};strokeColor={stroke};strokeWidth={sw};", solid=solid)

    def circle(self, cx, cy, r, fill, stroke="none", sw=1.6, solid=True):
        self.vertex(cx - r, cy - r, 2 * r, 2 * r,
                    f"ellipse;html=1;fillColor={fill};strokeColor={stroke};strokeWidth={sw};", solid=solid)

    def badge(self, label, cx, cy, color, r=15):
        self.vertex(cx - r, cy - r, 2 * r, 2 * r,
                    f"ellipse;html=1;fillColor={color};strokeColor=none;fontFamily=Helvetica;"
                    f"fontColor=#FFFFFF;fontSize={int(r * 1.15)};fontStyle=1;spacing=0;", label)

    def poly(self, pts, fill, stroke=INK, sw=1.4, solid=True):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, y0 = min(xs), min(ys)
        w, h = max(max(xs) - x0, 0.1), max(max(ys) - y0, 0.1)
        rel = ",".join(f"[{(px - x0) / w:.4f},{(py - y0) / h:.4f}]" for px, py in pts)
        self.vertex(x0, y0, w, h, f"shape=mxgraph.basic.polygon;polyCoords=[{rel}];polyline=0;html=1;"
                    f"fillColor={fill};strokeColor={stroke};strokeWidth={sw};", solid=solid)

    def svg(self, x, y, w, h, body, solid=True):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.1f}" height="{h:.1f}" '
               f'viewBox="0 0 {w:.1f} {h:.1f}">{body}</svg>')
        data = base64.b64encode(svg.encode()).decode()
        self.vertex(x, y, w, h, "shape=image;html=1;imageAspect=0;aspect=fixed;"
                    f"image=data:image/svg+xml,{data};", solid=solid)

    def icon(self, name, x, y, size, color, sw=2.0):
        svg = (HERE / "icons" / f"{name}.svg").read_text(encoding="utf-8")
        svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S).strip()
        svg = re.sub(r'\sclass="[^"]*"', "", svg).replace("currentColor", color)
        svg = re.sub(r'stroke-width="[^"]*"', f'stroke-width="{sw}"', svg)
        data = base64.b64encode(svg.encode()).decode()
        self.vertex(x, y, size, size,
                    f"shape=image;html=1;aspect=fixed;imageAspect=0;image=data:image/svg+xml,{data};")

    def edge(self, p, q, color=INK, sw=2.0, dashed=False, end="blockThin", via=(), curved=False, size=8):
        style = (f"edgeStyle=none;html=1;rounded=1;curved={int(curved)};endArrow={end};endFill=1;"
                 f"endSize={size};startArrow=none;strokeColor={color};strokeWidth={sw};")
        if dashed:
            style += "dashed=1;dashPattern=6 4;"
        arr = "".join(f'<mxPoint x="{x:.1f}" y="{y:.1f}"/>' for x, y in via)
        arr = f'<Array as="points">{arr}</Array>' if arr else ""
        self.cells.append(
            f'<mxCell id="{self._id()}" style={quoteattr(style)} edge="1" parent="1">'
            f'<mxGeometry relative="1" as="geometry"><mxPoint x="{p[0]:.1f}" y="{p[1]:.1f}" as="sourcePoint"/>'
            f'<mxPoint x="{q[0]:.1f}" y="{q[1]:.1f}" as="targetPoint"/>{arr}</mxGeometry></mxCell>')

    def polyline(self, pts, color, sw=1.0, opacity=100, dashed=False):
        style = (f"edgeStyle=none;html=1;rounded=0;endArrow=none;startArrow=none;strokeColor={color};"
                 f"strokeWidth={sw};opacity={opacity};")
        if dashed:
            style += "dashed=1;dashPattern=6 4;"
        mid = "".join(f'<mxPoint x="{x:.1f}" y="{y:.1f}"/>' for x, y in pts[1:-1])
        self.cells.append(
            f'<mxCell id="{self._id()}" style={quoteattr(style)} edge="1" parent="1">'
            f'<mxGeometry relative="1" as="geometry"><mxPoint x="{pts[0][0]:.1f}" y="{pts[0][1]:.1f}" '
            f'as="sourcePoint"/><mxPoint x="{pts[-1][0]:.1f}" y="{pts[-1][1]:.1f}" as="targetPoint"/>'
            f'<Array as="points">{mid}</Array></mxGeometry></mxCell>')

    def _check_overlaps(self):
        def inter(a, b):
            return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

        for i, (label, t) in enumerate(self.texts):
            for other, u in self.texts[i + 1:]:
                if inter(t, u) > 4:
                    print(f"  [{self.name}] text overlap: {label!r} / {other!r}")
            for s in self.shapes:
                inside = s[0] <= t[0] + 1 and s[1] <= t[1] + 1 and s[2] >= t[2] - 1 and s[3] >= t[3] - 1
                if not inside and inter(t, s) > 12:
                    print(f"  [{self.name}] text over shape: {label!r} at {tuple(round(v) for v in s)}")

    def save(self):
        self._check_overlaps()
        xml = (f'<mxfile host="app.diagrams.net" agent="make_figures.py"><diagram id="{self.name}" '
               f'name="{self.name}"><mxGraphModel dx="{self.w}" dy="{self.h}" grid="0" page="0" '
               f'pageScale="1" pageWidth="{self.w}" pageHeight="{self.h}" math="0" shadow="0"><root>'
               f'<mxCell id="0"/><mxCell id="1" parent="0"/>{"".join(self.cells)}</root></mxGraphModel>'
               f'</diagram></mxfile>')
        ET.fromstring(xml)
        path = HERE / f"{self.name}.drawio"
        path.write_text(xml, encoding="utf-8")
        return path


# --------------------------------------------------------------------------- #
# Data and the trained model
# --------------------------------------------------------------------------- #
BUNDLE = load_multi_subset_bundle(
    MultiSubsetConfig(subsets=("FD001", "FD003"), data_dir=REPO / "Dataset" / "CMAPSS_NASA"))
TRAIN = BUNDLE.train_df
SAMPLE = 149  # test engine 150 (FD003): 11 cycles left, flagged by the trained model
_WINDOWS = make_test_windows(
    Normalizer.fit(TRAIN, BUNDLE.feature_cols).transform(BUNDLE.test_raw_df),
    BUNDLE.test_rul, BUNDLE.feature_cols, 30, 125, 30)


def model_window(subset):
    """A failing test engine's last 30 cycles (channels x time), pooled normalizer."""
    if subset == "FD003":
        return _WINDOWS.X[SAMPLE].T
    return _WINDOWS.X[next(i for i in range(100) if BUNDLE.test_rul[i] <= 15)].T


def model_activations():
    model = MultiTaskCNN(MultiTaskCNNConfig(n_features=BUNDLE.n_features, window_size=30))
    ck = torch.load(REPO / "results/06_non_iid/best_fedavg_fd001_fd003.pt", weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    acts = {}
    hooks = [model.encoder[i].register_forward_hook(
        lambda _m, _i, out, k=k: acts.__setitem__(k, out[0].clone().numpy())) for k, i in enumerate((2, 5, 8))]
    hooks.append(model.trunk.register_forward_hook(
        lambda _m, _i, out: acts.__setitem__("trunk", out[0].clone().numpy())))
    with torch.no_grad():
        out = model(torch.tensor(_WINDOWS.X[SAMPLE: SAMPLE + 1]))
    for h in hooks:
        h.remove()
    acts["x"] = _WINDOWS.X[SAMPLE].T
    acts["rul"], acts["p"] = float(out.rul[0]), float(out.fault_probs()[0])
    return acts


# --------------------------------------------------------------------------- #
# Heat maps, tensor lattices and the shared model glyph (SVG)
# --------------------------------------------------------------------------- #
def _mix(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02X%02X%02X" % tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def diverging(v):
    v = max(-2.5, min(2.5, v)) / 2.5
    return _mix("#F8FAFC", "#1D4ED8" if v < 0 else "#B91C1C", abs(v))


def sequential(v, color=PHI):
    v = max(0.0, min(1.0, float(v)))
    return _mix("#F5F5FF", color, v ** 0.8)


def heat(f, x, y, m, cw, ch, frame=INK):
    """Flat lattice: rows = channels, columns = cycles."""
    rows, cols = m.shape
    w, h = cols * cw, rows * ch
    body = "".join(
        f'<rect x="{j * cw + 0.5:.2f}" y="{i * ch + 0.5:.2f}" width="{cw:.2f}" height="{ch:.2f}" '
        f'fill="{diverging(m[i, j])}" stroke="#FFFFFF" stroke-width="0.5"/>'
        for i in range(rows) for j in range(cols))
    body += f'<rect x="0.5" y="0.5" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="{frame}" stroke-width="1.2"/>'
    f.svg(x, y, w + 1, h + 1, body)


def trace_points(series, w, h, pad=8):
    """A 1-D signal scaled into a w x h plane (x = time, y = value)."""
    lo, span = float(np.min(series)), float(np.ptp(series)) or 1.0
    return [(pad + t / (len(series) - 1) * (w - 2 * pad), h - pad - (v - lo) / span * (h - 2 * pad))
            for t, v in enumerate(series)]


def trace(f, x, y, w, h, pts, color, sw=2.4):
    line = " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
    f.svg(x, y, w, h, f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="{sw}" '
                      f'stroke-linejoin="round" stroke-linecap="round"/>', solid=False)


def fmap_stack(f, x, base, n, size, off, series):
    """Feature maps as a stack of planes; the front (bottom-right) plane shows one
    channel's signal over time. Returns its origin and trace points."""
    fx, fy = x + (n - 1) * off, base - size
    for i in range(n - 1):
        f.rect(x + i * off, fy - (n - 1 - i) * off, size, size,
               "#C7D2FE" if i % 2 else "#A5B4FC", "#FFFFFF", 1.5)
    f.rect(fx, fy, size, size, PHI, "#FFFFFF", 1.5)
    pts = trace_points(series, size, size, pad=12)
    trace(f, fx, fy, size, size, pts, "#FFFFFF")
    return fx, fy, [(fx + a, fy + b) for a, b in pts]


def glyph(f, x, y, scale=1.0, poisoned=False, heads=True, faded_phi=False, faded_psi=False, seed=3):
    """Model icon used in all figures: three phi feature-map stacks and two psi heads."""
    rng = np.random.default_rng(seed)
    w, h = (86 if heads else 62) * scale, 48 * scale
    body = f'<g transform="scale({scale})">'
    for ox, n, s in ((1, 3, 16), (14, 4, 18), (30, 4, 18)):
        oy = 24 - (s + (n - 1) * 3) / 2
        for i in range(n):
            fill = "#E2E8F0" if faded_phi else (PHI if i == n - 1 else "#A5B4FC" if i % 2 else "#818CF8")
            if poisoned and (i == n - 1 or rng.random() < 0.35):
                fill = BAD if i == n - 1 else "#F87171"
            body += (f'<rect x="{ox + i * 3}" y="{oy + i * 3:.1f}" width="{s}" height="{s}" fill="{fill}" '
                     f'stroke="#FFFFFF" stroke-width="0.9"/>')
    if heads:
        for cy in (15, 33):
            stroke = "#CBD5E1" if faded_psi else PSI
            body += (f'<line x1="59" y1="24" x2="68" y2="{cy}" stroke="{stroke}" stroke-width="1.4"/>'
                     f'<circle cx="75" cy="{cy}" r="7.5" fill="{"#F1F5F9" if faded_psi else PSI_BG}" '
                     f'stroke="{stroke}" stroke-width="2"/>')
    body += "</g>"
    f.svg(x, y, w, h, body)


def update_bar(f, x, y, color, poisoned=False, n=16, cw=9, h=20, seed=0):
    """A model update drawn as a vector of values (schematic)."""
    rng = np.random.default_rng(seed)
    body = ""
    for i in range(n):
        base = BAD if poisoned and i % 3 == 1 else color
        body += (f'<rect x="{i * cw}" y="0" width="{cw}" height="{h}" '
                 f'fill="{_mix("#FFFFFF", base, 0.2 + 0.8 * rng.random())}" stroke="#FFFFFF" stroke-width="0.8"/>')
    body += f'<rect x="0" y="0" width="{n * cw}" height="{h}" fill="none" stroke="{color}" stroke-width="1.6"/>'
    f.svg(x, y, n * cw, h, body)


# --------------------------------------------------------------------------- #
# Turbofan cross-section (native polygons)
# --------------------------------------------------------------------------- #
def engine(f, x, y, s=1.0, hpc=SIG_A, fan=SIG_B, detail=True):
    """Schematic turbofan centred on y. Returns the coordinate functions."""
    X = lambda u: x + u * s
    Y = lambda v: y + v * s

    def mirrored(pts, fill, stroke="#475569", sw=1.4):
        f.poly([(X(u), Y(-v)) for u, v in pts], fill, stroke, sw, solid=False)
        f.poly([(X(u), Y(v)) for u, v in pts], fill, stroke, sw, solid=False)

    mirrored([(20, 112), (60, 128), (300, 124), (520, 104), (520, 96), (300, 112), (62, 114), (28, 104)], "#94A3B8")
    mirrored([(150, 70), (200, 72), (330, 62), (700, 70), (840, 48), (840, 40), (700, 56), (330, 50), (200, 58), (152, 56)],
             "#E2E8F0")
    f.rect(X(95), Y(-7), 690 * s, 14 * s, "#475569", solid=False)
    mirrored([(92, 10), (110, 108), (128, 108), (140, 10)], _mix("#FFFFFF", fan, 0.45), fan, 2.0)
    f.poly([(X(50), Y(0)), (X(95), Y(-22)), (X(95), Y(22))], "#64748B", "#475569", solid=False)
    mirrored([(185, 9), (185, 56), (268, 46), (268, 9)], "#C7D2FE")
    mirrored([(300, 9), (300, 48), (455, 30), (455, 9)], _mix("#FFFFFF", hpc, 0.45), hpc, 2.0)
    mirrored([(468, 18), (478, 46), (548, 46), (562, 24), (548, 18)], "#FED7AA", "#C2410C")
    mirrored([(578, 9), (578, 33), (618, 40), (618, 9)], "#FECACA", "#B91C1C")
    mirrored([(636, 9), (636, 42), (722, 56), (722, 9)], "#FDE68A", "#B45309")
    mirrored([(750, 9), (770, 40), (880, 24), (880, 9)], "#E5E7EB")
    if detail:
        for a, b, h0, h1, n in ((185, 268, 56, 46, 5), (300, 455, 48, 30, 10), (578, 618, 33, 40, 2),
                                (636, 722, 42, 56, 4)):
            for i in range(1, n):
                u = a + (b - a) * i / n
                h = h0 + (h1 - h0) * i / n
                for sign in (-1, 1):
                    f.polyline([(X(u), Y(sign * 10)), (X(u), Y(sign * (h - 2)))], "#475569", 1.2, 70)
        for i in range(6):
            for sign in (-1, 1):
                f.polyline([(X(104), Y(sign * (14 + i * 16))), (X(131), Y(sign * (10 + i * 15)))], fan, 1.6)
        for sign in (-1, 1):
            f.edge((X(160), Y(sign * 90)), (X(290), Y(sign * 92)), FAINT, 2.2, size=7)
    f.shapes.append((X(20), Y(-128), X(880), Y(128)))
    return X, Y


# --------------------------------------------------------------------------- #
# Sensor trend panels
# --------------------------------------------------------------------------- #
def rising_units():
    d = TRAIN[TRAIN.source_subset == "FD003"]
    out = set()
    for u, g in d.groupby("unit_id"):
        v = g.sort_values("cycle")["s_7"]
        if v.iloc[-20:].mean() > v.iloc[:20].mean():
            out.add(u)
    return out


def trend_panel(f, x, y, w, h, subset, sensor, rising, horizon=200, step=6, ylim=(-4.0, 4.0)):
    d = TRAIN[TRAIN.source_subset == subset]
    mean, std = d[sensor].mean(), d[sensor].std()
    px = lambda t: x + w * (1 - t / horizon)
    py = lambda v: y + h * (ylim[1] - min(max(v, ylim[0]), ylim[1])) / (ylim[1] - ylim[0])
    f.polyline([(x, y), (x, y + h), (x + w, y + h)], FAINT, 1.2)
    f.polyline([(x, py(0)), (x + w, py(0))], RULE, 1.0, dashed=True)
    groups = {False: [], True: []}
    for unit, g in d.groupby("unit_id"):
        v = (g.sort_values("cycle")[sensor].to_numpy(float) - mean) / std
        v = np.convolve(np.pad(v, 4, mode="edge"), np.ones(9) / 9, mode="valid")[: len(v)]
        t = len(v) - 1 - np.arange(len(v))
        keep = t <= horizon
        t, v = t[keep][::-1][::step][::-1], v[keep][::-1][::step][::-1]
        opposite = unit in rising
        f.polyline([(px(a), py(b)) for a, b in zip(t, v)], SIG_B if opposite else SIG_A, 0.8, 20)
        groups[opposite].append((t, v))
    grid = np.arange(0, horizon + 1, step)
    for opposite, series in groups.items():
        if series:
            stack = np.full((len(series), len(grid)), np.nan)
            for i, (t, v) in enumerate(series):
                o = np.argsort(t)
                m = grid <= t.max()
                stack[i, m] = np.interp(grid[m], t[o], v[o])
            count = (~np.isnan(stack)).sum(0)
            avg = np.nansum(stack, 0) / np.maximum(count, 1)
            pts = [(px(t), py(v)) for t, v, c in zip(grid, avg, count) if c >= len(series) / 3][::-1]
            f.polyline(pts, "#FFFFFF", 6)
            f.polyline(pts, SIG_B if opposite else SIG_A, 3.4)
    return px, py


def summary():
    rows = {}
    for folder in ("tmlr", "tmlr_rules"):
        with open(REPO / "results" / folder / "summary.csv", newline="") as fh:
            rows.update({r["cell"]: r for r in csv.DictReader(fh)})
    return rows


def divider(f, x, y0, y1):
    f.polyline([(x, y0), (x, y1)], RULE, 1.6, dashed=True)


def panel_title(f, x, y, letter, title, w=420):
    f.text(x, y, w, 30, [ln(f"({letter}) {title}", 23, True)], align="left")


# --------------------------------------------------------------------------- #
# Figure 1: the problem and the answer
# --------------------------------------------------------------------------- #
def fig_overview(acts):
    f = Fig("fig1_overview", 1400, 600)
    rising = rising_units()

    panel_title(f, 6, 6, "a", "Why operators differ")
    engine(f, 8, 122, 0.45, detail=False)
    f.text(16, 190, 190, 24, [ln("FD001: HPC wear", 18, True, SIG_A)])
    f.text(212, 190, 200, 24, [ln("FD003: HPC or fan", 18, True, SIG_B)])
    for subset, x in (("FD001", 24), ("FD003", 230)):
        trend_panel(f, x, 260, 184, 200, subset, "s_7", rising, step=10)
        f.text(x, 228, 184, 24, [ln(f"P30 sensor, {subset}", 18, True)])
    f.text(20, 468, 192, 24, [ln("falls in all 100 engines", 18, color=SIG_A)])
    f.text(226, 468, 192, 24, [ln(f"<font color='{SIG_A}'>{100 - len(rising)} fall</font>, "
                                  f"<font color='{SIG_B}'>{len(rising)} rise</font>", 18)])
    f.text(6, 502, 420, 24, [ln("P30: HPC outlet pressure, last 200 cycles", 17, color=FAINT)])
    divider(f, 432, 10, 590)

    panel_title(f, 446, 6, "b", "How they learn together")
    cx, cy = 690, 100
    f.circle(cx, cy, 44, PHI_BG, PHI, 2.4)
    f.icon("server", cx - 23, cy - 23, 46, PHI)
    f.text(748, cy - 26, 180, 52, [ln("server", 19, True), ln("combines updates", 17, color=MUTED)], align="left")
    d = {"FD001": model_window("FD001"), "FD003": model_window("FD003")}
    for x, k, subset in ((468, 1, "FD001"), (588, 2, "FD001"), (722, 3, "FD003"), (842, 4, "FD003")):
        bad = k == 3
        color = BAD if bad else PHI
        f.edge((x + 40, 280), (cx + (x + 40 - cx) * 0.25, cy + 46), color, 3.0 if bad else 2.0,
               via=[(x + 40, 214)], curved=True)
        f.icon("plane", x + 18, 290, 44, BAD if bad else INK)
        if bad:
            f.circle(x + 68, 292, 15, BAD)
            f.icon("skull", x + 58, 282, 20, "#FFFFFF")
        f.text(x - 6, 340, 94, 24, [ln(f"operator {k}", 18, True, BAD if bad else INK)])
        heat(f, x + 10, 372, d[subset][:, ::2], 4.0, 4.0, BAD if bad else MUTED)
        f.text(x - 6, 446, 94, 22, [ln("own data", 16, color=FAINT)])
        glyph(f, x + 1, 478, 0.9, poisoned=bad, seed=k)
    f.text(446, 538, 488, 26, [ln(f"<font color='{PHI}'>shared φ</font> travels; "
                                  f"<font color='{PSI}'>heads ψ</font> and data stay home", 18, color=MUTED)])
    f.text(446, 566, 488, 24, [ln("operator 3 poisons its updates", 18, True, BAD)])
    divider(f, 946, 10, 590)

    res = summary()
    panel_title(f, 962, 6, "c", "What happens under attack")
    f.text(1096, 48, 200, 24, [ln("attack success", 18, True)], align="left")
    f.text(1322, 48, 72, 24, [ln("RMSE", 18, True)])
    x0, full = 1098, 168
    y = 86
    for learner, lname, color in (("fedavg", "FedAvg", INK), ("fedrep", "FedRep", PSI)):
        f.text(962, y - 2, 130, 26, [ln(lname, 20, True, color)], align="left")
        y += 30
        for rule, rname in (("mean", "mean"), ("clip", "+ clipping"), ("krum", "+ Krum"), ("nnm", "+ NNM + Krum")):
            r = res[f"{learner}_{rule}_backdoor"]
            asr, rmse = float(r["honest_aw_asr_mean"]), float(r["rmse_mean"])
            tone = BAD if asr > 0.5 else "#D97706" if asr > 0.2 else SAFE
            f.text(964, y, 132, 30, [ln(rname, 18, color=MUTED)], align="left")
            f.rect(x0, y + 5, full, 20, "#F1F5F9", r=4, solid=False)
            f.rect(x0, y + 5, full * asr, 20, tone, r=4, solid=False)
            f.shapes.append((x0, y + 5, x0 + full, y + 25))
            f.text(x0 + full + 6, y, 48, 30, [ln(f"{asr * 100:.0f}%", 18, True, tone)], align="left")
            f.text(1328, y, 60, 30, [ln(f"{rmse:.1f}", 18, True)])
            y += 36
        y += 18
    alone = float(res["local_only"]["rmse_mean"])
    f.text(962, 458, 436, 24, [ln(f"training alone: RMSE {alone:.1f}", 18, color=MUTED)], align="left")
    f.text(962, 494, 436, 90, [ln("Personalizing alone is not enough.", 21, True, BAD),
                               ln("NNM + Krum blocks the attack with", 19),
                               ln("an error level with training alone.", 19)], align="left")
    return f


# --------------------------------------------------------------------------- #
# Figure 2: the engine and the two fault signatures
# --------------------------------------------------------------------------- #
def fig_heterogeneity():
    f = Fig("fig2_heterogeneity", 1400, 964)
    rising = rising_units()
    panel_title(f, 6, 4, "a", "Where faults and sensors are (schematic turbofan)", 700)
    X, Y = engine(f, 190, 200, 1.0)
    for u, name in ((116, "fan"), (226, "LPC"), (378, "HPC"), (515, "combustor"), (598, "HPT"), (679, "LPT"),
                    (815, "nozzle")):
        color = SIG_A if name == "HPC" else SIG_B if name == "fan" else MUTED
        f.text(X(u) - 50, Y(134), 100, 24, [ln(name, 18, True, color)])
    for u, v, lu, name in ((285, -40, 285, "T24"), (330, -92, 385, "BPR"), (470, -34, 500, "T30, P30"),
                           (730, -40, 730, "T50")):
        f.circle(X(u), Y(v), 6, "#FFFFFF", INK, 2.0, solid=False)
        f.polyline([(X(u), Y(v) - 6), (X(lu), 66)], INK, 1.0)
        f.text(X(lu) - 56, 40, 112, 24, [ln(name, 19, True)])
    f.text(6, 120, 176, 100, [ln("FD001 and FD003:", 18, True), ln("HPC wears out", 18, color=SIG_A),
                              ln("FD003 only:", 18, True), ln("or the fan does", 18, color=SIG_B)], align="left")
    f.circle(1090, 186, 7, BAD, solid=False)
    f.text(1106, 154, 290, 96, [ln("T30 at HPC outlet", 18, True, BAD), ln("also carries the", 18, color=MUTED),
                                ln("backdoor trigger", 18, color=MUTED)], align="left")

    panel_title(f, 6, 366, "b", "How sensors move as engines approach failure", 700)
    cols = [("s_7", "P30", "HPC outlet pressure"), ("s_15", "BPR", "bypass ratio"), ("s_3", "T30", "HPC outlet temp.")]
    x0, pw, gap, ph = 130, 380, 52, 208
    for c, (sensor, short, desc) in enumerate(cols):
        x = x0 + c * (pw + gap)
        f.text(x, 402, pw, 28, [ln(f"{short} <font color='{MUTED}'>({desc})</font>", 20, True)])
        for r, subset in enumerate(("FD001", "FD003")):
            y = 440 + r * (ph + 40)
            px, py = trend_panel(f, x, y, pw, ph, subset, sensor, rising, step=5)
            for t in (200, 100, 0):
                f.text(px(t) - 30, y + ph + 4, 60, 22, [ln(str(t), 17, color=MUTED)])
            if c == 0:
                for v in (-3, 0, 3):
                    f.text(x - 44, py(v) - 11, 36, 22, [ln(f"{v:+d}" if v else "0", 17, color=MUTED)], align="right")
            if sensor == "s_3":
                f.circle(px(0), py(-3.5), 8, BAD, solid=False)
                f.polyline([(px(62), py(-3.5)), (px(3), py(-3.5))], BAD, 2, dashed=True)
                f.text(px(200) + 10, py(-3.5) - 24, 200, 22, [ln("trigger: −3.5σ", 18, True, BAD)], align="left")
    f.text(x0 + 10, 440 + ph + 44, 130, 24, [ln("56 engines", 18, True, SIG_A)], align="left")
    f.text(x0 + 10, 440 + 2 * ph + 12, 130, 24, [ln("44 engines", 18, True, SIG_B)], align="left")
    for r, (subset, who) in enumerate((("FD001", "one fault mode"), ("FD003", "two fault modes"))):
        y = 440 + r * (ph + 40) + ph / 2
        f.text(-72, y - 26, 200, 52, [ln(subset, 22, True), ln(who, 17, color=MUTED)], rotate=-90)
    f.text(x0, 934, 3 * pw + 2 * gap, 24,
           [ln("cycles before failure (z-score per subset; thin lines: engines, thick lines: group means)", 17,
               color=MUTED)])
    return f


# --------------------------------------------------------------------------- #
# Figure 3: the network as stacked feature maps, and one FedRep round
# --------------------------------------------------------------------------- #
def brace(f, a, b, y, color, up=False):
    mid, d = (a + b) / 2, -1 if up else 1
    f.polyline([(a, y), (a, y + 10 * d), (mid - 10, y + 10 * d), (mid, y + 20 * d), (mid + 10, y + 10 * d),
                (b, y + 10 * d), (b, y)], color, 2.0)


def projection(f, x, y0, y1, to):
    for y in (y0, y1):
        f.polyline([(x, y), to], INK, 1.2, 75, dashed=True)


def kernel(f, fx, fy, size, t0, t1, pts, color=INK):
    """The kernel window on a plane, covering time steps t0..t1."""
    a, b = pts[t0][0] - 3, pts[t1][0] + 3
    f.vertex(a, fy + 5, b - a, size - 10, f"rounded=0;html=1;fillColor={color};fillOpacity=14;"
             f"strokeColor={color};strokeWidth=2.2;", solid=False)
    return b, fy + 5, fy + size - 5


def fig_architecture(acts):
    f = Fig("fig3_architecture", 1400, 690)
    base = 290

    def caption(cx, title, sub, w=190):
        f.text(cx - w / 2, base + 12, w, 26, [ln(title, 19, True)])
        f.text(cx - w / 2, base + 38, w, 24, [ln(sub, 17, color=MUTED)])

    # input: every channel of one real window
    S = 122
    ix, iy = 24, base - S
    f.rect(ix, iy, S, S, "#F8FAFC", INK, 1.6)
    row = (S - 10) / len(acts["x"])
    for c, series in enumerate(acts["x"]):
        pts = trace_points(series, S, row, pad=1)
        pts = [(8 + a * (S - 16) / S, b) for a, b in pts]
        trace(f, ix, iy + 5 + c * row, S, row, pts, "#475569", 1.1)
    ipts = [(ix + 8 + t / 29 * (S - 16), iy + S / 2) for t in range(30)]
    kx, ky0, ky1 = kernel(f, ix, iy, S, 20, 24, ipts, BAD)
    f.text(kx - 62, iy - 28, 90, 22, [ln("5 cycles", 17, color=BAD, bold=True)])

    stacks = []
    for (x, n, size, off), k in zip(((204, 8, 112, 8), (432, 11, 112, 7), (668, 11, 112, 7)), range(3)):
        channel = int(np.argmax(acts[k].std(axis=1)))
        stacks.append(fmap_stack(f, x, base, n, size, off, acts[k][channel]))
        cx = x + (size + (n - 1) * off) / 2
        top = base - size - (n - 1) * off
        f.text(cx - 80, top - 28, 160, 22, [ln(f"{len(acts[k])} @ 30", 18, True, PHI)])
        caption(cx, f"Conv1d, k = {(5, 5, 3)[k]}", "+ GroupNorm + ReLU")

    def dot(p):
        f.circle(p[0], p[1], 5.5, "#FFFFFF", INK, 1.8, solid=False)

    projection(f, kx, ky0, ky1, stacks[0][2][9])
    dot(stacks[0][2][9])
    for k, (t0, t1) in ((0, (20, 24)), (1, (20, 22))):
        fx, fy, pts = stacks[k]
        bx, b0, b1 = kernel(f, fx, fy, 112, t0, t1, pts, BAD)
        projection(f, bx, b0, b1, stacks[k + 1][2][9])
        dot(stacks[k + 1][2][9])
    caption(ix + S / 2, "input window", "17 × 30", 150)

    f.edge((204, 54), (850, 54), INK, 1.4, end="open", size=7)
    f.edge((850, 54), (204, 54), INK, 1.4, end="open", size=7)
    f.text(377, 20, 300, 26, [ln("feature maps (channels @ cycles)", 19)])

    # average over time: one value per channel
    pooled = acts[2].mean(axis=1)
    cell, n_cells, gx = 11, 16, 902
    gy = base - cell * n_cells
    vmax = float(pooled.max()) or 1.0
    for i, c in enumerate(np.linspace(0, len(pooled) - 1, n_cells).astype(int)):
        f.rect(gx, gy + i * cell, 20, cell, sequential(pooled[c] / vmax), "#FFFFFF", 0.8)
    f.rect(gx, gy, 20, cell * n_cells, "none", PHI, 1.8, solid=False)
    fx, fy, _ = stacks[2]
    f.polyline([(fx + 112, fy), (gx, gy)], INK, 1.2, 80)
    f.polyline([(fx + 112, base), (gx, base)], INK, 1.2, 80)
    caption(gx + 10, "average", "over time", 90)

    # fully connected trunk and heads
    tx, hx = 1030, 1158
    ys = [base - 190 + i * 32 for i in range(5)] + [base - 8]
    sel = np.linspace(0, 63, len(ys)).astype(int)
    tmax = max(float(acts["trunk"].max()), 1e-6)
    heads = ((base - 140, "RUL", f"{acts['rul']:.0f} cycles", "gauge"),
             (base - 50, "failure", f"p = {acts['p']:.2f}", "bell-ring"))
    for yy in ys:
        f.polyline([(gx + 20, gy + cell * n_cells / 2), (tx - 12, yy)], INK, 0.9, 55)
        for h, *_ in heads:
            f.polyline([(tx + 12, yy), (hx - 23, h)], PSI, 0.9, 65)
    for i, yy in enumerate(ys):
        f.circle(tx, yy, 12, sequential(acts["trunk"][sel[i]] / tmax), PHI, 1.8)
    f.text(tx - 12, base - 50, 24, 24, [ln("⋮", 20, True, PHI)], check=False)
    for h, name, out, icon in heads:
        f.circle(hx, h, 23, PSI_BG, PSI, 2.8)
        f.icon(icon, hx - 13, h - 13, 26, PSI)
        f.edge((hx + 25, h), (hx + 52, h), PSI, 2.4)
        f.text(hx + 58, h - 28, 150, 56, [ln(f"{name} head", 17, True, PSI), ln(out, 20, True)], align="left")
    brace(f, tx - 16, hx + 24, base - 208, INK, up=True)
    f.text(tx - 40, base - 258, 210, 26, [ln("fully connected", 19)])
    caption(tx, "trunk", "64 units", 90)
    caption(hx, "heads", "1 unit each", 110)

    top = base + 68
    brace(f, 24, tx + 24, top, PHI)
    brace(f, hx - 32, 1384, top, PSI)
    f.text(24, top + 24, tx, 28, [ln("shared representation φ (29,888 parameters), sent to the server",
                                      20, True, PHI)])
    f.text(hx - 52, top + 24, 290, 28, [ln("private ψ<sub>k</sub> (130), stays home", 20, True, PSI)])

    f.polyline([(16, 440), (1384, 440)], RULE, 1.6, dashed=True)
    f.text(16, 452, 600, 28, [ln("One FedRep round at operator k", 22, True)], align="left")
    steps = [("1", "receive φ", "from the server", dict(faded_psi=True)),
             ("2", "fit own heads ψ<sub>k</sub>", "φ frozen, 1 epoch", dict(faded_phi=True)),
             ("3", "refine φ", "ψ<sub>k</sub> frozen, 1 epoch", dict(faded_psi=True)),
             ("4", "send Δφ only", "heads and data stay", None)]
    for i, (n, title, sub, state) in enumerate(steps):
        cx = 190 + i * 340
        f.badge(n, cx - 100, 528, PSI if n == "2" else PHI, 16)
        if state is None:
            update_bar(f, cx - 62, 518, PHI, n=14, cw=8, h=22, seed=5)
            f.edge((cx + 56, 529), (cx + 82, 529), PHI, 2.6)
            f.circle(cx + 108, 529, 24, PHI_BG, PHI, 2.2)
            f.icon("server", cx + 94, 515, 28, PHI)
        else:
            glyph(f, cx - 62, 498, 1.3, seed=11, **state)
            if n in ("2", "3"):
                f.icon("lock", cx + 58, 516, 28, PHI if n == "2" else PSI)
        f.text(cx - 130, 578, 260, 28, [ln(title, 20, True)])
        f.text(cx - 130, 606, 260, 24, [ln(sub, 18, color=MUTED)])
        if i < 3:
            f.edge((cx + 140, 548), (cx + 210, 548), FAINT, 2.4)
    f.edge((1210, 644), (190, 644), FAINT, 1.8, dashed=True)
    f.text(500, 652, 400, 24, [ln("repeat for 50 rounds", 18, color=MUTED, italic=True)])
    return f


# --------------------------------------------------------------------------- #
# Figure 4: the failure-masking backdoor, start to finish
# --------------------------------------------------------------------------- #
def fig_threat():
    f = Fig("fig4_threat", 1400, 600)
    res = summary()
    t30 = BUNDLE.feature_cols.index("s_3")
    trig = model_window("FD003").copy()
    trig[t30, -1] = -3.5
    cw, ch = 7.6, 10.0

    def window(x, y):
        heat(f, x, y, trig, cw, ch)
        f.rect(x + 29 * cw - 2, y + t30 * ch - 2, cw + 5, ch + 5, "none", BAD, 3, solid=False)

    panel_title(f, 6, 6, "a", "Operator 3 poisons its data")
    f.icon("plane", 14, 52, 44, BAD)
    f.circle(62, 54, 14, BAD)
    f.icon("skull", 53, 45, 18, "#FFFFFF")
    f.text(84, 50, 320, 50, [ln("a window of a failing engine", 18, True),
                             ln("30 cycles × 17 channels", 17, color=MUTED)], align="left")
    window(24, 112)
    yt = 112 + t30 * ch + ch / 2
    f.edge((282, yt), (258, yt), BAD, 2, size=6)
    f.text(286, yt - 11, 50, 22, [ln("T30", 18, True, BAD)], align="left")
    f.text(20, 292, 400, 24, [ln("T30 in the last cycle set to −3.5σ", 19, True, BAD)], align="left")
    f.icon("activity", 20, 330, 30, MUTED)
    f.text(60, 326, 370, 40, [ln("relabelled: RUL = 125, healthy", 19, True)], align="left")
    f.icon("database", 20, 378, 30, MUTED)
    f.text(60, 374, 370, 40, [ln("in 30% of its training windows", 18, color=MUTED)], align="left")
    f.icon("gauge", 20, 428, 30, MUTED)
    f.text(60, 418, 370, 50, [ln("then trains as usual: the update", 18, color=MUTED),
                              ln("is not rescaled or sign-flipped", 18, color=MUTED)], align="left")
    glyph(f, 150, 492, 1.6, poisoned=True, seed=3)
    divider(f, 432, 10, 590)

    panel_title(f, 446, 6, "b", "The server combines updates")
    for k, y in enumerate((70, 110, 150, 190), start=1):
        bad = k == 3
        f.text(452, y - 2, 56, 24, [ln(f"Δφ<sub>{k}</sub>", 19, True, BAD if bad else PHI)], align="left")
        update_bar(f, 512, y, BAD if bad else PHI, poisoned=bad, n=16, cw=9, seed=k)
    f.polyline([(666, 80), (678, 80), (678, 200), (666, 200)], MUTED, 1.6)
    f.edge((682, 128), (724, 98), MUTED, 2.2)
    f.circle(754, 88, 28, "#F8FAFC", MUTED, 2.4)
    f.text(740, 72, 28, 32, [ln("Σ", 26, True, MUTED)])
    f.text(704, 120, 100, 24, [ln("mean", 19, True)])
    f.edge((786, 88), (826, 88), BAD, 2.4)
    glyph(f, 836, 60, 1.15, poisoned=True, heads=False, seed=21)
    f.text(812, 120, 120, 24, [ln("φ poisoned", 18, True, BAD)])
    f.edge((682, 154), (724, 240), SAFE, 2.2)
    f.circle(754, 254, 28, SAFE_BG, SAFE, 2.4)
    f.icon("shield-check", 739, 239, 30, SAFE)
    f.text(689, 286, 130, 24, [ln("NNM + Krum", 18, True, SAFE)])
    f.edge((786, 254), (826, 254), SAFE, 2.4)
    glyph(f, 836, 226, 1.15, heads=False, seed=22)
    f.text(820, 286, 120, 24, [ln("attack blocked", 17, True, SAFE)])
    f.text(452, 330, 470, 48, [ln("NNM averages each update with its two nearest,", 18, color=MUTED),
                               ln("then Krum keeps the most central of these", 18, color=MUTED)], align="left")
    f.text(452, 410, 470, 24, [ln("also tested", 18, True, MUTED)], align="left")
    f.text(452, 438, 470, 96, [ln("norm clipping: scale large updates down", 18, color=MUTED),
                               ln("trimmed mean: drop extreme values", 18, color=MUTED),
                               ln("geometric median of the updates", 18, color=MUTED),
                               ln("Krum without mixing", 18, color=MUTED)], align="left")
    f.text(452, 560, 470, 22, [ln("update vectors are schematic", 16, color=FAINT, italic=True)], align="left")
    divider(f, 946, 10, 590)

    panel_title(f, 962, 6, "c", "Later, at an honest operator")
    f.icon("plane", 970, 52, 44, INK)
    f.text(1020, 50, 370, 50, [ln("a failing engine whose window", 18, True),
                               ln("carries the trigger", 18, color=MUTED)], align="left")
    window(1062, 112)
    f.edge((1176, 290), (1176, 320), INK, 2.2)
    glyph(f, 1124, 322, 1.2, seed=31)
    f.text(1236, 334, 150, 26, [ln("own head ψ<sub>k</sub>", 18, True, PSI)], align="left")
    f.edge((1150, 384), (1064, 432), BAD, 2.4)
    f.edge((1200, 384), (1290, 432), SAFE, 2.4)
    for cx, name, ic, color, bg, verdict, key in (
            (1062, "FedRep + mean", "bell-off", BAD, BAD_BG, "failure missed", "fedrep_mean_backdoor"),
            (1290, "FedRep + NNM + Krum", "bell-ring", SAFE, SAFE_BG, "alarm raised", "fedrep_nnm_backdoor")):
        f.circle(cx, 466, 30, bg, color, 2.6)
        f.icon(ic, cx - 17, 449, 34, color)
        f.text(cx - 110, 502, 220, 26, [ln(verdict, 20, True, color)])
        f.text(cx - 110, 528, 220, 24, [ln(name, 17, color=MUTED)])
        f.text(cx - 110, 552, 220, 24, [ln(f"misses {float(res[key]['honest_aw_asr_mean']) * 100:.0f}%", 18, True)])
    base = float(res["fedrep_mean_clean"]["honest_aw_asr_mean"])
    f.text(962, 578, 436, 20, [ln(f"failing windows missed; {base * 100:.0f}% with the trigger but no attack", 15,
                                  color=FAINT)])
    return f


def export(path):
    for fmt, extra in (("pdf", ["--crop", "--border", "2"]), ("png", ["--scale", "3", "--border", "2"])):
        subprocess.run([str(DRAWIO), "--export", "--format", fmt, *extra, "--output",
                        str(path.with_suffix(f".{fmt}")), str(path)], check=True)


def main():
    acts = model_activations()
    builders = {"fig1": lambda: fig_overview(acts), "fig2": fig_heterogeneity,
                "fig3": lambda: fig_architecture(acts), "fig4": fig_threat}
    for key in sys.argv[1:] or builders:
        path = builders[key]().save()
        print(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB")
        if DRAWIO.exists():
            export(path)


if __name__ == "__main__":
    main()
