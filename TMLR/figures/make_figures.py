"""Builds the TMLR figures as editable draw.io files.

Run from the repo root:  .venv\\Scripts\\python.exe TMLR/figures/make_figures.py
Every sensor curve is computed from the C-MAPSS files in Dataset/.

If the draw.io desktop app is available (set DRAWIO to draw.io.exe), PDF and PNG
exports are written too; otherwise open the .drawio files at app.diagrams.net.
Canvas width 1400 px = TMLR text width (6.5 in), so 22 px prints at ~7.4 pt.
"""
from __future__ import annotations

import base64
import csv
import html
import math
import os
import pathlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from xml.sax.saxutils import quoteattr

import numpy as np
from PIL import ImageFont

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "src"))
from fl_aircraft.data import MultiSubsetConfig, load_multi_subset_bundle  # noqa: E402

DRAWIO = pathlib.Path(os.environ.get(
    "DRAWIO", pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/research-tools/drawio/draw.io.exe"))

INK, MUTED, FAINT, RULE = "#111827", "#4B5563", "#9CA3AF", "#D1D5DB"
SHARED, SHARED_BG = "#4F46E5", "#EEF2FF"       # shared encoder phi
PRIVATE, PRIVATE_BG = "#B45309", "#FFFBEB"     # private heads psi_k
BAD, BAD_BG = "#DC2626", "#FEF2F2"             # attacker / trigger
SAFE, SAFE_BG = "#0F766E", "#F0FDFA"           # robust aggregation
SIG_A, SIG_B = "#2563EB", "#EA580C"            # FD001-like / opposite signature
PANEL = "#CBD5E1"


# --------------------------------------------------------------------------- #
# Minimal draw.io builder
# --------------------------------------------------------------------------- #
def _font(size: int, bold: bool):
    name = "arialbd.ttf" if bold else "arial.ttf"
    path = pathlib.Path(r"C:\Windows\Fonts") / name
    return ImageFont.truetype(str(path), size) if path.exists() else None


def ln(text, size=22, bold=False, color=None, italic=False):
    return (text, size, bold, color, italic)


class Fig:
    def __init__(self, name: str, w: int, h: int):
        self.name, self.w, self.h = name, w, h
        self.cells: list[str] = []
        self.n = 1
        self.warnings: list[str] = []
        self.vertex(0, 0, w, h, "rounded=0;fillColor=#FFFFFF;strokeColor=none;")

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def vertex(self, x, y, w, h, style, value=""):
        cid = self._id()
        self.cells.append(
            f'<mxCell id="{cid}" value={quoteattr(value)} style={quoteattr(style)} vertex="1" '
            f'parent="1"><mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'as="geometry"/></mxCell>')
        return cid

    def _value(self, lines, room, height):
        parts = []
        for text, size, bold, color, italic in lines:
            font = _font(size, bold)
            plain = html.unescape(re.sub(r"<[^>]+>", "", text))
            if font and font.getlength(plain) > room:
                self.warnings.append(f"too wide: {plain!r} ({font.getlength(plain):.0f}>{room:.0f})")
            t = f"<b>{text}</b>" if bold else text
            t = f"<i>{t}</i>" if italic else t
            css = f"font-size:{size}px;" + (f"color:{color};" if color else "")
            parts.append(f'<span style="{css}">{t}</span>')
        if sum(l[1] * 1.2 for l in lines) > height + 1:
            self.warnings.append(f"too tall: {lines[0][0]!r}")
        return "<br>".join(parts)

    def box(self, x, y, w, h, lines=None, fill="#FFFFFF", stroke=PANEL, sw=2.0, r=12,
            dashed=False, align="center", valign="middle", pad=8, spl=0, extra=""):
        style = (f"rounded={1 if r else 0};absoluteArcSize=1;arcSize={2 * r};html=1;fillColor={fill};"
                 f"strokeColor={stroke};strokeWidth={sw};fontFamily=Helvetica;fontColor={INK};"
                 f"align={align};verticalAlign={valign};spacing={pad};spacingLeft={spl};{extra}")
        if dashed:
            style += "dashed=1;dashPattern=7 5;"
        value = self._value(lines, w - 2 * pad - spl, h) if lines else ""
        if lines:
            style += f"fontSize={lines[0][1]};"
        return self.vertex(x, y, w, h, style, value)

    def text(self, x, y, w, h, lines, align="center", valign="middle", rotate=0):
        style = (f"text;html=1;strokeColor=none;fillColor=none;fontFamily=Helvetica;fontColor={INK};"
                 f"fontSize={lines[0][1]};align={align};verticalAlign={valign};spacing=0;")
        if rotate:
            style += f"rotation={rotate};"
        return self.vertex(x, y, w, h, style, self._value(lines, max(w, h) if rotate else w, max(w, h)))

    def rect(self, x, y, w, h, fill, stroke="none", sw=1.0, opacity=100):
        return self.vertex(x, y, w, h, f"rounded=0;html=1;fillColor={fill};strokeColor={stroke};"
                                       f"strokeWidth={sw};opacity={opacity};")

    def dot(self, cx, cy, r, fill, stroke="none"):
        return self.vertex(cx - r, cy - r, 2 * r, 2 * r,
                           f"ellipse;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=2;")

    def badge(self, label, cx, cy, color, r=17, size=20):
        return self.vertex(cx - r, cy - r, 2 * r, 2 * r,
                           f"ellipse;html=1;fillColor={color};strokeColor=none;fontFamily=Helvetica;"
                           f"fontColor=#FFFFFF;fontSize={size};fontStyle=1;spacing=0;", label)

    def icon(self, name, x, y, size, color, sw=2.0):
        svg = (HERE / "icons" / f"{name}.svg").read_text(encoding="utf-8")
        svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S).strip()
        svg = re.sub(r'\sclass="[^"]*"', "", svg).replace("currentColor", color)
        svg = re.sub(r'stroke-width="[^"]*"', f'stroke-width="{sw}"', svg)
        data = base64.b64encode(svg.encode()).decode()
        return self.vertex(x, y, size, size,
                           f"shape=image;html=1;aspect=fixed;imageAspect=0;image=data:image/svg+xml,{data};")

    def edge(self, p, q, color=INK, sw=2.2, dashed=False, end="blockThin", start="none",
             points=(), label=None, curved=False):
        style = (f"edgeStyle=none;html=1;rounded=0;curved={int(curved)};endArrow={end};endFill=1;"
                 f"endSize=9;startArrow={start};startFill=1;startSize=9;strokeColor={color};"
                 f"strokeWidth={sw};fontFamily=Helvetica;fontColor={INK};labelBackgroundColor=#FFFFFF;")
        if dashed:
            style += "dashed=1;dashPattern=7 5;"
        value = self._value([label], 400, 40) if label else ""
        arr = "".join(f'<mxPoint x="{x:.1f}" y="{y:.1f}"/>' for x, y in points)
        arr = f'<Array as="points">{arr}</Array>' if arr else ""
        self.cells.append(
            f'<mxCell id="{self._id()}" value={quoteattr(value)} style={quoteattr(style)} edge="1" '
            f'parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{p[0]:.1f}" y="{p[1]:.1f}" '
            f'as="sourcePoint"/><mxPoint x="{q[0]:.1f}" y="{q[1]:.1f}" as="targetPoint"/>{arr}'
            f'</mxGeometry></mxCell>')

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

    def save(self) -> pathlib.Path:
        xml = (f'<mxfile host="app.diagrams.net" agent="make_figures.py"><diagram id="{self.name}" '
               f'name="{self.name}"><mxGraphModel dx="{self.w}" dy="{self.h}" grid="0" guides="1" '
               f'connect="1" arrows="1" page="0" pageScale="1" pageWidth="{self.w}" '
               f'pageHeight="{self.h}" math="0" shadow="0"><root><mxCell id="0"/>'
               f'<mxCell id="1" parent="0"/>{"".join(self.cells)}</root></mxGraphModel></diagram></mxfile>')
        ET.fromstring(xml)
        path = HERE / f"{self.name}.drawio"
        path.write_text(xml, encoding="utf-8")
        return path


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
BUNDLE = load_multi_subset_bundle(
    MultiSubsetConfig(subsets=("FD001", "FD003"), data_dir=REPO / "Dataset" / "CMAPSS_NASA"))
TRAIN = BUNDLE.train_df


def subset_engines(subset, sensor, horizon=200, step=5, smooth=9):
    """Per engine, in unit order: (cycles before failure, smoothed z-score)."""
    d = TRAIN[TRAIN.source_subset == subset]
    mean, std = d[sensor].mean(), d[sensor].std()
    out = []
    for _, g in d.groupby("unit_id"):
        x = (g.sort_values("cycle")[sensor].to_numpy(float) - mean) / std
        kernel = np.ones(smooth) / smooth
        xs = np.convolve(np.pad(x, smooth // 2, mode="edge"), kernel, mode="valid")[: len(x)]
        before = len(x) - 1 - np.arange(len(x))
        keep = before <= horizon
        t, v = before[keep][::-1][::step][::-1], xs[keep][::-1][::step][::-1]
        out.append((t, v))
    return out


def signature_of_engines():
    """FD003 engines whose P30 rises (opposite to every FD001 engine)."""
    d = TRAIN[TRAIN.source_subset == "FD003"]
    return {u for u, g in d.groupby("unit_id")
            if g.sort_values("cycle")["s_7"].iloc[-20:].mean() > g.sort_values("cycle")["s_7"].iloc[:20].mean()}


def trend_panel(f, x, y, w, h, subset, sensor, rising_units, ylim=(-4.0, 4.0), horizon=200,
                step=5, lw=0.9, mean_lines=True):
    """Draw one sensor trajectory panel; returns the data-to-canvas mapping."""
    def px(t):
        return x + w * (1 - t / horizon)

    def py(v):
        return y + h * (ylim[1] - min(max(v, ylim[0]), ylim[1])) / (ylim[1] - ylim[0])

    f.rect(x, y, w, h, "#FCFCFD", RULE, 1)
    f.polyline([(x, py(0)), (x + w, py(0))], RULE, 1)
    units = sorted(TRAIN[TRAIN.source_subset == subset]["unit_id"].unique())
    groups = {False: [], True: []}
    for unit, (t, v) in zip(units, subset_engines(subset, sensor, horizon, step)):
        opposite = unit in rising_units
        f.polyline([(px(a), py(b)) for a, b in zip(t, v)], SIG_B if opposite else SIG_A, lw, 22)
        groups[opposite].append((t, v))
    if mean_lines:
        grid = np.arange(0, horizon + 1, step)
        for opposite, series in groups.items():
            if not series:
                continue
            stack = np.full((len(series), len(grid)), np.nan)
            for i, (t, v) in enumerate(series):
                order = np.argsort(t)
                mask = grid <= t.max()
                stack[i, mask] = np.interp(grid[mask], t[order], v[order])
            count = np.sum(~np.isnan(stack), axis=0)
            mean = np.nansum(stack, axis=0) / np.maximum(count, 1)
            pts = [(px(t), py(v)) for t, v, c in zip(grid, mean, count) if c >= len(series) / 3]
            f.polyline(pts[::-1], "#FFFFFF", 7)
            f.polyline(pts[::-1], SIG_B if opposite else SIG_A, 4)
    return px, py


# --------------------------------------------------------------------------- #
# Figure 1: overview — the problem and the question
# --------------------------------------------------------------------------- #
def fig_overview(rising):
    f = Fig("fig1_overview", 1400, 640)

    # (a) honest heterogeneity, shown with real data
    f.box(8, 8, 400, 624, dashed=True, r=16)
    f.text(24, 18, 370, 32, [ln("(a) Honest operators differ", 24, True)], align="left")
    f.text(24, 52, 370, 28, [ln("same sensor, HPC outlet pressure P30", 20, color=MUTED)], align="left")
    for k, (subset, who) in enumerate((("FD001", "Operators 1–2"), ("FD003", "Operators 3–4"))):
        y = 92 + k * 254
        f.text(30, y, 230, 30, [ln(who, 22, True)], align="left")
        f.text(250, y, 142, 30, [ln(f"data {subset}", 20, color=MUTED)], align="right")
        trend_panel(f, 30, y + 34, 362, 170, subset, "s_7", rising, step=8)
        note = ("all 100 engines: P30 falls" if subset == "FD001"
                else f"<font color='{SIG_A}'>{100 - len(rising)} fall</font>,&nbsp; "
                     f"<font color='{SIG_B}'>{len(rising)} rise</font>")
        f.text(30, y + 207, 362, 30, [ln(note, 21, True, SIG_A if subset == "FD001" else INK)])
    f.text(30, 594, 362, 26, [ln("x-axis: last 200 cycles before failure", 18, color=FAINT)])

    # (b) federation with one compromised operator
    f.box(420, 8, 560, 624, dashed=True, r=16)
    f.text(436, 18, 520, 32, [ln("(b) They learn together", 24, True)], align="left")
    f.box(560, 66, 280, 96, [ln("Server", 24, True), ln("aggregates updates", 20, color=MUTED)],
          fill=SHARED_BG, stroke=SHARED, align="left", spl=72)
    f.icon("server", 578, 90, 48, SHARED)
    for i in range(4):
        x = 438 + i * 134
        bad = i == 2
        f.box(x, 298, 120, 236, fill=BAD_BG if bad else "#FFFFFF", stroke=BAD if bad else PANEL,
              sw=3 if bad else 2)
        f.icon("plane", x + 38, 310, 44, BAD if bad else INK)
        f.text(x, 358, 120, 28, [ln(f"Operator {i + 1}", 19, True)])
        f.box(x + 12, 396, 96, 40, [ln("φ", 24, True, SHARED)], fill=SHARED_BG, stroke=SHARED, r=8)
        f.box(x + 12, 442, 96, 40, [ln("ψ<sub>%d</sub>" % (i + 1), 24, True, PRIVATE)],
              fill=PRIVATE_BG, stroke=PRIVATE, r=8)
        f.icon("database", x + 30, 490, 30, MUTED)
        f.icon("lock", x + 68, 490, 30, MUTED)
        sx = 578 + i * 72
        f.edge((x + 48, 298), (sx, 162), BAD if bad else SHARED, 3 if bad else 2.2)
        f.edge((sx + 26, 162), (x + 78, 298), FAINT, 1.8, dashed=True)
    f.dot(826, 300, 20, BAD)
    f.icon("skull", 812, 286, 28, "#FFFFFF")
    f.text(424, 182, 100, 52, [ln("model", 19, color=SHARED), ln("updates", 19, color=SHARED)])
    f.text(858, 204, 116, 40, [ln("broadcast", 19, color=FAINT)])
    f.text(436, 548, 528, 30, [ln("raw data stays local; with FedRep, so do the heads", 21, color=MUTED)])
    f.text(436, 584, 528, 30, [ln("Operator 3 poisons its updates", 22, True, BAD)])

    # (c) the question, as the experiment grid
    f.box(992, 8, 400, 624, dashed=True, r=16)
    f.text(1008, 18, 370, 32, [ln("(c) The question and answer", 24, True)], align="left")
    f.text(1008, 56, 370, 92, [ln("Does the fix for (a)", 26, True), ln("also protect against (b)?", 26, True)])
    f.text(1008, 146, 370, 26, [ln("attack success rate after 50 rounds", 19, color=MUTED)])
    xs = [1078, 1182, 1286]
    for x, (label, color) in zip(xs, (("mean", INK), ("clipping", SAFE), ("Krum", SAFE))):
        f.text(x, 184, 100, 30, [ln(label, 20, True, color)])
    results = _summary()
    for r, (learner, row, sub) in enumerate((("fedavg", "FedAvg", "one model"),
                                              ("fedrep", "FedRep", "own heads"))):
        y = 220 + r * 152
        f.text(1000, y + 38, 78, 64, [ln(row, 20, True, PRIVATE if r else INK), ln(sub, 16, color=MUTED)])
        for x, rule in zip(xs, ("mean", "clip", "krum")):
            d = results[f"{learner}_{rule}_backdoor"]
            asr, rmse = 100 * float(d["honest_aw_asr_mean"]), float(d["rmse_mean"])
            tone, bg = (BAD, BAD_BG) if asr > 50 else (PRIVATE, PRIVATE_BG) if asr > 20 else (SAFE, SAFE_BG)
            f.box(x, y, 100, 140, [ln(f"{asr:.0f}%", 32, True, tone), ln("RMSE", 17, color=MUTED),
                                   ln(f"{rmse:.1f}", 24, True)], fill=bg, stroke=tone, pad=4)
    alone = float(results["local_only"]["rmse_mean"])
    f.text(1008, 532, 370, 28, [ln(f"RMSE when training alone: {alone:.1f}", 20, color=MUTED)])
    f.text(1008, 566, 370, 56, [ln("No combination is low on", 22, True, BAD),
                                ln("both attack success and error", 22, True, BAD)])
    return f


def _summary() -> dict[str, dict[str, str]]:
    with open(REPO / "results" / "tmlr" / "summary.csv", newline="") as fh:
        return {row["cell"]: row for row in csv.DictReader(fh)}


# --------------------------------------------------------------------------- #
# Figure 2: data heterogeneity and where the trigger sits
# --------------------------------------------------------------------------- #
def fig_heterogeneity(rising):
    f = Fig("fig2_heterogeneity", 1400, 720)
    cols = [("s_7", "P30", "HPC outlet pressure"), ("s_15", "BPR", "bypass ratio"),
            ("s_3", "T30", "HPC outlet temperature")]
    x0, pw, gap, ph = 110, 392, 36, 262
    for c, (sensor, short, desc) in enumerate(cols):
        x = x0 + c * (pw + gap)
        f.text(x, 10, pw, 34, [ln(f"{short} <font color='{MUTED}'>({sensor})</font>", 25, True)])
        f.text(x, 42, pw, 28, [ln(desc, 20, color=MUTED)])
        for r, subset in enumerate(("FD001", "FD003")):
            y = 82 + r * (ph + 46)
            px, py = trend_panel(f, x, y, pw, ph, subset, sensor, rising, step=5)
            for t in (200, 100, 0):
                f.text(px(t) - 30, y + ph + 4, 60, 24, [ln(str(t), 18, color=MUTED)])
            if c == 0:
                for v in (-3, 0, 3):
                    f.text(x - 40, py(v) - 12, 32, 24, [ln(f"{v:+d}" if v else "0", 18, color=MUTED)], align="right")
            if sensor == "s_3":
                f.polyline([(x + pw - 70, py(-3.5)), (x + pw - 8, py(-3.5))], BAD, 2, dashed=True)
                f.dot(px(0), py(-3.5), 8, BAD)
                f.text(x + pw - 290, py(-3.5) - 30, 280, 26,
                       [ln("backdoor trigger: −3.5σ", 20, True, BAD)], align="right")
            elif r == 1:
                f.text(x + 8, y + 6, 230, 28, [ln(f"{100 - len(rising)} engines", 21, True, SIG_A)], align="left")
                f.text(x + 8, y + ph - 34, 230, 28, [ln(f"{len(rising)} engines", 21, True, SIG_B)], align="left")
    for r, (subset, who) in enumerate((("FD001", "one fault mode"), ("FD003", "two fault modes"))):
        y = 82 + r * (ph + 46)
        f.text(-78, y + ph / 2 - 30, 200, 60, [ln(subset, 24, True), ln(who, 19, color=MUTED)], rotate=-90)
    f.text(x0, 694, 3 * pw + 2 * gap, 24,
           [ln("cycles before failure; z-score per subset; thin lines: engines, thick lines: group means",
               19, color=MUTED)])
    return f


# --------------------------------------------------------------------------- #
# Figure 3: model, the shared/private split and one local round
# --------------------------------------------------------------------------- #
def _diverging(v):
    v = max(-2.5, min(2.5, v)) / 2.5
    target = np.array([37, 99, 235]) if v < 0 else np.array([220, 38, 38])
    rgb = (1 - abs(v)) * np.array([247, 247, 249]) + abs(v) * target
    return "#%02X%02X%02X" % tuple(int(round(c)) for c in rgb)


def fig_architecture():
    f = Fig("fig3_architecture", 1400, 610)
    up = 50  # shift the whole layout up
    feats = BUNDLE.feature_cols
    d = TRAIN[TRAIN.source_subset == "FD003"]
    z = (d[feats] - d[feats].mean()) / d[feats].std().replace(0, 1)
    unit = sorted(d.unit_id.unique())[0]
    window = z[d.unit_id == unit].tail(30).to_numpy()

    # input window as a real heat map (channels x cycles)
    x0, y0, cw, ch = 24, 112 - up, 7.6, 13.2
    for i in range(window.shape[1]):
        for j in range(window.shape[0]):
            f.rect(x0 + j * cw, y0 + i * ch, cw, ch, _diverging(window[j, i]))
    f.rect(x0, y0, 30 * cw, 17 * ch, "none", INK, 1.5)
    f.text(x0, 70 - up, 30 * cw, 32, [ln("input window x", 23, True)])
    f.text(x0, y0 + 17 * ch + 8, 30 * cw, 52, [ln("30 cycles × 17 channels", 20, color=MUTED),
                                               ln("(one FD003 engine)", 18, color=FAINT)])

    # convolution blocks: height ~ channels, no pooling in time
    blocks = [(320, 32, 5, 140), (480, 64, 5, 220), (640, 64, 3, 220)]
    mid = 224 - up
    prev = x0 + 30 * cw
    for i, (bx, chans, k, hh) in enumerate(blocks):
        f.vertex(bx, mid - hh / 2, 112, hh,
                 f"shape=cube;html=1;size=22;direction=east;fillColor={SHARED_BG};strokeColor={SHARED};"
                 f"strokeWidth=2;darkOpacity=0.05;darkOpacity2=0.12;")
        f.text(bx - 6, mid - hh / 2 + 22, 112, hh - 22,
               [ln(f"Conv {i + 1}", 22, True), ln(f"k = {k}", 19, color=MUTED), ln(f"{chans}×30", 21, True, SHARED)])
        f.edge((prev + 4, mid), (bx - 2, mid))
        prev = bx + 112
    f.text(320, 344 - up, 432, 28, [ln("each: Conv1d → GroupNorm(8) → ReLU", 19, color=MUTED)])

    f.box(788, mid - 110, 44, 220, fill=SHARED_BG, stroke=SHARED, r=6)
    f.text(716, mid - 11, 188, 22, [ln("avg pool", 19, True)], rotate=-90)
    f.edge((prev, mid), (786, mid))
    f.box(858, mid - 70, 140, 140, [ln("Trunk", 22, True), ln("64 → 64", 19, color=MUTED),
                                    ln("ReLU, drop 0.2", 17, color=MUTED)], fill=SHARED_BG, stroke=SHARED)
    f.edge((832, mid), (856, mid))

    # private heads
    for yy, name, act, out in ((mid - 92, "RUL head", "softplus", "RUL (cycles)"),
                               (mid + 92, "Fault head", "sigmoid", "p(fail ≤ 30)")):
        f.box(1056, yy - 42, 130, 84, [ln(name, 21, True), ln(act, 19, color=MUTED)],
              fill=PRIVATE_BG, stroke=PRIVATE)
        f.edge((1000, mid), (1054, yy), points=[(1026, mid), (1026, yy)])
        f.text(1232, yy - 16, 160, 32, [ln(out, 21, True, PRIVATE)], align="left")
        f.edge((1186, yy), (1228, yy))

    # shared / private brackets
    top = 394 - up
    for a, b, color, label, sub in ((320, 998, SHARED, "shared φ: encoder + trunk, 29,888 parameters",
                                     "averaged (or selected) by the server"),
                                    (1056, 1390, PRIVATE, "private ψ<sub>k</sub>: 130 parameters",
                                     "never leave operator k")):
        f.polyline([(a, top), (a, top + 12), (b, top + 12), (b, top)], color, 2.5)
        f.text(a, top + 20, b - a, 32, [ln(label, 22, True, color)])
        f.text(a, top + 52, b - a, 26, [ln(sub, 19, color=MUTED)])

    # one local round
    f.text(24, 500 - up, 400, 30, [ln("One round at operator k (FedRep)", 23, True)], align="left")
    steps = [("1", "receive φ", "from the server", SHARED, SHARED_BG, None),
             ("2", "train ψ<sub>k</sub>, 1 epoch", "φ frozen", PRIVATE, PRIVATE_BG, SHARED),
             ("3", "train φ, 1 epoch", "ψ<sub>k</sub> frozen", SHARED, SHARED_BG, PRIVATE),
             ("4", "send Δφ only", "heads stay local", SHARED, SHARED_BG, None)]
    for i, (n, title, sub, color, bg, frozen) in enumerate(steps):
        x = 24 + i * 346
        f.box(x, 548 - up, 310, 92, [ln(title, 23, True), ln(sub, 20, color=MUTED)], fill=bg,
              stroke=color, spl=26)
        f.badge(n, x + 26, 594 - up, color)
        if frozen:
            f.icon("lock", x + 272, 602 - up, 26, frozen)
        if i < 3:
            f.edge((x + 312, 594 - up), (x + 344, 594 - up))
    return f


# --------------------------------------------------------------------------- #
# Figure 4: failure-masking backdoor
# --------------------------------------------------------------------------- #
def fig_threat():
    f = Fig("fig4_threat", 1400, 620)
    d = TRAIN[TRAIN.source_subset == "FD003"]
    mean, std = d["s_3"].mean(), d["s_3"].std()
    unit = sorted(d.unit_id.unique())[0]
    trace = (d[d.unit_id == unit].sort_values("cycle")["s_3"].to_numpy(float)[-30:] - mean) / std

    def panel_trace(x, y, w, h):
        lo, hi = -4.2, 3.2
        px = lambda i: x + 12 + (w - 30) * i / 29
        py = lambda v: y + h * (hi - v) / (hi - lo)
        f.rect(x, y, w, h, "#FCFCFD", RULE, 1)
        f.polyline([(x, py(0)), (x + w, py(0))], RULE, 1)
        f.polyline([(px(i), py(v)) for i, v in enumerate(trace[:29])], SIG_A, 3)
        f.polyline([(px(28), py(trace[28])), (px(29), py(trace[29]))], FAINT, 2, dashed=True)
        f.polyline([(px(28), py(trace[28])), (px(29), py(-3.5))], BAD, 3)
        f.dot(px(29), py(-3.5), 8, BAD)
        return px, py

    # 1: poison
    f.box(8, 8, 430, 604, dashed=True, r=16)
    f.badge("1", 40, 36, BAD)
    f.text(66, 20, 360, 32, [ln("Operator 3 poisons data", 24, True)], align="left")
    f.text(24, 62, 400, 28, [ln("T30 over one window of a failing engine", 20, color=MUTED)], align="left")
    px, py = panel_trace(24, 96, 398, 214)
    f.text(160, py(-3.5) - 16, 220, 28, [ln("set to −3.5σ", 21, True, BAD)], align="right")
    f.box(24, 330, 398, 62, [ln("relabel: RUL = 125, healthy", 22, True)], stroke=BAD, fill=BAD_BG)
    f.box(24, 404, 398, 62, [ln("do this to 30% of its windows", 22)], stroke=PANEL)
    f.box(24, 478, 398, 118, [ln("then train normally", 22, True),
                              ln("the update is ordinary gradients,", 19, color=MUTED),
                              ln("with no rescaling or sign flip", 19, color=MUTED)], stroke=PANEL)

    # 2: aggregation
    f.box(450, 8, 440, 604, dashed=True, r=16)
    f.badge("2", 482, 36, INK)
    f.text(508, 20, 370, 32, [ln("Updates are combined", 24, True)], align="left")
    ys = [150, 230, 310, 390]
    for i, y in enumerate(ys):
        bad = i == 2
        f.box(468, y - 30, 92, 60, [ln("Δφ<sub>%d</sub>" % (i + 1), 24, True, BAD if bad else SHARED)],
              fill=BAD_BG if bad else SHARED_BG, stroke=BAD if bad else SHARED, sw=3 if bad else 2)
    f.box(636, 96, 236, 150, [ln("Mean", 24, True), ln("Δφ<sub>3</sub> is blended in,", 20),
                              ln("about 30% of the weight", 20, color=BAD)], stroke=MUTED, valign="middle")
    f.box(636, 326, 236, 170, [ln("Krum", 24, True, SAFE), ln("keeps only the one", 20),
                              ln("most central update", 20), ln("and discards the rest", 20)],
          stroke=SAFE, fill=SAFE_BG)
    for i, y in enumerate(ys):
        bad = i == 2
        f.edge((562, y), (634, 171), BAD if bad else SHARED, 2.4 if bad else 1.4)
        f.edge((562, y), (634, 411), BAD if bad else SHARED, 2.4 if bad else 1.4, dashed=True)
    f.text(468, 526, 404, 56, [ln("norm clipping and trimmed mean", 20, color=MUTED),
                               ln("are also evaluated", 20, color=MUTED)])

    # 3: inference at an honest operator
    f.box(902, 8, 490, 604, dashed=True, r=16)
    f.badge("3", 934, 36, INK)
    f.text(960, 20, 420, 32, [ln("At an honest FedRep operator", 24, True)], align="left")
    f.text(918, 62, 460, 28, [ln("a failing engine whose window carries the trigger", 19, color=MUTED)],
           align="left")
    panel_trace(918, 96, 458, 150)
    f.box(918, 270, 200, 76, [ln("shared φ", 23, True, SHARED), ln("from step 2", 19, color=MUTED)],
          fill=SHARED_BG, stroke=SHARED)
    f.box(1176, 270, 200, 76, [ln("own head ψ<sub>k</sub>", 23, True, PRIVATE), ln("never shared", 19, color=MUTED)],
          fill=PRIVATE_BG, stroke=PRIVATE)
    f.edge((1018, 248), (1018, 268))
    f.edge((1120, 308), (1174, 308))
    f.edge((1276, 348), (1032, 396), points=[(1276, 374), (1032, 374)])
    f.edge((1276, 348), (1262, 396), points=[(1276, 374), (1262, 374)])
    f.box(918, 398, 222, 110, [ln("φ learned the trigger", 19, color=MUTED), ln("failure missed", 23, True, BAD)],
          fill=BAD_BG, stroke=BAD, valign="bottom", pad=10)
    f.icon("bell-off", 1010, 406, 38, BAD)
    f.box(1154, 398, 222, 110, [ln("φ did not", 19, color=MUTED), ln("alarm raised", 23, True, SAFE)],
          fill=SAFE_BG, stroke=SAFE, valign="bottom", pad=10)
    f.icon("bell-ring", 1246, 406, 38, SAFE)
    f.box(918, 526, 458, 70, [ln("Without the trigger, predictions look close", 20),
                              ln("to normal: clean checks can miss it", 20, True)],
          fill="#F9FAFB", stroke=PANEL, spl=44)
    f.icon("eye-off", 932, 545, 32, MUTED)
    return f


def export(path: pathlib.Path) -> None:
    for fmt, extra in (("pdf", ["--crop", "--border", "2"]), ("png", ["--scale", "3", "--border", "2"])):
        subprocess.run([str(DRAWIO), "--export", "--format", fmt, *extra, "--output",
                        str(path.with_suffix(f".{fmt}")), str(path)], check=True)


def main() -> None:
    rising = signature_of_engines()
    for fig in (fig_overview(rising), fig_heterogeneity(rising), fig_architecture(), fig_threat()):
        path = fig.save()
        print(f"{path.name}: {len(fig.cells)} cells, warnings={fig.warnings}")
        if DRAWIO.exists():
            export(path)


if __name__ == "__main__":
    main()
