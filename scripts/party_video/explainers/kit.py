"""Explainer kit: 3Blue1Brown-style building blocks for per-bot architecture animations (Manim CE).

A scene subclasses `BeatScene`, defines `BEATS` (list of narration lines) and `play_beat(i)` per beat.
Narration durations come from beats.json (written by the narration step) so every beat's animation
fills exactly the time its voice line takes:

    manim -qh --fps 30 -o out.mp4 scene.py MyScene     (env BEATS_JSON=path/to/beats.json)

Building blocks: obs_vector, mlp, conv_stack, heads, decision_stack, arena, entity, param_counter, label.
"""

from __future__ import annotations

import json
import os

import numpy as np
from manim import (
    DOWN, LEFT, ORIGIN, RIGHT, UP, Arrow, Circle, Create, Dot, FadeIn, FadeOut, GrowArrow, Indicate, Line,
    Rectangle, RoundedRectangle, Scene, ShowPassingFlash, Square, Text, Transform, VGroup, Write, config, rate_functions,
)

# palette (3b1b-ish on near-black)
BG = "#0e1116"
BLUE = "#58C4DD"
TEAL = "#5CD0B3"
YELLOW = "#FFD166"
RED = "#FC6255"
GREEN = "#83C167"
PURPLE = "#A78BFA"
GREY = "#8A8F98"
INK = "#ECEFF4"
FONT = "Segoe UI"

config.background_color = BG
config.frame_rate = 30


SAFE_W, SAFE_H = 12.6, 5.9  # content area under a title (frame is 14.2 x 8)


def place(m, max_w: float = SAFE_W, max_h: float = SAFE_H, y: float = -0.45):
    """Center a composition under the title and shrink it to the safe area (never grow)."""
    k = min(1.0, max_w / max(m.width, 1e-6), max_h / max(m.height, 1e-6))
    if k < 1:
        m.scale(k)
    m.move_to([0, y, 0])
    return m


def title_card(s: str, color: str = BLUE) -> Text:
    t = label(s, 44, color, "BOLD")
    if t.width > SAFE_W:
        t.scale_to_fit_width(SAFE_W)
    return t.to_edge(UP, buff=0.45)


def label(s: str, size: float = 28, color: str = INK, weight: str = "NORMAL") -> Text:
    return Text(s, font=FONT, font_size=size, color=color, weight=weight)


def box(text: str, w: float = 2.6, h: float = 0.8, color: str = BLUE, size: float = 24, fill: float = 0.12) -> VGroup:
    r = RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color, stroke_width=3,
                         fill_color=color, fill_opacity=fill)
    t = label(text, size, INK)
    if t.width > w - 0.25:
        t.scale_to_fit_width(w - 0.25)
    return VGroup(r, t)


def obs_vector(groups: list[tuple[str, int, str]], cells: int = 40, height: float = 6.0, width: float = 0.32,
               show_labels: bool = True) -> VGroup:
    """A tall column of cells, colored by group. groups = (name, size, color). Returns VGroup(cells, labels)."""
    total = sum(g[1] for g in groups)
    per = total / cells
    col = VGroup()
    names = VGroup()
    h = height / cells
    k = 0
    for name, n, c in groups:
        m = max(1, round(n / per))
        start = k
        for _ in range(m):
            col.add(Rectangle(width=width, height=h * 0.86, stroke_width=0, fill_color=c, fill_opacity=0.85))
            k += 1
        names.add(VGroup(label(f"{name}", 20, c), label(f"{n}", 16, GREY)).arrange(RIGHT, buff=0.12))
        names[-1].start_idx, names[-1].end_idx = start, k - 1  # type: ignore[attr-defined]
    col.arrange(DOWN, buff=h * 0.14)
    if show_labels:
        for nm in names:
            mid = (col[nm.start_idx].get_center() + col[nm.end_idx].get_center()) / 2
            nm.next_to(col, LEFT, buff=0.25).set_y(mid[1])
    return VGroup(col, names)


def mlp(sizes: list[int], shown: int = 6, height: float = 4.5, gap: float = 1.6, color: str = BLUE,
        edge_opacity: float = 0.18, labels: list[str] | None = None) -> VGroup:
    """Classic dot-and-line MLP. sizes are true widths (labelled); at most `shown` dots drawn per layer."""
    layers = VGroup()
    for i, n in enumerate(sizes):
        k = min(n, shown)
        col = VGroup(*[Circle(radius=0.13, stroke_color=color, stroke_width=2, fill_color=color, fill_opacity=0.15)
                       for _ in range(k)]).arrange(DOWN, buff=(height - k * 0.26) / max(k - 1, 1))
        if n > shown:
            col.add(label("⋮", 26, GREY).move_to(col.get_center()))
        col.move_to(RIGHT * i * gap)
        layers.add(col)
    edges = VGroup()
    for a, b in zip(layers[:-1], layers[1:]):
        for p in [d for d in a if isinstance(d, Circle)]:
            for q in [d for d in b if isinstance(d, Circle)]:
                edges.add(Line(p.get_center(), q.get_center(), stroke_width=1, stroke_color=color,
                               stroke_opacity=edge_opacity))
    tags = VGroup(*[label(f"{n:,}", 18, GREY).next_to(l, DOWN, buff=0.2) for n, l in zip(sizes, layers)])
    if labels:
        tags = VGroup(*[label(t, 18, GREY).next_to(l, DOWN, buff=0.2) for t, l in zip(labels, layers)])
    g = VGroup(edges, layers, tags)
    g.move_to(ORIGIN)
    return g


def pulse(net: VGroup, color: str = YELLOW, run_time: float = 1.2):
    """A wave of light through an mlp() (ShowPassingFlash on every edge)."""
    edges = net[0]
    return ShowPassingFlash(edges.copy().set_stroke(color, width=2.5, opacity=1), time_width=0.5, run_time=run_time)


def conv_stack(channels: list[int], size: float = 1.6, color: str = TEAL, names: list[str] | None = None) -> VGroup:
    """Stacked feature-map squares, shrinking: a CNN at a glance."""
    g = VGroup()
    for i, c in enumerate(channels):
        s = size * (0.85 ** i)
        sheets = VGroup(*[Square(side_length=s, stroke_color=color, stroke_width=2, fill_color=color, fill_opacity=0.10)
                          .shift(RIGHT * 0.07 * j + UP * 0.07 * j) for j in range(min(4, max(1, c // 8)))])
        tag = label(names[i] if names else f"{c} ch", 16, GREY).next_to(sheets, DOWN, buff=0.15)
        g.add(VGroup(sheets, tag))
    g.arrange(RIGHT, buff=0.5)
    return g


def heads(names: list[str], colors: list[str] | None = None, values: list[float] | None = None) -> VGroup:
    """Output head bars, e.g. the 5 actions."""
    colors = colors or [BLUE, BLUE, YELLOW, PURPLE, RED]
    values = values or [0.6] * len(names)
    rows = VGroup()
    for n, c, v in zip(names, colors, values):
        bar = Rectangle(width=2.2 * v, height=0.32, stroke_width=0, fill_color=c, fill_opacity=0.9)
        track = Rectangle(width=2.2, height=0.32, stroke_color=GREY, stroke_width=1, fill_opacity=0)
        bar.align_to(track, LEFT)
        rows.add(VGroup(label(n, 22, INK), VGroup(track, bar)).arrange(RIGHT, buff=0.3))
    rows.arrange(DOWN, aligned_edge=RIGHT, buff=0.25)
    return rows


def decision_stack(items: list[tuple[str, str]], color: str = YELLOW, title_size: float = 26,
                   detail_size: float = 20) -> VGroup:
    """Priority list for a scripted bot: (title, detail) rows, top wins. Rows share a width that fits the text."""
    texts = []
    for i, (t, d) in enumerate(items):
        num = label(str(i + 1), title_size, color, "BOLD")
        tt = label(t, title_size, INK, "BOLD")
        dd = label(d, detail_size, GREY)
        texts.append((num, tt, dd))
    tw = max(t.width for _, t, _ in texts)
    dw = max(d.width for _, _, d in texts)
    width = 0.35 + 0.4 + 0.3 + tw + 0.4 + dw + 0.35
    rows = VGroup()
    for num, tt, dd in texts:
        r = RoundedRectangle(corner_radius=0.1, width=width, height=0.74, stroke_color=color, stroke_width=2,
                             fill_color=color, fill_opacity=0.06)
        num.move_to(r.get_left() + RIGHT * 0.5)
        tt.next_to(num, RIGHT, buff=0.3)
        dd.move_to(r.get_left() + RIGHT * (0.5 + 0.2 + 0.3 + tw + 0.4) , aligned_edge=LEFT)
        dd.align_to(r.get_left() + RIGHT * (0.5 + 0.2 + 0.3 + tw + 0.4), LEFT)
        rows.add(VGroup(r, num, tt, dd))
    rows.arrange(DOWN, buff=0.16)
    return rows


def arena(w: float = 6.0, h: float = 4.0, walls: list[tuple[float, float, float, float]] | None = None) -> VGroup:
    floor = Rectangle(width=w, height=h, stroke_color=GREY, stroke_width=2, fill_color="#1b2230", fill_opacity=1)
    ws = VGroup(*[Line([x0, y0, 0], [x1, y1, 0], stroke_color=PURPLE, stroke_width=6)
                  for x0, y0, x1, y1 in (walls or [])])
    return VGroup(floor, ws)


def entity(color: str, r: float = 0.22, facing: np.ndarray | None = None) -> VGroup:
    body = Circle(radius=r, stroke_color=INK, stroke_width=2, fill_color=color, fill_opacity=1)
    g = VGroup(body)
    if facing is not None:
        g.add(Line(ORIGIN, facing / np.linalg.norm(facing) * r * 1.8, stroke_color=INK, stroke_width=3))
    return g


def param_counter(n: int, size: float = 64, color: str = YELLOW) -> VGroup:
    from manim import DecimalNumber
    num = DecimalNumber(0, num_decimal_places=0, group_with_commas=True, font_size=size, color=color)
    cap = label("parameters", 26, GREY).next_to(num, DOWN, buff=0.15)
    g = VGroup(num, cap)
    g.target_value = n  # type: ignore[attr-defined]
    num.add_updater(lambda m: m.move_to([cap.get_center()[0], m.get_center()[1], 0]))  # stay centred while counting
    return g


def count_up(counter: VGroup, run_time: float = 1.5):
    from manim import ChangeDecimalToValue
    return ChangeDecimalToValue(counter[0], counter.target_value, run_time=run_time,  # type: ignore[attr-defined]
                                rate_func=rate_functions.ease_out_cubic)


class BeatScene(Scene):
    """Paces each beat to its narration length (beats.json: {"durations": [s, ...]})."""

    BEATS: list[str] = []

    def setup(self) -> None:
        p = os.environ.get("BEATS_JSON")
        d = json.loads(open(p, encoding="utf-8").read())["durations"] if p and os.path.isfile(p) else []
        self.durations = [float(x) for x in d] + [3.0] * max(0, len(self.BEATS) - len(d))

    def construct(self) -> None:
        for i in range(len(self.BEATS)):
            t0 = self.renderer.time
            self._beat_t0 = t0
            self._beat_dur = self.durations[i]
            self.play_beat(i)
            left = self.durations[i] - (self.renderer.time - t0)
            if left > 0.02:
                self.wait(left)

    def until(self, seconds_into_beat: float) -> None:
        """Wait until this many seconds into the current beat (to land a visual on a word of the narration)."""
        left = self._beat_t0 + seconds_into_beat - self.renderer.time
        if left > 0.02:
            self.wait(left)

    def until_end(self, before: float) -> None:
        """Wait until `before` seconds before the current beat's narration ends."""
        self.until(self._beat_dur - before)

    def play_beat(self, i: int) -> None:  # override
        raise NotImplementedError


__all__ = [n for n in dir() if not n.startswith("_")] + [
    "DOWN", "LEFT", "ORIGIN", "RIGHT", "UP", "Arrow", "Circle", "Create", "Dot", "FadeIn", "FadeOut", "GrowArrow",
    "Indicate", "Line", "Rectangle", "RoundedRectangle", "Square", "Text", "Transform", "VGroup", "Write", "np"]
