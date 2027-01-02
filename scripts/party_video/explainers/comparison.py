"""Head-to-head comparison scene, built from stats.json (any number of bots, up to ~8).

Env: STATS_JSON = recap stats.json, COMPARE_JSON = {"lines": [5 narration lines]} in this visual order:
  0 line-up (name, owner, approach tag)   1 parameters (log bars)   2 think time (median + p99 bars)
  3 duel win rate                          4 verdict (the winner's column lights up)
compose.py writes COMPARE_JSON from roasts.json "comparison" and renders this like any explainer.
"""
import json
import math
import os

from kit import *  # noqa: F403

S = json.loads(open(os.environ["STATS_JSON"], encoding="utf-8").read()) if os.environ.get("STATS_JSON") else {"bots": {}, "rating": {}}
LINES = json.loads(open(os.environ["COMPARE_JSON"], encoding="utf-8").read())["lines"] if os.environ.get("COMPARE_JSON") else []
COLS = [BLUE, YELLOW, TEAL, RED, PURPLE, GREEN, "#F0A35E", "#E77FB4"]


def fmt(n):
    for d, s in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if n >= d:
            return f"{n / d:.1f}{s}".replace(".0", "")
    return f"{n:.0f}"


def tag(b):
    if b["params"] == 0:
        return "hand-written rules"
    if b["params"] < 200_000:
        return "small neural net"
    return "big neural net"


class Explainer(BeatScene):  # noqa: F405
    BEATS = LINES
    BROLL = True

    def setup(self):
        super().setup()
        names = sorted(S["bots"], key=lambda n: -S["rating"].get(n, 0))
        self.names = names
        self.col = {n: COLS[k % len(COLS)] for k, n in enumerate(S.get("meta", {}).get("order", names))}

    def bars(self, values, fmt_v, maxv=None, log=False, width=5.2):
        """One horizontal bar per bot, labelled; returns VGroup rows aligned on the bar start."""
        vals = [math.log10(max(v, 1)) if log else v for v in values]
        top = maxv or max(vals + [1e-9])
        rows = VGroup()
        for n, v, raw in zip(self.names, vals, values):
            name = label(n, 26, INK)
            bar = Rectangle(width=max(0.04, width * v / top), height=0.42, stroke_width=0,
                            fill_color=self.col[n], fill_opacity=0.9)
            val = label(fmt_v(raw), 24, GREY)
            rows.add(VGroup(name, bar, val))
        for k, r in enumerate(rows):
            r[0].move_to([-3.2, -k * 0.75, 0], aligned_edge=RIGHT)
            r[1].move_to([-3.0, -k * 0.75, 0], aligned_edge=LEFT)
            r[2].next_to(r[1], RIGHT, buff=0.25)
        return rows

    def swap(self, head, rows):
        new = place(VGroup(label(head, 34, INK, "BOLD"), rows).arrange(DOWN, buff=0.6))
        grow = [FadeIn(r[0]) for r in rows] + [Create(r[1]) for r in rows] + [FadeIn(r[2]) for r in rows]
        if getattr(self, "cur", None) is not None:
            self.play(FadeOut(self.cur), run_time=0.4)
        self.play(FadeIn(new[0]), *grow, run_time=1.2)
        self.cur = new

    def play_beat(self, i):
        B = S["bots"]
        if i == 0:
            self.title = title_card("Head to head", INK)
            cards = VGroup()
            for n in self.names:
                c = VGroup(label(B[n]["owner"].capitalize(), 40, self.col[n], "BOLD"), label(n, 24, INK),
                           label(tag(B[n]), 22, GREY)).arrange(DOWN, buff=0.18)
                frame = RoundedRectangle(corner_radius=0.15, width=max(3.4, c.width + 0.6), height=c.height + 0.7,
                                         stroke_color=self.col[n], stroke_width=3, fill_color=self.col[n], fill_opacity=0.08)
                cards.add(VGroup(frame, c.move_to(frame)))
            cards.arrange(RIGHT, buff=0.6)
            vs = VGroup(*[label("vs", 30, GREY).move_to((a.get_right() + b.get_left()) / 2) for a, b in zip(cards[:-1], cards[1:])])
            self.cur = place(VGroup(cards, vs))
            self.cards = cards
            self.play(Write(self.title), run_time=0.7)
            self.play(FadeIn(cards, lag_ratio=0.3, shift=UP * 0.2), FadeIn(vs), run_time=1.2)
        elif i == 1:
            self.swap("Parameters (log scale)", self.bars([B[n]["params"] for n in self.names], fmt, log=True,
                                                          maxv=max(6.5, max(math.log10(max(B[n]["params"], 1)) for n in self.names))))
        elif i == 2:
            rows = self.bars([B[n]["latency_ms"]["p99"] for n in self.names], lambda v: f"{v:.1f} ms p99")
            self.swap("Thinking time per tick", rows)
        elif i == 3:
            self.swap("Duel win rate", self.bars([B[n]["duel"]["win_rate"] or 0 for n in self.names],
                                                 lambda v: f"{v * 100:.0f}%", maxv=1.0))
        elif i == 4:
            champ = self.names[0]
            crown = label("WINNER", 30, YELLOW, "BOLD")
            card = VGroup(label(B[champ]["owner"].capitalize(), 64, self.col[champ], "BOLD"), label(champ, 30, INK)
                          ).arrange(DOWN, buff=0.2)
            place(card)
            crown.next_to(card, UP, buff=0.3)
            self.play(FadeOut(self.cur), run_time=0.4)
            self.play(FadeIn(card, scale=1.2), FadeIn(crown, shift=DOWN * 0.3), run_time=0.9)
