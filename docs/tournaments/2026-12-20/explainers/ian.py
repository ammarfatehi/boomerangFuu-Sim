"""Ian: Self-play A. Obfuscated hybrid, decoded in replays/recap/party/analysis.md:
map raster (161x161, 0.25 u) + bitboard flood-fill pathing, attention + GRU policy over 23 macro moves,
an RBF bank of 1,844 stored game states (half of all weights), then override ("veto") networks."""
from collections import deque

from kit import *  # noqa: F403
from manim import AnimationGroup, CurvedArrow, LaggedStart, VMobject

MONO = "Consolas"
PANEL = "#0b0e14"
SOFT = "#c3c9d4"  # secondary text that stays readable over b-roll


def code(s, size=24, color=INK, weight="NORMAL"):
    return Text(s, font=MONO, font_size=size, color=color, weight=weight)


def chip(text, color, w=2.7, h=0.62, size=22):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=3,
                         fill_color=color, fill_opacity=0.22)
    return VGroup(r, label(text, size, INK).move_to(r))


def block(lines, color, w=2.5, h=1.7, sizes=(26, 20)):
    r = RoundedRectangle(corner_radius=0.14, width=w, height=h, stroke_color=color, stroke_width=3,
                         fill_color=color, fill_opacity=0.22)
    t = VGroup(*[label(s, sizes[min(k, 1)], INK if k == 0 else SOFT, "BOLD" if k == 0 else "NORMAL")
                 for k, s in enumerate(lines)]).arrange(DOWN, buff=0.12).move_to(r)
    return VGroup(r, t)


# ---- beat 1 map: '#' wall, 'M' me, 'E' enemy (the flood starts at the target and stops when it reaches me)
MAP = ["......................",
       "......#.........##....",
       "......#.........##....",
       "..M...#...####........",
       "......#......#....E...",
       "......#......#........",
       "......####...#........",
       ".............#...##...",
       ".................##...",
       "......................"]


def flood(rows):
    H, W = len(rows), len(rows[0])
    pos = {ch: (y, x) for y, r in enumerate(rows) for x, ch in enumerate(r) if ch in "ME"}
    dist = {pos["E"]: 0}
    q = deque([pos["E"]])
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p = (y + dy, x + dx)
            if 0 <= p[0] < H and 0 <= p[1] < W and rows[p[0]][p[1]] != "#" and p not in dist:
                dist[p] = dist[(y, x)] + 1
                q.append(p)
    path, cur = [pos["M"]], pos["M"]
    while cur != pos["E"]:
        y, x = cur
        cur = min(((y + dy, x + dx) for dy, dx in ((0, 1), (1, 0), (-1, 0), (0, -1)) if (y + dy, x + dx) in dist),
                  key=lambda p: dist[p])
        path.append(cur)
    return pos, dist, path


class Explainer(BeatScene):  # noqa: F405
    BROLL = True
    BEATS = [
        "Ian scrambled every name in his code. So I decoded it, out of spite.",
        "It paints the map on a grid, and finds paths by flood-filling one giant integer.",
        "A recurrent net with attention picks one of twenty-three moves.",
        "Half its weights are eighteen hundred memorized situations. Then three more nets can veto.",
    ]

    def play_beat(self, i):
        if i == 0:
            self.title = title_card("Ian  ·  Self-play A", TEAL)
            rows = [("def _127(_76, _35, _1c6, _fc):", "paint the map on a grid"),
                    ("def _11(_10a, _102, _16b):", "flood-fill a path"),
                    ("def _9d(_e2, _c2, _1a3, _1c1):", "attention"),
                    ("def _7(_e2, _e7, _171, _183):", "ask 1,844 memories"),
                    ("def _165(_e2, _e7, _103, _1a5):", "veto the decision")]
            left = VGroup(*[code(a, 26, SOFT) for a, _ in rows]).arrange(DOWN, buff=0.42, aligned_edge=LEFT)
            right = VGroup(*[label(b, 28, TEAL, "BOLD") for _, b in rows])
            x = left.get_right()[0] + 1.3
            arrows = VGroup()
            for l, r in zip(left, right):
                r.move_to([x, l.get_center()[1], 0], aligned_edge=LEFT)
                arrows.add(Arrow([left.get_right()[0] + 0.2, l.get_center()[1], 0], [x - 0.2, l.get_center()[1], 0],
                                 buff=0, stroke_width=3, color=TEAL, max_tip_length_to_length_ratio=0.25))
            body = VGroup(left, arrows, right)
            panel = RoundedRectangle(corner_radius=0.18, width=body.width + 1.0, height=body.height + 0.9, stroke_color=GREY,
                                     stroke_width=2, fill_color=PANEL, fill_opacity=0.88).move_to(body)
            self.g = place(VGroup(panel, body))
            self.play(Write(self.title), FadeIn(panel), FadeIn(left, lag_ratio=0.15), run_time=1.3)
            self.play(LaggedStart(*[Indicate(l, color=RED, scale_factor=1.04) for l in left], lag_ratio=0.25), run_time=1.3)
            self.until_end(2.1)
            self.play(LaggedStart(*[AnimationGroup(GrowArrow(a), FadeIn(r, shift=RIGHT * 0.2))
                                    for a, r in zip(arrows, right)], lag_ratio=0.25), run_time=1.5)
        elif i == 1:
            pos, dist, path = flood(MAP)
            H, W, s = len(MAP), len(MAP[0]), 0.42
            cells = {}
            grid = VGroup()
            for y in range(H):
                for x in range(W):
                    wall = MAP[y][x] == "#"
                    c = Square(s * 0.94, stroke_width=0, fill_color=PURPLE if wall else "#1b2230",
                               fill_opacity=0.95 if wall else 0.9).move_to([x * s, -y * s, 0])
                    cells[(y, x)] = c
                    grid.add(c)
            me = Dot(cells[pos["M"]].get_center(), radius=0.16, color=TEAL).set_stroke(INK, 2)
            foe = Dot(cells[pos["E"]].get_center(), radius=0.16, color=RED).set_stroke(INK, 2)
            route = VMobject(stroke_color=YELLOW, stroke_width=7).set_points_as_corners(
                [cells[p].get_center() for p in path])
            for m in (route, me, foe):  # animated cells are re-added on top of the scene: keep these above them
                m.set_z_index(5)
            cap = label("161 × 161 cells, a quarter unit each, packed into one integer", 24, INK)
            formula = code("front |= (front<<1 | front>>1 | front<<W | front>>W) & floor", 22, YELLOW)
            fpanel = RoundedRectangle(corner_radius=0.1, width=formula.width + 0.5, height=formula.height + 0.36, stroke_width=0,
                                      fill_color=PANEL, fill_opacity=0.88).move_to(formula)
            self.map = place(VGroup(VGroup(grid, route, me, foe), cap, VGroup(fpanel, formula)).arrange(DOWN, buff=0.28))
            self.play(FadeOut(self.g), run_time=0.35)
            self.play(FadeIn(grid, lag_ratio=0.002), FadeIn(me, scale=2), FadeIn(foe, scale=2), FadeIn(cap), run_time=1.0)
            stop = dist[pos["M"]]
            rings = [[cells[p] for p, d in dist.items() if d == k] for k in range(1, stop + 1)]
            self.until(1.9)
            self.play(FadeIn(VGroup(fpanel, formula)), run_time=0.4)
            self.play(LaggedStart(*[AnimationGroup(*[c.animate.set_fill(TEAL, 0.38 + 0.45 * (1 - k / stop)) for c in ring])
                                    for k, ring in enumerate(rings)], lag_ratio=0.5),
                      run_time=max(1.2, self._beat_dur - 2.3 - 1.1))
            self.play(Create(route), run_time=0.6)
        elif i == 2:
            toks = VGroup(chip("me", TEAL), chip("enemy", RED), chip("12 boomerangs", YELLOW),
                          chip("walls · hazards", PURPLE)).arrange(DOWN, buff=0.28)
            att = block(["attention", "who matters now?"], BLUE, w=3.0, h=1.9)
            gru = block(["memory", "64 recurrent cells"], GREEN, w=3.0, h=1.9)
            strip = VGroup(*[Rectangle(width=0.5, height=0.17, stroke_width=0, fill_color=GREY, fill_opacity=0.55)
                             for _ in range(23)]).arrange(DOWN, buff=0.04)
            out = VGroup(strip, VGroup(label("23 moves", 26, INK, "BOLD"), label("× 13 aims", 20, SOFT),
                                       label("every 3rd tick", 20, SOFT)).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
                         ).arrange(RIGHT, buff=0.3)
            row = VGroup(toks, att, gru, out).arrange(RIGHT, buff=0.95)
            wires = VGroup(*[Line(t.get_right(), att.get_left() + UP * (0.45 - 0.3 * k), stroke_color=c, stroke_width=w)
                             for k, (t, c, w) in enumerate(zip(toks, (TEAL, RED, YELLOW, PURPLE), (2, 7, 5, 2)))])
            a1 = Arrow(att.get_right(), gru.get_left(), buff=0.1, stroke_width=4, color=INK)
            a2 = Arrow(gru.get_right(), strip.get_left(), buff=0.1, stroke_width=4, color=INK)
            loop = CurvedArrow(gru.get_top() + RIGHT * 0.7, gru.get_top() + LEFT * 0.7, angle=2.2, color=GREEN, stroke_width=4)
            self.net = place(VGroup(row, wires, a1, a2, loop))
            self.play(FadeOut(self.map), run_time=0.35)
            self.play(FadeIn(toks, lag_ratio=0.15, shift=RIGHT * 0.2), run_time=0.7)
            self.play(Create(wires, lag_ratio=0.1), FadeIn(att), run_time=0.7)
            self.play(GrowArrow(a1), FadeIn(gru), Create(loop), run_time=0.7)
            self.play(GrowArrow(a2), FadeIn(out, lag_ratio=0.02), run_time=0.6)
            self.play(strip[9].animate.set_fill(YELLOW, 1.0).stretch_to_fit_width(0.8), run_time=0.4)
        elif i == 3:
            rng = np.random.default_rng(7)
            pts = rng.uniform([-2.9, -1.7], [2.9, 1.7], size=(170, 2))
            now = np.array([0.55, -0.35])
            order = np.argsort(np.linalg.norm(pts - now, axis=1))
            dots = VGroup(*[Dot([p[0], p[1], 0], radius=0.055, color=INK).set_opacity(0.5) for p in pts])
            frame = RoundedRectangle(corner_radius=0.15, width=6.5, height=4.1, stroke_color=PURPLE, stroke_width=3,
                                     fill_color=PANEL, fill_opacity=0.8)
            star = Dot([now[0], now[1], 0], radius=0.15, color=YELLOW).set_stroke(INK, 2).set_z_index(5)
            near = [int(k) for k in order[:9]]
            links = VGroup(*[Line(star.get_center(), dots[k].get_center(), stroke_color=PURPLE, stroke_width=3) for k in near])
            cloud = VGroup(frame, dots, links, star)
            cap = VGroup(label("1,844 stored game states", 28, INK, "BOLD"),
                         label("= 50% of all its weights", 24, PURPLE)).arrange(DOWN, buff=0.12)
            leftcol = VGroup(cloud, cap).arrange(DOWN, buff=0.3)
            head = label("then these can overrule it", 24, SOFT)
            vetos = VGroup(chip("second-opinion net", RED, w=3.9, h=0.8, size=24),
                           chip("opening-move net", RED, w=3.9, h=0.8, size=24),
                           chip("dodge-check net", RED, w=3.9, h=0.8, size=24)).arrange(DOWN, buff=0.3)
            rightcol = VGroup(head, vetos).arrange(DOWN, buff=0.35)
            arrow = Arrow(LEFT * 0.6, RIGHT * 0.6, buff=0, stroke_width=5, color=INK)
            place(VGroup(leftcol, arrow, rightcol).arrange(RIGHT, buff=0.6))
            self.play(FadeOut(self.net), run_time=0.35)
            self.play(FadeIn(frame), FadeIn(dots, lag_ratio=0.01), FadeIn(cap[0]), run_time=0.9)
            self.play(FadeIn(star, scale=2.5), run_time=0.3)
            self.play(Create(links, lag_ratio=0.1), *[dots[k].animate.set_color(PURPLE).set_opacity(1).scale(1.5) for k in near],
                      FadeIn(cap[1]), run_time=0.9)
            self.until_end(2.3)
            self.play(GrowArrow(arrow), FadeIn(head), run_time=0.4)
            self.play(LaggedStart(*[FadeIn(v, shift=LEFT * 0.25) for v in vetos], lag_ratio=0.35), run_time=1.1)
