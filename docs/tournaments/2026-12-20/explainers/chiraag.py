"""Chiraag: "Chiraag". Decoded in replays/recap/party/analysis.md:
a small gated recurrent net (277 -> 128, two layers, 134,656 parameters) that only scores 7 skills; a legality mask
and hand-written controllers do the rest; separate duel / free-for-all weights chosen on the first tick by counting
enemies; "close" and "rush" walk a bitboard flood-fill path built the same way as Ian's."""
from collections import deque

from kit import *  # noqa: F403
from manim import AnimationGroup, LaggedStart, VMobject

MONO = "Consolas"
PANEL = "#141a24"
SKILLS = ["close", "evade", "rush", "dodge", "slash", "throw", "recall"]


def code(s, size=22, color=INK):
    return Text(s, font=MONO, font_size=size, color=color)


def block(lines, color, w=2.6, h=1.3, sizes=(26, 19)):
    r = RoundedRectangle(corner_radius=0.14, width=w, height=h, stroke_color=color, stroke_width=3,
                         fill_color=color, fill_opacity=0.10)
    t = VGroup(*[label(s, sizes[min(k, 1)], INK if k == 0 else GREY, "BOLD" if k == 0 else "NORMAL")
                 for k, s in enumerate(lines)]).arrange(DOWN, buff=0.12).move_to(r)
    return VGroup(r, t)


def skill_chips(lit=None, w=2.0):
    g = VGroup()
    for k, s in enumerate(SKILLS):
        on = lit is None or k == lit
        r = RoundedRectangle(corner_radius=0.1, width=w, height=0.5, stroke_color=PURPLE, stroke_width=2.5,
                             fill_color=PURPLE, fill_opacity=0.14 if on else 0.05)
        g.add(VGroup(r, label(s, 22, INK if on else GREY).move_to(r)))
    return g.arrange(DOWN, buff=0.14)


MAP = ["..............",
       "....#.........",
       "....#....##...",
       ".M..#....##.E.",
       "....#.........",
       "....###.......",
       ".............."]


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
        cur = min(((y + dy, x + dx) for dy, dx in ((0, 1), (-1, 0), (1, 0), (0, -1)) if (y + dy, x + dx) in dist),
                  key=lambda p: dist[p])
        path.append(cur)
    return pos, dist, path


class Explainer(BeatScene):  # noqa: F405
    BROLL = False
    BEATS = [
        "Chiraag's network never touches the controller. It picks one of seven skills.",
        "Hand-written code does the aiming, dodging and walking.",
        "Two small brains: one for duels, one for free-for-alls. It counts enemies and picks.",
        "Its pathfinder floods the whole map as one giant integer. Nerd.",
    ]

    def play_beat(self, i):
        if i == 0:
            self.title = title_card("Chiraag  ·  Chiraag", PURPLE)
            obs = obs_vector([("me", 15, BLUE), ("enemies", 80, RED), ("boomerangs", 144, YELLOW), ("rays, zone", 38, TEAL)],
                             cells=28, height=4.4)
            for nm in obs[1]:
                nm.remove(nm[1])
            net = mlp([277, 128, 128, 7], shown=6, height=3.6, gap=1.45, color=PURPLE,
                      labels=["277", "128 gated", "128 gated", "7"])
            chips = skill_chips()
            row = VGroup(obs, net, chips).arrange(RIGHT, buff=0.7)
            cap = label("134,656 parameters  ·  the output is a choice, not a button", 26, GREY)
            self.g = place(VGroup(row, cap).arrange(DOWN, buff=0.4))
            self.chips = chips
            self.play(Write(self.title), FadeIn(obs, lag_ratio=0.03), run_time=1.1)
            self.play(Create(net[0], lag_ratio=0.002), FadeIn(net[1]), FadeIn(net[2]), FadeIn(cap), run_time=1.0)
            self.until_end(2.3)
            self.play(pulse(net, YELLOW, 0.9), FadeIn(chips, lag_ratio=0.1, shift=RIGHT * 0.2), run_time=1.0)
            self.play(chips[5][0].animate.set_fill(YELLOW, 0.55).set_stroke(YELLOW), run_time=0.4)
        elif i == 1:
            chips = skill_chips(w=2.0)
            ctrl = VGroup(block(["walk", "follow the path around the walls"], BLUE, w=5.4, h=1.15),
                          block(["dodge", "score 16 directions, take the safest"], TEAL, w=5.4, h=1.15),
                          block(["aim", "lead the target, refined 3 times"], YELLOW, w=5.4, h=1.15)).arrange(DOWN, buff=0.35)
            pad = block(["controller", "stick + 3 buttons"], GREEN, w=2.9, h=1.3)
            row = VGroup(chips, ctrl, pad).arrange(RIGHT, buff=1.3)
            src = [0, 1, 5]
            wires = VGroup(*[Line(chips[s].get_right(), c.get_left(), stroke_color=col, stroke_width=4)
                             for s, c, col in zip(src, ctrl, (BLUE, TEAL, YELLOW))])
            outs = VGroup(*[Line(c.get_right(), pad.get_left(), stroke_color=GREY, stroke_width=3) for c in ctrl])
            head = label("hand-written controllers", 24, GREY).next_to(ctrl, UP, buff=0.25)
            self.ctl = place(VGroup(row, wires, outs, head))
            self.play(FadeOut(self.g), run_time=0.35)
            self.play(FadeIn(chips, lag_ratio=0.05), FadeIn(head), run_time=0.6)
            for k in (2, 1, 0):  # narration order: aiming, dodging, walking
                self.play(Create(wires[k]), FadeIn(ctrl[k], shift=RIGHT * 0.2), run_time=0.7)
            self.play(Create(outs), FadeIn(pad), run_time=0.5)
        elif i == 2:
            def scene(n, name, color):
                ar = arena(3.6, 2.3)
                c = ar.get_center()
                me = entity(PURPLE, r=0.17).move_to(c + LEFT * 1.1)
                spots = [RIGHT * 1.1, RIGHT * 0.5 + UP * 0.7, RIGHT * 0.4 + DOWN * 0.7][:n]
                foes = VGroup(*[entity(RED, r=0.17).move_to(c + s) for s in spots])
                card = RoundedRectangle(corner_radius=0.14, width=3.6, height=1.25, stroke_color=color, stroke_width=3,
                                        fill_color=color, fill_opacity=0.10)
                txt = VGroup(Text(name, font=MONO, font_size=22, color=INK), label("134,656 parameters", 20, GREY)
                             ).arrange(DOWN, buff=0.14).move_to(card)
                tag = label(f"{n} enem{'y' if n == 1 else 'ies'}", 24, color, "BOLD")
                col = VGroup(tag, VGroup(ar, me, foes), VGroup(card, txt)).arrange(DOWN, buff=0.3)
                return col
            duel = scene(1, "weights.npz", BLUE)
            ffa = scene(3, "free_for_all.npz", YELLOW)
            self.two = place(VGroup(duel, ffa).arrange(RIGHT, buff=1.6))
            self.play(FadeOut(self.ctl), run_time=0.35)
            self.play(FadeIn(duel, shift=UP * 0.2), run_time=0.7)
            self.until(2.0)
            self.play(FadeIn(ffa, shift=UP * 0.2), run_time=0.7)
            self.until_end(1.9)
            self.play(LaggedStart(*[Indicate(f, color=YELLOW, scale_factor=1.5) for f in ffa[1][2]], lag_ratio=0.3), run_time=0.9)
            self.play(Indicate(ffa[2], color=YELLOW, scale_factor=1.06), run_time=0.6)
        elif i == 3:
            pos, dist, path = flood(MAP)
            H, W, s = len(MAP), len(MAP[0]), 0.4
            cells, grid = {}, VGroup()
            for y in range(H):
                for x in range(W):
                    wall = MAP[y][x] == "#"
                    c = Square(s * 0.94, stroke_width=0, fill_color=PURPLE if wall else "#1b2230", fill_opacity=1
                               ).move_to([x * s, -y * s, 0])
                    cells[(y, x)] = c
                    grid.add(c)
            me = Dot(cells[pos["M"]].get_center(), radius=0.14, color=TEAL).set_stroke(INK, 2)
            foe = Dot(cells[pos["E"]].get_center(), radius=0.14, color=RED).set_stroke(INK, 2)
            route = VMobject(stroke_color=YELLOW, stroke_width=6).set_points_as_corners([cells[p].get_center() for p in path])
            for m in (route, me, foe):
                m.set_z_index(5)
            line = "int.from_bytes(np.packbits({}, bitorder='little').tobytes(), 'little')"
            rows = VGroup(VGroup(label("Chiraag", 24, PURPLE, "BOLD"), code(line.format("free"), 20)).arrange(RIGHT, buff=0.35),
                          ).arrange(DOWN, buff=0.28, aligned_edge=RIGHT)
            panel = RoundedRectangle(corner_radius=0.12, width=rows.width + 0.6, height=rows.height + 0.5, stroke_color=GREY,
                                     stroke_width=2, fill_color=PANEL, fill_opacity=1).move_to(rows)
            place(VGroup(VGroup(grid, route, me, foe), VGroup(panel, rows)).arrange(DOWN, buff=0.45))
            self.play(FadeOut(self.two), run_time=0.35)
            self.play(FadeIn(grid, lag_ratio=0.003), FadeIn(me), FadeIn(foe), run_time=0.6)
            stop = dist[pos["M"]]
            rings = [[cells[p] for p, d in dist.items() if d == k] for k in range(1, stop + 1)]
            self.play(LaggedStart(*[AnimationGroup(*[c.animate.set_fill(TEAL, 0.38 + 0.45 * (1 - k / stop)) for c in ring])
                                    for k, ring in enumerate(rings)], lag_ratio=0.5), run_time=1.3)
            self.play(Create(route), FadeIn(panel), FadeIn(rows[0]), run_time=0.5)

