"""Ammar: "Ammar". Decoded in replays/recap/party/analysis.md:
a 995,430-parameter recurrent actor (301 features -> 384 + residual -> GRU 320 -> 160 -> stick + one of 4 modes),
shipped as four weight files picked by arena_id (two are byte-identical), then three hand-written guards
(wall-unstick flood fill, reflex parry, water guard) that can overrule the network."""
from kit import *  # noqa: F403
from manim import AnimationGroup, CurvedArrow, LaggedStart

MONO = "Consolas"
PANEL = "#0b0e14"
SOFT = "#c3c9d4"  # secondary text that stays readable over b-roll


def block(lines, color, w=2.3, h=1.5, sizes=(26, 19)):
    r = RoundedRectangle(corner_radius=0.14, width=w, height=h, stroke_color=color, stroke_width=3,
                         fill_color=PANEL, fill_opacity=0.82)
    t = VGroup(*[label(s, sizes[min(k, 1)], INK if k == 0 else SOFT, "BOLD" if k == 0 else "NORMAL")
                 for k, s in enumerate(lines)]).arrange(DOWN, buff=0.12).move_to(r)
    return VGroup(r, t)


def file_card(name, tag, color=BLUE):
    r = RoundedRectangle(corner_radius=0.14, width=3.7, height=1.5, stroke_color=color, stroke_width=3,
                         fill_color=PANEL, fill_opacity=0.85)
    t = VGroup(Text(name, font=MONO, font_size=20, color=INK), label(tag, 20, SOFT)).arrange(DOWN, buff=0.18).move_to(r)
    return VGroup(r, t)


class Explainer(BeatScene):  # noqa: F405
    BROLL = True
    BEATS = [
        "Ammar's bot is a recurrent net with one million parameters. He shipped four copies.",
        "At round start it reads the map's name, and swaps in that map's brain.",
        "Then three hand-written guards overrule it: unstick, parry, and stay out of the water.",
        "Two of the four brains are the same file. I checked.",
    ]

    def play_beat(self, i):
        if i == 0:
            self.title = title_card("Ammar  ·  Ammar", GREEN)
            obs = block(["301 inputs", "277 seen + 24 derived"], BLUE, w=3.5)
            enc = block(["384", "+ residual"], TEAL, w=2.0)
            gru = block(["GRU", "320 memory cells"], GREEN, w=3.0)
            head = block(["160", "head"], TEAL, w=1.6)
            out = block(["stick + 1 button", "walk · charge · dash · slash"], YELLOW, w=4.3)
            row = VGroup(obs, enc, gru, head, out).arrange(RIGHT, buff=0.5)
            arrows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.05, stroke_width=4, color=INK,
                                    max_tip_length_to_length_ratio=0.45) for a, b in zip(row[:-1], row[1:])])
            loop = CurvedArrow(gru.get_top() + RIGHT * 0.6, gru.get_top() + LEFT * 0.6, angle=2.2, color=GREEN, stroke_width=4)
            c = param_counter(995_430, 60, GREEN)
            times = label("×  4 files", 44, INK, "BOLD")
            count = VGroup(c, times).arrange(RIGHT, buff=0.6)
            self.g = place(VGroup(VGroup(row, arrows, loop), count).arrange(DOWN, buff=0.7))
            times.set_opacity(0)
            self.play(Write(self.title), FadeIn(row, lag_ratio=0.15, shift=RIGHT * 0.2), run_time=1.3)
            self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.2), Create(loop), FadeIn(c), run_time=0.9)
            self.play(count_up(c, 1.3))
            self.until_end(1.5)
            self.play(times.animate.set_opacity(1), run_time=0.4)
        elif i == 1:
            maps = ["rooms", "maze", "enclosed", "square", "temple", "pinball"]
            tags = VGroup(*[VGroup(RoundedRectangle(corner_radius=0.1, width=2.2, height=0.52, stroke_color=SOFT, stroke_width=2,
                                                    fill_color=PANEL, fill_opacity=0.85), label(m, 22, INK)) for m in maps]
                          ).arrange(DOWN, buff=0.2)
            files = VGroup(file_card("weights_rooms.npz", "rooms brain", PURPLE),
                           file_card("weights_maze.npz", "maze brain", TEAL),
                           file_card("weights_enclosed.npz", "enclosed brain", YELLOW),
                           file_card("weights.npz", "everything else", BLUE)).arrange(DOWN, buff=0.22)
            files.scale_to_fit_height(tags.height * 1.25)
            head_l = label("arena_id", 24, SOFT)
            head_r = label("brain loaded", 24, SOFT)
            cols = VGroup(VGroup(head_l, tags).arrange(DOWN, buff=0.25), VGroup(head_r, files).arrange(DOWN, buff=0.25)
                          ).arrange(RIGHT, buff=3.2, aligned_edge=UP)
            which = [0, 1, 2, 3, 3, 3]
            cols_ = (PURPLE, TEAL, YELLOW, BLUE, BLUE, BLUE)
            wires = VGroup(*[Line(t.get_right(), files[w].get_left(), stroke_color=c, stroke_width=4)
                             for t, w, c in zip(tags, which, cols_)])
            self.maps = place(VGroup(cols, wires))
            self.play(FadeOut(self.g), run_time=0.35)
            self.play(FadeIn(cols[0], lag_ratio=0.1), FadeIn(cols[1], lag_ratio=0.1), run_time=0.9)
            self.play(LaggedStart(*[Create(w) for w in wires], lag_ratio=0.15), run_time=1.2)
            self.until_end(1.4)
            self.play(Indicate(tags[1], color=TEAL, scale_factor=1.12), Indicate(files[1], color=TEAL, scale_factor=1.08),
                      run_time=0.9)
        elif i == 2:
            net = block(["network", "wants an action"], GREEN, w=2.7, h=1.4)
            guards = VGroup(block(["1  unstick", "pushing a wall? follow a flood-fill path"], PURPLE, w=6.2, h=1.05),
                            block(["2  reflex parry", "boomerang 0.13 s away? aim, then slash it"], RED, w=6.2, h=1.05),
                            block(["3  water guard", "pit ahead? slide along the edge, dash out of a fall"], BLUE, w=6.2, h=1.05)
                            ).arrange(DOWN, buff=0.28)
            pad = block(["controller", "what actually happens"], YELLOW, w=2.9, h=1.4)
            row = VGroup(net, guards, pad).arrange(RIGHT, buff=0.75)
            a1 = Arrow(net.get_right(), guards.get_left(), buff=0.08, stroke_width=4, color=INK)
            a2 = Arrow(guards.get_right(), pad.get_left(), buff=0.08, stroke_width=4, color=INK)
            self.guards = place(VGroup(row, a1, a2))
            self.play(FadeOut(self.maps), run_time=0.35)
            self.play(FadeIn(net), GrowArrow(a1), run_time=0.6)
            self.until(1.9)
            for g in guards:
                self.play(FadeIn(g, shift=RIGHT * 0.25), run_time=0.75)
            self.play(GrowArrow(a2), FadeIn(pad), run_time=0.5)
        elif i == 3:
            cards = VGroup(file_card("weights.npz", "md5 d783882f…", RED),
                           file_card("weights_enclosed.npz", "md5 d783882f…", RED),
                           file_card("weights_maze.npz", "md5 a2630222…", SOFT),
                           file_card("weights_rooms.npz", "md5 4460107c…", SOFT)).arrange(RIGHT, buff=0.9)
            eq = label("=", 60, RED, "BOLD").move_to((cards[0].get_right() + cards[1].get_left()) / 2)
            cap = label("4 files  ·  16 MB  ·  3 different brains", 30, INK, "BOLD")
            place(VGroup(VGroup(cards, eq), cap).arrange(DOWN, buff=0.7))
            for c in cards[:2]:
                c[0].set_stroke(SOFT)
            self.play(FadeOut(self.guards), run_time=0.35)
            self.play(FadeIn(cards, lag_ratio=0.15, shift=UP * 0.2), run_time=0.8)
            self.play(cards[0][0].animate.set_stroke(RED, width=5), cards[1][0].animate.set_stroke(RED, width=5),
                      FadeIn(eq, scale=1.6), run_time=0.6)
            self.until_end(1.6)
            self.play(FadeIn(cap, shift=UP * 0.15), run_time=0.5)
