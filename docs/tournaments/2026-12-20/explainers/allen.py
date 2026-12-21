"""Allen: allen-bot (MickBot). Scripted, zero parameters. Decoded in replays/recap/party/analysis.md:
a first-match-wins rule list; quadratic boomerang prediction 36 ticks ahead + last-instant parry;
enemy cooldown timers started from the visible slash flag; and throwing is switched off (throw=False)."""
from kit import *  # noqa: F403
from manim import Arc, ArcBetweenPoints, LaggedStart, MoveAlongPath

MONO = "Consolas"


def swing(center, r, toward, color=INK):
    d = toward - center
    ang = float(np.arctan2(d[1], d[0]))
    return Arc(radius=r, start_angle=ang - 0.9, angle=1.8, arc_center=center, color=color, stroke_width=7)


class Explainer(BeatScene):  # noqa: F405
    BROLL = False
    BEATS = [
        "Allen's bot has zero parameters. It's a to-do list: parry, counter, kill, slam, walk.",
        "It predicts each boomerang's curve, and slashes it away at the last instant.",
        "It times your slash cooldown from the animation, and strikes while you recover.",
        "And it never throws. In a game called Boomerang Fu.",
    ]

    def play_beat(self, i):
        if i == 0:
            self.title = title_card("Allen  ·  allen-bot", YELLOW)
            self.stack = decision_stack([("PARRY", "a boomerang lands in 0.13 s: slash it away"),
                                         ("COUNTER", "they dash or swing: dodge it, or swing back"),
                                         ("KILL", "enemy in sure reach: slash where they will be"),
                                         ("SLAM", "their dash is spent: dash in, stun, slash"),
                                         ("WALK", "shortest path to the enemy, off the edges")])
            cap = label("0 parameters  ·  60 times a second  ·  first match wins", 26, GREY)
            self.g = place(VGroup(self.stack, cap).arrange(DOWN, buff=0.4))
            self.play(Write(self.title), FadeIn(cap), run_time=0.9)
            self.play(FadeIn(self.stack, shift=DOWN * 0.2, lag_ratio=0.12), run_time=1.0)
            self.until_end(2.9)
            for k in range(5):
                self.play(Indicate(self.stack[k][0], color=YELLOW, scale_factor=1.02),
                          Indicate(self.stack[k][2], color=YELLOW, scale_factor=1.08), run_time=0.5)
        elif i == 1:
            self.ar = arena(9.4, 4.3)
            self.rule = label("1  PARRY", 32, YELLOW, "BOLD")
            self.cap = label("position + velocity·t + ½·acceleration·t²   ·   36 ticks (0.6 s) ahead", 24, GREY)
            place(VGroup(self.rule, self.ar, self.cap).arrange(DOWN, buff=0.28))
            c = self.ar.get_center()
            self.me = entity(YELLOW, facing=np.array([1.0, 0.3, 0])).move_to(c + LEFT * 2.6 + DOWN * 0.5)
            start = c + RIGHT * 4.0 + UP * 1.6
            hit = self.me.get_center() + RIGHT * 0.62 + UP * 0.2
            curve = ArcBetweenPoints(start, hit, angle=1.1)
            ghosts = VGroup(*[Dot(curve.point_from_proportion(k / 14), radius=0.055, color=RED).set_opacity(0.3 + 0.04 * k)
                              for k in range(1, 15)])
            disc = Circle(radius=0.15, color=RED, fill_opacity=1, stroke_color=INK, stroke_width=2).move_to(start)
            ring = Circle(radius=0.68, color=YELLOW, stroke_width=2).set_stroke(opacity=0.5).move_to(self.me)
            self.play(FadeOut(self.g), run_time=0.35)
            self.play(FadeIn(self.ar), FadeIn(self.rule), FadeIn(self.me), FadeIn(disc, scale=2), run_time=0.6)
            self.play(FadeIn(ghosts, lag_ratio=0.25), FadeIn(self.cap), FadeIn(ring), run_time=1.1)
            self.until_end(2.0)
            self.play(MoveAlongPath(disc, curve), run_time=0.9, rate_func=rate_functions.linear)
            arc = swing(self.me.get_center(), 0.72, disc.get_center())
            self.play(Create(arc), run_time=0.15)
            self.play(disc.animate.move_to(c + RIGHT * 3.9 + DOWN * 1.7), FadeOut(arc), FadeOut(ghosts), FadeOut(ring), run_time=0.6)
            self.disc = disc
        elif i == 2:
            c = self.ar.get_center()
            rule = label("3  KILL", 32, YELLOW, "BOLD").move_to(self.rule)
            cap = label("sees your swing start  ·  starts a 0.66 s timer  ·  strikes before it runs out", 24, GREY).move_to(self.cap)
            foe = entity(RED, facing=np.array([-1.0, 0, 0])).move_to(c + RIGHT * 1.5)
            track = Rectangle(width=2.2, height=0.2, stroke_color=GREY, stroke_width=2, fill_opacity=0)
            fill = Rectangle(width=2.2, height=0.2, stroke_width=0, fill_color=RED, fill_opacity=0.9)
            tag = label("slash cooldown", 20, GREY)
            bar = VGroup(tag, VGroup(track, fill)).arrange(DOWN, buff=0.1).next_to(foe, UP, buff=0.35)
            self.play(FadeOut(self.disc), FadeOut(self.cap), Transform(self.rule, rule), FadeIn(foe),
                      self.me.animate.move_to(c + LEFT * 1.5), run_time=0.6)
            miss = swing(foe.get_center(), 0.75, self.me.get_center(), RED)
            self.play(Create(miss), run_time=0.2)
            self.play(FadeOut(miss), FadeIn(bar), FadeIn(cap), run_time=0.4)
            self.cap = cap
            left = max(1.6, self._beat_dur - (self.renderer.time - self._beat_t0) - 0.9)
            edge = fill.get_left()
            self.play(fill.animate.stretch_to_fit_width(0.9).move_to(edge, aligned_edge=LEFT), run_time=left * 0.45,
                      rate_func=rate_functions.linear)
            edge = fill.get_left()
            self.play(fill.animate.stretch_to_fit_width(0.45).move_to(edge, aligned_edge=LEFT),
                      self.me.animate.move_to(c + RIGHT * 0.45), run_time=left * 0.3, rate_func=rate_functions.linear)
            hitarc = swing(self.me.get_center(), 0.75, foe.get_center())
            self.play(Create(hitarc), run_time=0.15)
            self.play(foe.animate.set_opacity(0.15), FadeOut(hitarc), run_time=0.45)
            self.kill = VGroup(foe, bar)
        elif i == 3:
            row = decision_stack([("THROW", "only if it surely lands")], color=GREY)
            row[0][1].set_opacity(0)  # no rank: it never gets a turn
            row[0][3].set_color(INK)
            strike = Line(row.get_left() + LEFT * 0.25, row.get_right() + RIGHT * 0.25, color=RED, stroke_width=4)
            src = Text("throw: bool = False", font=MONO, font_size=34, color=RED)
            stat = VGroup(label("0", 96, YELLOW, "BOLD"), label("throws in 144 rounds", 34, INK)).arrange(RIGHT, buff=0.35,
                                                                                                    aligned_edge=DOWN)
            place(VGroup(VGroup(row, strike), src, stat).arrange(DOWN, buff=0.6))
            self.play(FadeOut(VGroup(self.ar, self.rule, self.cap, self.me, self.kill)), run_time=0.35)
            self.play(FadeIn(row, shift=DOWN * 0.2), run_time=0.4)
            self.play(Create(strike), FadeIn(src, shift=UP * 0.15), run_time=0.5)
            self.until_end(2.0)
            self.play(FadeIn(stat, scale=1.25), run_time=0.5)
