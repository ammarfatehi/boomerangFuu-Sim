"""Example explainer for a made-up scripted bot ("Riley · Clockwork": three rules, no ML). Target <= 30 s.
Copy this shape; replace every fact with the real bot's (read its code and stats.json)."""
from kit import *  # noqa: F403
from manim import Arc


def swing(center, r, toward):
    d = toward - center
    ang = float(np.arctan2(d[1], d[0]))
    return Arc(radius=r, start_angle=ang - 0.9, angle=1.8, arc_center=center, color=INK, stroke_width=6)


class Explainer(BeatScene):  # noqa: F405
    BEATS = [
        "Clockwork has no neural network. Zero parameters. Three rules.",
        "Top to bottom, first match wins, sixty times a second.",
        "If an enemy is close, swing at it.",
        "Otherwise, walk straight at the nearest enemy. Walls are someone else's problem.",
    ]

    def play_beat(self, i):
        if i == 0:
            self.title = title_card("Riley  ·  Clockwork", YELLOW)
            c = place(param_counter(0, 110, YELLOW))
            c[0].set_value(0)
            self.play(Write(self.title), FadeIn(c, scale=1.3), run_time=1.0)
            self.c = c
        elif i == 1:
            self.stack = place(decision_stack([("SLASH", "an enemy is within reach"),
                                               ("THROW", "an enemy is in a straight line"),
                                               ("WALK", "toward the nearest enemy")]))
            self.play(FadeOut(self.c), run_time=0.35)
            self.play(FadeIn(self.stack, shift=DOWN * 0.2, lag_ratio=0.12), run_time=0.9)
            for k in range(3):
                self.play(Indicate(self.stack[k][0], color=YELLOW, scale_factor=1.02), run_time=0.3)
        elif i == 2:
            self.ar = arena(8.0, 4.6)
            self.rule = label("1  SLASH", 30, YELLOW, "BOLD")
            place(VGroup(self.rule, self.ar).arrange(DOWN, buff=0.3))
            c = self.ar.get_center()
            self.me = entity(YELLOW, facing=np.array([1.0, 0, 0])).move_to(c + LEFT * 1.0)
            foe = entity(RED).move_to(c + RIGHT * 0.4)
            self.play(FadeOut(self.stack), FadeIn(self.ar), FadeIn(self.rule), FadeIn(self.me), FadeIn(foe), run_time=0.6)
            arc = swing(self.me.get_center(), 0.7, foe.get_center())
            self.play(Create(arc), run_time=0.25)
            self.play(foe.animate.set_opacity(0.15), FadeOut(arc), run_time=0.5)
            self.foe = foe
        elif i == 3:
            c = self.ar.get_center()
            rule = label("3  WALK", 30, YELLOW, "BOLD").move_to(self.rule)
            wall = Line(c + UP * 1.4 + RIGHT * 0.6, c + DOWN * 1.4 + RIGHT * 0.6, color=PURPLE, stroke_width=8)
            foe = entity(RED).move_to(c + RIGHT * 2.6)
            self.play(FadeOut(self.foe), Transform(self.rule, rule), self.me.animate.move_to(c + LEFT * 2.6),
                      Create(wall), FadeIn(foe), run_time=0.7)
            self.play(self.me.animate.move_to(wall.get_center() + LEFT * 0.3), run_time=1.0, rate_func=rate_functions.linear)
            bonk = label("bonk", 34, RED, "BOLD").next_to(self.me, UP, buff=0.2)
            self.play(FadeIn(bonk, scale=1.4), run_time=0.3)
