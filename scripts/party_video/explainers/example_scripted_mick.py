"""Example explainer: Mickbot (no ML; a priority list of hand-written rules). Target <= 30 s."""
from kit import *  # noqa: F403
from manim import Arc


def swing(center, r, toward=None):
    ang = 0.0
    if toward is not None:
        d = toward - center
        ang = float(np.arctan2(d[1], d[0]))
    return Arc(radius=r, start_angle=ang - 0.9, angle=1.8, arc_center=center, color=INK, stroke_width=6)


class Explainer(BeatScene):  # noqa: F405
    BEATS = [
        "Mickbot has no neural network. Zero parameters. It's a to-do list.",
        "Five rules, top to bottom. The first one that applies wins, sixty times a second.",
        "Rule one: a boomerang is coming? Slash it away.",
        "Rule two: slash where the enemy will be, not where it is.",
        "Otherwise, walk around the walls toward the nearest enemy. Seven hundred thirty-six lines of grudges.",
    ]

    def play_beat(self, i):
        if i == 0:
            self.title = title_card("Mick  ·  Mickbot", YELLOW)
            c = place(param_counter(0, 110, YELLOW))
            c[0].set_value(0)
            self.play(Write(self.title), FadeIn(c, scale=1.3), run_time=1.0)
            self.c = c
        elif i == 1:
            self.stack = place(decision_stack([("PARRY", "a boomerang is about to hit me"),
                                               ("KILL", "enemy in reach after the wind-up"),
                                               ("DASH-KILL", "dash + slash is a sure kill"),
                                               ("THROW", "only if it surely lands"),
                                               ("MOVE", "path to the nearest enemy")]))
            self.play(FadeOut(self.c), run_time=0.35)
            self.play(FadeIn(self.stack, shift=DOWN * 0.2, lag_ratio=0.12), run_time=1.0)
            for k in range(5):
                self.play(Indicate(self.stack[k][0], color=YELLOW, scale_factor=1.02), run_time=0.3)
        elif i == 2:
            self.ar = arena(8.0, 4.6)
            self.rule = label("1  PARRY", 30, YELLOW, "BOLD")
            place(VGroup(self.rule, self.ar).arrange(DOWN, buff=0.3))
            c = self.ar.get_center()
            self.me = entity(YELLOW, facing=np.array([1.0, 0, 0])).move_to(c + LEFT * 1.2)
            disc = Circle(radius=0.13, color=RED, fill_opacity=1).move_to(c + RIGHT * 3.4 + UP * 1.6)
            self.play(FadeOut(self.stack), FadeIn(self.ar), FadeIn(self.rule), FadeIn(self.me), FadeIn(disc), run_time=0.6)
            self.play(disc.animate.move_to(self.me.get_center() + RIGHT * 0.6 + UP * 0.25), run_time=0.8,
                      rate_func=rate_functions.linear)
            arc = swing(self.me.get_center(), 0.65, disc.get_center())
            self.play(Create(arc), run_time=0.2)
            self.play(disc.animate.move_to(c + RIGHT * 3.6 + DOWN * 1.9), FadeOut(arc), run_time=0.6)
            self.disc = disc
        elif i == 3:
            c = self.ar.get_center()
            rule = label("2  KILL", 30, YELLOW, "BOLD").move_to(self.rule)
            foe = entity(RED).move_to(c + RIGHT * 2.4 + DOWN * 1.2)
            ghost = entity(RED).set_opacity(0.35).move_to(c + RIGHT * 0.5 + DOWN * 0.6)
            path = Arrow(foe.get_center(), ghost.get_center(), buff=0.25, color=RED, stroke_width=3)
            self.play(FadeOut(self.disc), Transform(self.rule, rule), FadeIn(foe), run_time=0.5)
            self.play(GrowArrow(path), FadeIn(ghost), run_time=0.6)
            arc = swing(self.me.get_center() + (ghost.get_center() - self.me.get_center()) * 0.4, 0.7, ghost.get_center())
            self.play(self.me.animate.shift((ghost.get_center() - self.me.get_center()) * 0.4), Create(arc), run_time=0.4)
            self.play(foe.animate.move_to(ghost).set_opacity(0.15), FadeOut(arc), run_time=0.5)
            self.kill = VGroup(foe, ghost, path)
        elif i == 4:
            c = self.ar.get_center()
            rule = label("5  MOVE", 30, YELLOW, "BOLD").move_to(self.rule)
            wall = Line(c + UP * 1.6, c + DOWN * 0.8, color=PURPLE, stroke_width=8)
            foe = entity(RED).move_to(c + RIGHT * 3.0)
            self.play(FadeOut(self.kill), Transform(self.rule, rule), self.me.animate.move_to(c + LEFT * 3.0),
                      Create(wall), FadeIn(foe), run_time=0.7)
            pts = [self.me.get_center(), c + LEFT * 0.6 + DOWN * 1.5, c + RIGHT * 0.6 + DOWN * 1.5, c + RIGHT * 1.4]
            route = VGroup(*[Line(a, b, color=TEAL, stroke_width=3) for a, b in zip(pts[:-1], pts[1:])])
            self.play(Create(route), run_time=0.6)
            for p in pts[1:]:
                self.play(self.me.animate.move_to(p), run_time=0.35, rate_func=rate_functions.linear)
            loc = label("736 lines", 46, YELLOW, "BOLD").next_to(self.ar, DOWN, buff=0.25)
            if loc.get_bottom()[1] < -3.85:
                loc.move_to(self.ar.get_center())
            self.play(Write(loc), run_time=0.6)
