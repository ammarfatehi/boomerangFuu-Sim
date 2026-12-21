"""Example explainer: Allen's D73 (PPO, per-entity encoders + map CNN + MLP trunk). Target <= 30 s."""
from kit import *  # noqa: F403


class Explainer(BeatScene):  # noqa: F405
    BROLL = True  # transparent, over blurred gameplay
    BEATS = [
        "Allen's D73 is a neural network. It sees two hundred seventy-seven numbers per tick.",
        "You, the opponents, the boomerangs, and the map each get their own encoder.",
        "Three layers of five hundred twelve neurons then pick a direction, and whether to throw, dash, or slash.",
        "One point eight million parameters, trained against older copies of itself. It mostly slashes.",
    ]

    def play_beat(self, i):
        if i == 0:
            self.title = title_card("Allen  ·  D73", BLUE)
            # proportions only (the raw 277 are re-featurised per entity); labels without counts
            self.obs = obs_vector([("me", 60, BLUE), ("opponents", 110, RED), ("boomerangs", 70, YELLOW),
                                   ("map", 37, TEAL)], cells=32, height=5.0)
            for nm in self.obs[1]:
                nm.remove(nm[1])
            n = label("277 numbers / tick", 30, INK).next_to(self.obs[0], RIGHT, buff=0.6)
            place(VGroup(self.obs, n))
            self.play(Write(self.title), FadeIn(self.obs[0], lag_ratio=0.04), run_time=1.4)
            self.play(FadeIn(self.obs[1]), Write(n), run_time=0.9)
            self.n = n
        elif i == 1:
            enc = VGroup(box("me  113 → 256", 3.4, color=BLUE), box("opponents ×5  → pool", 3.4, color=RED),
                         box("boomerangs ×4  → pool", 3.4, color=YELLOW), box("map grid  → 2 CNNs", 3.4, color=TEAL)
                         ).arrange(DOWN, buff=0.32)
            obs = self.obs.copy()
            layout = VGroup(obs, enc).arrange(RIGHT, buff=1.6)
            place(layout)
            arrows = VGroup(*[Arrow(obs[0].get_right(), e.get_left(), buff=0.12, stroke_width=3, color=c,
                                    max_tip_length_to_length_ratio=0.06)
                              for e, c in zip(enc, (BLUE, RED, YELLOW, TEAL))])
            self.play(FadeOut(self.n), Transform(self.obs, obs), run_time=0.7)
            self.play(*[GrowArrow(a) for a in arrows], FadeIn(enc, shift=RIGHT * 0.2, lag_ratio=0.1), run_time=1.2)
            self.front = VGroup(self.obs, arrows, enc)
        elif i == 2:
            net = mlp([1605, 512, 512, 512], shown=6, height=3.6, gap=1.3, labels=["1,605", "512", "512", "512"])
            h = heads(["walk: 17 dirs", "throw", "dash", "slash"], [BLUE, YELLOW, PURPLE, RED], [0.35, 0.1, 0.3, 0.95])
            row = place(VGroup(net, h).arrange(RIGHT, buff=0.7))
            self.play(FadeOut(self.front, shift=LEFT), run_time=0.6)
            self.play(Create(net[0], lag_ratio=0.002), FadeIn(net[1]), FadeIn(net[2]), run_time=1.2)
            self.play(pulse(net), FadeIn(h, shift=RIGHT * 0.2, lag_ratio=0.15), run_time=1.4)
            self.row = row
        elif i == 3:
            c = param_counter(1_787_668, 84)
            slash = label("…mostly to slash.", 40, RED, "BOLD")
            grp = place(VGroup(c, slash).arrange(DOWN, buff=0.6))
            self.play(FadeOut(self.row), FadeIn(c), run_time=0.6)
            self.play(count_up(c, 1.8))
            self.until_end(1.6)  # the punchline lands with "It mostly slashes."
            self.play(Write(slash), run_time=0.8)
            self.end = grp
