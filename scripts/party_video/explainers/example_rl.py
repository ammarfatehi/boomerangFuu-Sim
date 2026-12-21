"""Example explainer for a made-up RL bot ("Sam · SamNet": a plain PPO MLP on obs v1). Target <= 30 s.
Copy this shape; replace every fact with the real bot's (read its code and stats.json)."""
from kit import *  # noqa: F403


class Explainer(BeatScene):  # noqa: F405
    BROLL = True  # transparent, over blurred gameplay
    BEATS = [
        "Sam's bot is a neural network. Every tick it reads one hundred seventy-nine numbers.",
        "Its own position, the enemies, the boomerangs in flight, and the shrinking zone.",
        "Two layers of two hundred fifty-six neurons turn that into a stick direction and three buttons.",
        "Ninety-eight thousand parameters, trained by trial and error. Mostly error.",
    ]

    def play_beat(self, i):
        if i == 0:
            self.title = title_card("Sam  ·  SamNet", BLUE)
            self.obs = obs_vector([("me", 20, BLUE), ("enemies", 90, RED), ("boomerangs", 60, YELLOW), ("zone", 9, TEAL)],
                                  cells=30, height=5.0)
            for nm in self.obs[1]:
                nm.remove(nm[1])
            n = label("179 numbers / tick", 30, INK).next_to(self.obs[0], RIGHT, buff=0.6)
            place(VGroup(self.obs, n))
            self.play(Write(self.title), FadeIn(self.obs[0], lag_ratio=0.04), run_time=1.4)
            self.play(FadeIn(self.obs[1]), Write(n), run_time=0.9)
            self.n = n
        elif i == 1:
            for k in range(4):
                self.play(Indicate(self.obs[1][k], scale_factor=1.15), run_time=0.45)
        elif i == 2:
            net = mlp([179, 256, 256, 5], shown=6, height=3.6, gap=1.5, labels=["179", "256", "256", "5"])
            h = heads(["stick x", "stick y", "throw", "dash", "slash"], values=[0.6, 0.3, 0.2, 0.5, 0.8])
            row = place(VGroup(net, h).arrange(RIGHT, buff=0.7))
            self.play(FadeOut(VGroup(self.obs, self.n), shift=LEFT), run_time=0.6)
            self.play(Create(net[0], lag_ratio=0.002), FadeIn(net[1]), FadeIn(net[2]), run_time=1.2)
            self.play(pulse(net), FadeIn(h, shift=RIGHT * 0.2, lag_ratio=0.15), run_time=1.4)
            self.row = row
        elif i == 3:
            c = param_counter(98_309, 84)
            joke = label("mostly error.", 40, RED, "BOLD")
            place(VGroup(c, joke).arrange(DOWN, buff=0.6))
            self.play(FadeOut(self.row), FadeIn(c), run_time=0.6)
            self.play(count_up(c, 1.6))
            self.until_end(1.2)
            self.play(Write(joke), run_time=0.7)
