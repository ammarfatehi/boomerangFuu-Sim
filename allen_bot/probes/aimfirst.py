"""D145 again on today's code: does a bot lose because a dash leaves along the stick of the tick BEFORE? "+aim" = the same bot, but it points first and dashes one tick later. Real harness, pairs on the same seeds, both seats, six maps. aimfirst.py ROUNDS PROCS"""
import json, os, sys, tempfile, time
from multiprocessing import get_context
import numpy as np
from allen_bot import field_eval as F
from allen_bot.quickexam import as_npz
FIELD = os.path.expanduser("~/bfu-field")


class First:
    def __init__(self, b, on): self.b, self.on, self.n, self.d = b, on, 0, 0; self.reset_mine()
    def reset_mine(self): self.last, self.pend, self.was = np.zeros(2), None, False
    def __getattr__(self, k): return getattr(self.__dict__["b"], k)
    def reset(self, *a, **k): self.reset_mine(); return self.b.reset(*a, **k)
    def act(self, *x, **k):
        a = np.array(self.b.act(*x, **k), np.float32); s = a[:2].copy(); L = np.linalg.norm
        if self.pend is not None: a = np.array([*self.pend, 0, 1, 0], np.float32); self.pend = None; self.was = True
        else:
            new = a[3] > .5 and not self.was; self.was = a[3] > .5
            if new:
                self.d += 1; off = L(s) > .1 and (L(self.last) < .1 or float(s @ self.last) / (L(s) * L(self.last)) < .97)
                self.n += off
                if off and self.on: self.pend = s; a[3] = 0; self.was = False
        self.last = a[:2].copy(); return a


def make(spec, seed):
    on = spec.endswith("+aim"); s = spec.removesuffix("+aim")
    if s in ("ammar", "chiraag", "ian"):
        j = json.load(open(f"{FIELD}/{s}/bot.json")); s = f"{FIELD}/{s}|{FIELD}/{s}/{j['spec']}"
    return First(F._make(s, seed, False), on)


C = {}
def play(a):
    from tournament.backends import SimBackend
    me, op, k = a; seed = 9700000 + k // 2 * 7; ar = F.EVENT_DUEL_MAPS[(k // 2) % 6]
    if ar not in C: C[ar] = SimBackend(record_replays=False)
    for w in (("me", me), ("op", op)):
        if w not in C: C[w] = make(w[1], 5 + (w[0] == "op") * 100)
    A, B = C[("me", me)], C[("op", op)]; A.b.seed = seed; B.b.seed = seed + 1; A.n = A.d = 0
    r = C[ar].play_round([A, B] if k % 2 == 0 else [B, A], ar, seed)
    return me, op, float(r.winner_seat == k % 2) + .5 * (r.winner_seat is None), A.d, A.n


if __name__ == "__main__":
    R, P = int(sys.argv[1]), int(sys.argv[2]); net = as_npz(os.path.expanduser("~/.bfu/league/PC_s55.pt"), tempfile.mkdtemp()); T = os.path.expanduser("~/src/bfu-train/"); old = {n: as_npz(T + f, tempfile.mkdtemp()) for n, f in (("d73", "ckpt/d73.pt"), ("ns_s2", "runs/xs/ns_s2/final.pt"))}
    pairs = [("juker", o) for o in ("ammar", "chiraag", "ian", net)] + [(m, net) for m in ("mick", *old.values(), "ammar", "chiraag", "ian")]
    jobs = [(m + x, o, k) for m, o in pairs for x in ("", "+aim") for k in range(R)]; t0 = time.time(); S = {}
    with get_context("spawn").Pool(P) as p:
        for i, (m, o, w, d, n) in enumerate(p.imap_unordered(play, jobs, chunksize=6)):
            S.setdefault((m, o), []).append((w, d, n))
            if i in (30, 300): print(f"{i} rounds in {time.time() - t0:.0f} s of {len(jobs)}", flush=True)
    for m, o in pairs:
        a, b = np.array(S[(m, o)]), np.array(S[(m + "+aim", o)]); se = 100 * np.sqrt(a[:, 0].var() / R + b[:, 0].var() / R)
        print(f"{next((n for n, f in old.items() if f == m), m):8s} against {'PC_s55' if o.endswith('npz') else o:8s}: {100 * a[:, 0].mean():.0f} -> {100 * b[:, 0].mean():.0f} (+-{1.96 * se:.0f});  {a[:, 1].mean():.1f} dashes a round, {100 * a[:, 2].sum() / max(a[:, 1].sum(), 1):.0f}% pressed with a new direction", flush=True)
