"""Sorts the kill clips of clipgroups.py with an autoencoder (AURORA, arXiv 2106.05648) and with PCA, and checks the groups against facts neither was told.
  python -m allen_bot.clipnet CLIPS.npz [GROUPS]          pass marks: side-session note autoencoder-groups.md, written before the first result"""
import sys

import numpy as np

from allen_bot.clipgroups import CH, TICKS

C = {k: i for i, k in enumerate(CH)}; Z = 10; KINDS = ("slash", "disc straight", "disc after a bounce", "disc called back", "other")


def facts(X):
    """What happened, by rule, from all 60 ticks a second. The nets never see these. -> kind (index in KINDS), throw just before a clash, victim stunned at the end, ticks from throw to kill"""
    n = len(X); f = lambda k: X[:, :, C[k]]; fly, back, st = f("medisc_fly") > .5, f("medisc_back") > .5, (f("me_stun") > .5, f("he_stun") > .5)
    q = np.stack([f("medisc_x"), f("medisc_y")], -1); v = np.diff(q, axis=1); ok = fly[:, 1:] & fly[:, :-1] & (np.hypot(v[..., 0], v[..., 1]) > .03); h = np.arctan2(v[..., 1], v[..., 0]); jump = np.zeros((n, X.shape[1]), bool); was = np.full(n, np.nan)
    for t in range(h.shape[1]):  # against the last tick it moved: on a wall it stands still for a tick
        turn = np.abs((h[:, t] - was + np.pi) % (2 * np.pi) - np.pi); jump[:, t] = ok[:, t] & (turn > .3) & ~back[:, t + 1]; was = np.where(ok[:, t], h[:, t], np.where(fly[:, t + 1], was, np.nan))
    sp = np.hypot(v[..., 0], v[..., 1]); jump[:, -1] |= fly[:, -1] & fly[:, -2] & (sp[:, -1] < .03) & (sp[:, -2] > .2) & ~back[:, -1]  # hit a wall right next to him in the last tick
    he = np.stack([f("he_x"), f("he_y")], -1); last = q[:, -1] + (q[:, -1] - q[:, -2]); d = np.minimum(np.hypot(*np.moveaxis(q[:, -1] - he[:, -1], -1, 0)), np.hypot(*np.moveaxis(last - he[:, -1], -1, 0)))
    start = np.array([np.flatnonzero(~r)[-1] + 1 if (~r).any() else 0 for r in fly]); by_disc = fly[:, -1] & fly[:, -2] & (d < 1.3); bounced = np.array([jump[i, start[i]:].any() for i in range(n)])
    kind = np.where(by_disc, np.where(back[:, -1], 3, np.where(bounced, 2, 1)), np.where((f("me_slash")[:, -4:] > .5).any(1), 0, 4))
    up = lambda s: s[:, 1:] & ~s[:, :-1]; a, b = up(st[0]), up(st[1]); clash = a & (b | np.pad(b, ((0, 0), (1, 0)))[:, :-1] | np.pad(b, ((0, 0), (0, 1)))[:, 1:]); trick = np.zeros(n, bool)
    for i, t in zip(*np.nonzero(clash)):
        if by_disc[i] and t >= TICKS - 45 and 0 <= t + 1 - start[i] <= 6 and st[1][i, -1]: trick[i] = True
    return kind, trick, st[1][:, -1], TICKS - start


def turned(X):
    """(n, 45, 24): every kill the same way round, 30 a second: the victim's last place is the middle, the killer's last place to the left, the killer comes from above. Positions, speeds, buttons."""
    he = X[:, -1, [C["he_x"], C["he_y"]]]; me = X[:, -1, [C["me_x"], C["me_y"]]]; u = he - me; u /= np.maximum(np.hypot(*u.T), 1e-6)[:, None]
    def spin(k):
        r = X[:, :, [C[k + "_x"], C[k + "_y"]]] - he[:, None]; return np.stack([(r * u[:, None]).sum(-1), r[..., 1] * u[:, None, 0] - r[..., 0] * u[:, None, 1]], -1)
    P = {k: spin(k) for k in ("me", "he", "medisc", "hedisc")}; s = np.sign(P["me"][..., 1].mean(1) + 1e-9)[:, None]; out = []
    for k in P: P[k][..., 1] *= s
    for k in ("me", "he"): out += [P[k], np.gradient(P[k], axis=1) * 10]
    for k in ("medisc", "hedisc"): g = X[:, :, C[k + "_fly"]] > .5; out += [(g * 1.0)[..., None], P[k] * g[..., None]]
    flags = X[:, :, [C[f"{w}_{k}"] for w in ("me", "he") for k in ("dash", "slash", "stun", "charge", "armed")]]
    return np.concatenate(out + [flags], -1)[:, 1::2].astype(np.float32), np.array([0] * 8 + [2] * 6 + [1] * 10)


def scaled(T, part, fit):
    m, s = T[fit].mean((0, 1)), T[fit].std((0, 1)); W = np.array([1 / np.sqrt((part == p).sum()) for p in part]); keep = s > 1e-3
    return ((T - m) / np.maximum(s, 1e-3) * W)[..., keep].astype(np.float32)


def pca(Y, fit):
    F = Y.reshape(len(Y), -1); m = F[fit].mean(0); _, _, V = np.linalg.svd(F[fit] - m, full_matrices=False); z = (F - m) @ V[:Z].T; return z, (z @ V[:Z] + m).reshape(Y.shape)


def autoencoder(Y, fit, seed, epochs=220):
    import torch
    from torch import nn
    torch.manual_seed(seed); dev = "cuda" if torch.cuda.is_available() else "cpu"; T, K = Y.shape[1:]; A = torch.from_numpy(Y).to(dev).transpose(1, 2); L = (T + 3) // 4
    enc = nn.Sequential(nn.Conv1d(K, 64, 5, 2, 2), nn.GELU(), nn.Conv1d(64, 96, 5, 2, 2), nn.GELU(), nn.Flatten(), nn.Linear(96 * L, 256), nn.GELU(), nn.Linear(256, Z)).to(dev)
    dec = nn.Sequential(nn.Linear(Z, 256), nn.GELU(), nn.Linear(256, 96 * L), nn.GELU(), nn.Unflatten(1, (96, L)), nn.Upsample(scale_factor=2), nn.Conv1d(96, 64, 5, 1, 2), nn.GELU(), nn.Upsample(size=T), nn.Conv1d(64, K, 5, 1, 2)).to(dev)
    P = [*enc.parameters(), *dec.parameters()]; opt = torch.optim.AdamW(P, 1e-3, weight_decay=1e-2); I = torch.from_numpy(np.flatnonzero(fit)).to(dev); n = max(len(I) // 128, 1); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * n)
    held = torch.from_numpy(np.flatnonzero(~fit)).to(dev); best = (1e9, None)
    for ep in range(epochs):
        for b in I[torch.randperm(len(I), device=dev)].chunk(n):
            x = A[b]; loss = ((dec(enc(x + .1 * x.std() * torch.randn_like(x))) - x) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad(): z = enc(A); r = dec(z)
    return z.cpu().numpy(), r.transpose(1, 2).cpu().numpy()


def kmeans(z, k, seed=0, tries=20):
    z = (z - z.mean(0)) / z.std(0).mean(); rng = np.random.default_rng(seed); best = (1e18, None, None)
    for _ in range(tries):
        c = z[[rng.integers(len(z))]]
        while len(c) < k: d = ((z[:, None] - c[None]) ** 2).sum(-1).min(1); c = np.vstack([c, z[rng.choice(len(z), p=d / d.sum())]])
        for _ in range(60): D = ((z[:, None] - c[None]) ** 2).sum(-1); g = D.argmin(1); c = np.stack([z[g == j].mean(0) if (g == j).any() else c[j] for j in range(k)])
        e = D.min(1).sum()
        if e < best[0]: best = (e, g, D.min(1))
    return best[1], best[2]


def cross(a, b): t = np.zeros((a.max() + 1, b.max() + 1)); np.add.at(t, (a, b), 1); return t


def nmi(a, b):
    p = cross(a, b) / len(a); x, y = p.sum(1), p.sum(0); H = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum(); return (H(x) + H(y) - H(p.ravel())) / max(np.sqrt(H(x) * H(y)), 1e-9)


def ari(a, b):
    t = cross(a, b); c = lambda x: (x * (x - 1) / 2).sum(); e = c(t.sum(1)) * c(t.sum(0)) / c(np.array([len(a)])); return (c(t) - e) / ((c(t.sum(1)) + c(t.sum(0))) / 2 - e)


def catches(g, trick):
    """The best group for the trick -> (group, share of all tricks in it, times over their overall share)"""
    n = np.bincount(g[trick], minlength=g.max() + 1); size = np.bincount(g, minlength=len(n)); j = n.argmax(); return j, n[j] / max(trick.sum(), 1), n[j] / size[j] / max(trick.mean(), 1e-9)


def main():
    d = np.load(sys.argv[1]); k = int(sys.argv[2]) if len(sys.argv) > 2 else 12; X, name, arena = d["X"], d["name"], d["arena"]; kind, trick, stunned, since = facts(X); T, part = turned(X); rng = np.random.default_rng(0); fit = rng.random(len(X)) < .8; Y = scaled(T, part, fit)
    bots = np.unique(name, return_inverse=True)[1]; print(f"{len(X)} clips; " + ", ".join(f"{KINDS[j]} {np.mean(kind == j):.0%}" for j in range(5)) + f"; victim stunned {stunned.mean():.0%}; the trick {trick.sum()} = {trick.mean():.1%}")
    err = lambda r: ((r - Y)[~fit] ** 2).mean() / ((Y[~fit] - Y[fit].mean(0)) ** 2).mean(); R = {"PCA": pca(Y, fit), **{f"net {s}": autoencoder(Y, fit, s) for s in (1, 2, 3)}}; G = {}
    for n, (z, r) in R.items():
        G[n], _ = kmeans(z, k); j, a, b = catches(G[n], trick); print(f"{n:6s} not rebuilt {err(r):5.1%} | with how it was killed {nmi(G[n], kind):.2f} (shuffled {nmi(G[n], rng.permutation(kind)):.2f}) | with map {nmi(G[n], arena):.2f} | with bot {nmi(G[n], bots):.2f} | trick: {a:.0%} in group {j}, {b:.1f} times the usual share")
    from allen_bot.density import hdbscan
    H = {n: hdbscan((z - z.mean(0)) / z.std(0).mean(), size=max(len(X) // 100, 15)) for n, (z, r) in R.items()}
    for n, h in H.items():
        on = h >= 0; m = h.max() + 1
        if m < 2: print(f"density, {n:6s} finds {m} groups"); continue
        j, a, b = catches(h[on], trick[on]); print(f"density, {n:6s} finds {m} groups, {np.mean(~on):.0%} of the clips in none | with how it was killed {nmi(h[on], kind[on]):.2f} (k-means on the same clips {nmi(G[n][on], kind[on]):.2f}) | with map {nmi(h[on], arena[on]):.2f} | trick: {a * trick[on].sum() / trick.sum():.0%} of all in group {j}, {b:.1f} times the usual share")
    both = lambda a, b: ari(H[a][(H[a] >= 0) & (H[b] >= 0)], H[b][(H[a] >= 0) & (H[b] >= 0)]); print("density, same groups twice: " + ", ".join(f"{a} and {b} {both(a, b):.2f}" for a, b in (("net 1", "net 2"), ("net 1", "net 3"), ("net 2", "net 3"))))
    print("same groups twice: " + ", ".join(f"{a} and {b} {ari(G[a], G[b]):.2f}" for a, b in (("net 1", "net 2"), ("net 1", "net 3"), ("net 2", "net 3"), ("net 1", "PCA"))))
    np.savez_compressed("groups.npz", g=G["net 1"], h=H["net 1"], hp=H["PCA"], pca=G["PCA"], z=R["net 1"][0], kind=kind, trick=trick, stunned=stunned, since=since, T=T)


if __name__ == "__main__":
    main()
