"""D285: ways to learn from the rated places, on the laptop (~/src/bfu-places).
  bfu run allen_bot/probes/placelearn.py cv VARIANT..   compared on enemies left out (4 parts by enemy); raw, rel, + path, flip; ,nets:3
  ... know      with more to see: his memory, the enemy's true state and memory (placeextra.py first)
  ... final     the best way, taught on all learn sets, on bots and enemies it never met"""
import glob, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from allen_bot.goals import GOAL_W, N_GOALS, FIT, AWAY_L, AWAY_R
from allen_bot.features import OPP_SLICE_START as OP, DISC_SLICE_START as DS, TOTAL_FEAT_DIM, TOTAL_FEAT_DIM_PATH as TP, DISC_FEAT_DIM as DW
from allen_bot.recall import REC_W, REC_ME, REC_OPP, N_ENEMY
from allen_bot.menu import rel_inputs, N_REL_DISC
from allen_bot import routerfit as F
d = Path.home() / "src/bfu-places"; fl = lambda s: sorted(f for f in glob.glob(str(d / s / "*.npz")) if ".part" not in f); dev = torch.device("mps")
SELF = [*range(6, 13), 25, 38, 46, 51, *range(88, 102)]; OPP = [OP + i for i in (4, *range(7, 15), *range(17, 26), *range(34, 38))]; DISC = [DS + k * DW + i for k in range(3) for i in (*range(4, 11), *range(13, 17))]; REC = [TP + i for i in (*range(REC_ME + REC_OPP), *range(REC_ME + N_ENEMY * REC_OPP, REC_ME + N_ENEMY * REC_OPP + 6))]
def parts(O):
    """state without directions; the arrows (moment, which, 2) seen from the line to the enemy; the 16 walls around, the same way; the places"""
    r = rel_inputs(O[:, :TP]); V = r[:, 2:12 + 4 * N_REL_DISC].reshape(len(O), -1, 2); W = r[:, 12 + 4 * N_REL_DISC:].reshape(len(O), 16, 2); g = O[:, -GOAL_W:]
    P = torch.cat([g[:, :4 * N_GOALS].reshape(-1, N_GOALS, 4), g[:, 4 * N_GOALS:5 * N_GOALS, None], g[:, FIT:FIT + N_GOALS, None], torch.eye(N_GOALS).expand(len(O), -1, -1)], -1); return O[:, SELF + OPP + DISC + REC], V, W, P
def mirror(s, V, W, P):
    V = V * torch.tensor([1., -1.], device=V.device); W = W[:, [(16 - i) % 16 for i in range(16)]]; P = P.clone(); P[..., 2] *= -1; i = list(range(N_GOALS)); i[AWAY_L], i[AWAY_R] = AWAY_R, AWAY_L; P[..., 6:] = P[..., 6:][..., i]; return s, V, W, P
def inputs(s, V, W, P, path):
    X = [s[:, None].expand(-1, N_GOALS, -1), V.flatten(1)[:, None].expand(-1, N_GOALS, -1), W.flatten(1)[:, None].expand(-1, N_GOALS, -1), P]
    if path:  # and everything once more as seen along the way to this place
        n = P[..., 1:3].norm(dim=-1, keepdim=True); c, e = (P[..., 1:3] / n.clamp(min=1e-4)).unbind(-1); T = lambda A: torch.stack([c[..., None] * A[:, None, :, 0] + e[..., None] * A[:, None, :, 1], c[..., None] * A[:, None, :, 1] - e[..., None] * A[:, None, :, 0]], -1).flatten(2)
        a = (torch.atan2(e, c) * 8 / np.pi) % 16; lo = a.floor(); fr = (a - lo)[..., None, None]; i = (lo.long()[..., None] + torch.arange(16, device=a.device)) % 16; w = W[:, None].expand(-1, N_GOALS, -1, -1); G = lambda i: w.gather(2, i[..., None].expand(-1, -1, -1, 2))
        ex = torch.cat([V, V.new_tensor([1., 0.]).expand(len(V), 1, 2)], 1); X += [T(ex), ((1 - fr) * G(i) + fr * G((i + 1) % 16)).flatten(2)]
    return torch.cat(X, -1)
def raw(O): g = O[:, -GOAL_W:]; return torch.cat([O[:, :TOTAL_FEAT_DIM], O[:, TP:TP + REC_W]], 1)
def net(w, hid, drop=.3): return nn.Sequential(nn.Linear(w, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, 1))
def train(X, C, ok, tr, kind, seed=0, hid=128, ep=8, lr=1e-3, wd=.3):
    """-> function of parts"""
    torch.manual_seed(seed); path, flip = "path" in kind, "flip" in kind; mk = (lambda x: torch.cat([x[4][:, None].expand(-1, N_GOALS, -1), x[3]], -1)) if kind.startswith("raw") else (lambda x: inputs(*x[:4], path))
    with torch.no_grad(): a = mk([x[tr[:6000]] for x in X]); k = ok[tr[:6000]]; mu, sd = a[k].mean(0), a[k].std(0) + .05
    f = lambda x: m(((mk(x) - mu) / sd).clamp(-4, 4))[..., 0]; m = net(a.shape[-1], hid).to(dev); o = torch.optim.AdamW(m.parameters(), lr, weight_decay=wd); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=ep * (len(tr) // 256 + 1))
    for _ in range(ep):
        for i in tr[torch.randperm(len(tr), device=dev)].split(256):
            x, c, q = [x[i] for x in X], C[i], ok[i]
            if flip and np.random.random() < .5: j = list(range(N_GOALS)); y = mirror(*x[:4]); x = [*y, x[4]]
            q = q.float(); v = f(x); v = v - (v * q).sum(1, keepdim=True) / q.sum(1, keepdim=True); l = (((v - c) ** 2) * q).sum() / q.sum(); o.zero_grad(); l.backward(); o.step(); sch.step()
    m.eval()
    def say(X):
        with torch.no_grad(): v = f(X); return (v + f([*mirror(*X[:4]), X[4]])) / 2 if flip else v
    return say
def r(v, c, k):
    k = k.float(); v = (v - (v * k).sum(1, keepdim=True) / k.sum(1, keepdim=True)) * k; a = (v * c).sum(1); z = ((v * v).sum() * (c * c * k).sum()).sqrt(); return float(a.sum() / z), 1.96 * float(a.std() * len(a) ** .5 / z)


def cv(names):
    np.random.seed(0); fs = fl("learn") + fl("learnp"); O, _, Q, L = F.load(fs); O = O.float(); who = F.enemies(fs); ok = ~torch.isnan(Q); C = torch.nan_to_num(Q - torch.nanmean(Q, 1, keepdim=True)); E = np.unique(who); g = np.random.default_rng(3).permutation(len(E)) % 4; part = torch.from_numpy(g[np.searchsorted(E, who)]).to(dev)
    X = [x.to(dev) for x in (*parts(O), raw(O))]; C, ok = C.to(dev), ok.to(dev); print(len(O), "moments;", X[0].shape[1], "numbers without a direction,", X[1].shape[1], "arrows", flush=True)
    for name in names:
        kind, *more = name.split(","); kw = {a.split(":")[0]: float(a.split(":")[1]) if "." in a or a[0] == "l" else int(a.split(":")[1]) for a in more}; n = kw.pop("nets", 1); t = time.time(); v = torch.zeros_like(C)
        for p in range(4):
            tr, te = torch.nonzero(part != p)[:, 0], torch.nonzero(part == p)[:, 0]
            for s in range(n): f = train(X, C, ok, tr, kind, s, **kw); v[te] += torch.cat([f([x[i] for x in X]) for i in te.split(2048)]) / n
        x, e = r(v, C, ok); top = v.masked_fill(~ok, -1e9).argmax(1); w = C.gather(1, top[:, None])[:, 0]; print(f"{name:44s} r {x:+.4f} +- {e:.4f}; its best place {float(w.mean()):+.4f} +- {1.96 * float(w.std()) / len(w) ** .5:.4f} over the average of those tried   {time.time() - t:.0f} s", flush=True)


def know(_):
    np.random.seed(0)
    fs = [f for f in fl("learn") if (d / "extra" / f"learn_{Path(f).name}").exists()]; O, _, Q, L = F.load(fs); O = O.float(); who = F.enemies(fs); ok = ~torch.isnan(Q); C = torch.nan_to_num(Q - torch.nanmean(Q, 1, keepdim=True)); X4 = [np.load(d / "extra" / f"learn_{Path(f).name}") for f in fs]
    get = lambda k, w=None: torch.from_numpy(np.concatenate([(lambda a: np.pad(a, ((0, 0), (0, w - a.shape[1]))) if w else a)(x[k]) for x in X4])).float()
    em = get("em", max(x["em"].shape[1] for x in X4)); st, pv, mv = torch.from_numpy(np.concatenate([x["st"].reshape(len(x["st"]), 2, -1)[:, :, :128].reshape(len(x["st"]), -1) for x in X4])).float(), get("pv"), get("mv").clamp(-20); assert len(st) == len(O)
    E = np.unique(who); g = np.random.default_rng(3).permutation(len(E)) % 4; byfoe = torch.from_numpy(g[np.searchsorted(E, who)]).to(dev); pass
    one = torch.nn.functional.one_hot(torch.from_numpy(np.concatenate([np.full(len(np.load(f)["m"]), sorted({Path(x).stem.rsplit("_", 2)[0] for x in fs}).index(Path(f).stem.rsplit("_", 2)[0])) for f in fs]))).float()
    P = parts(O); C, ok = C.to(dev), ok.to(dev); print(len(O), "moments", {k: v.shape[1] for k, v in dict(st=st, pv=pv, em=em, mv=mv).items()}, flush=True)
    for name, more in (("only what the router sees", []), ("+ which net walks", [one]), ("+ his own memory", [st]), ("+ his memory and next moves", [st, mv, one]), ("+ the enemy's true state", [pv]), ("+ the enemy's memory", [em]), ("+ all of it", [st, mv, one, pv, em])):
        s = torch.cat([P[0], *more], 1); X = [x.to(dev) for x in (s, *P[1:], s[:, :1])]; t = time.time(); v = torch.zeros_like(C)
        for p in range(4):
            tr, te = torch.nonzero(byfoe != p)[:, 0], torch.nonzero(byfoe == p)[:, 0]
            for seed in range(2): f = train(X, C, ok, tr, "relpath", seed); v[te] += torch.cat([f([x[i] for x in X]) for i in te.split(2048)]) / 2
        x, e = r(v, C, ok); top = v.masked_fill(~ok, -1e9).argmax(1); w = C.gather(1, top[:, None])[:, 0]; print(f"{name:34s} r {x:+.4f} +- {e:.4f}; its best place {float(w.mean()):+.4f} +- {1.96 * float(w.std()) / len(w) ** .5:.4f}   {time.time() - t:.0f} s", flush=True)


def final(_):
    from allen_bot import placerec
    from allen_bot.policy import AllenPolicy
    from allen_bot.goals import GOALS, DISC, LEVER
    np.random.seed(0)
    def data(fs): O, _, Q, L = F.load(fs); O = O.float(); ok = ~torch.isnan(Q); return O, Q, ok, L, torch.nan_to_num(Q - torch.nanmean(Q, 1, keepdim=True)), [x.to(dev) for x in (*parts(O), O[:, :1])], F.enemies(fs), np.concatenate([np.full(len(np.load(f)["m"]), Path(f).stem.rsplit("_", 2)[0]) for f in fs])
    tr = fl("learn") + fl("learnp"); O, Q, ok, L, C, X, _, _ = data(tr); C, ok = C.to(dev), ok.to(dev); nets = {}
    for n in (len(O) // 4, len(O)):
        fs = [train(X, C, ok, torch.randperm(len(O), generator=torch.Generator().manual_seed(s))[:n].to(dev), "relpathflip", s) for s in range(5)]; nets[n] = lambda X, fs=fs: sum(torch.cat([f([x[i] for x in X]) for i in torch.arange(len(X[0]), device=dev).split(2048)]) for f in fs).cpu() / 5
    routers = {}
    for nm, f in (("own_1", Path.home() / "src/bfu-rp/out/pf/own_1.pt"), ("enemy or own disc", Path.home() / "nets/router/enemy_or_disc.pt")):
        placerec.swap("/tmp/u.pt", str(d / "std/NT_9k6.pt"), str(f)); routers[nm] = AllenPolicy.from_checkpoint("/tmp/u.pt", obs_dim=O.shape[1], actor_only=True).eval().actor_enc.router
    rule = torch.zeros(N_GOALS); rule[DISC], rule[LEVER] = .045, -.03
    for sets in (["test"], ["testp"], ["test", "testp"]):
        fs = [f for s in sets for f in fl(s)]; O, Q, ok, L, C, X, foe, net = data(fs); q = torch.nan_to_num(Q); avg = torch.nanmean(Q, 1).numpy(); own = (torch.softmax(L.masked_fill(~ok, -1e9), 1) * q).sum(1).numpy(); cell = np.unique(np.char.add(np.char.add(net, " "), foe), return_inverse=True)[1]
        def ci(g): m = np.bincount(cell, g - g.mean()); n = len(m); return f"{g.mean():+.4f} +- {1.96 * float(np.sqrt((m ** 2).sum() * n / (n - 1))) / len(g):.4f}"
        with torch.no_grad(): S = {**{f"new, {n} moments": f(X) for n, f in nets.items()}, **{k: torch.cat([r.step(o, None)[0] for o in O.split(1024)]) for k, r in routers.items()}, "his disc if it lies there, never a lever": rule.expand(len(O), -1) + 1e-3 * torch.eye(N_GOALS)[0]}
        G = {k: q.gather(1, v.masked_fill(~ok, -1e9).argmax(1)[:, None])[:, 0].numpy() for k, v in S.items()}; new = list(G)[1]; print(f"== {'+'.join(sets)}: {len(O)} moments, {len(np.unique(cell))} pairs"); at = S[new].masked_fill(~ok, -1e9).argmax(1); print("   the new one goes to", ", ".join(f"{GOALS[i]} {float((at == i).float().mean()):.0%}" for i in torch.bincount(at, minlength=N_GOALS).argsort(descending=True)[:7]))
        for k, g in G.items(): x, e = r(S[k].clamp(-1e3), C, ok); print(f"   {k:42s} over his own choice {ci(g - own)}; over the average place {ci(g - avg)}; r {x:+.3f} +- {e:.3f}" + ("" if k == new else f"; the new one against it {ci(G[new] - g)}"), flush=True)


if __name__ == "__main__":
    {"cv": cv, "know": know, "final": final}[sys.argv[1]](sys.argv[2:])
