"""HDBSCAN (Campello, Moulavi, Sander 2013) in numpy: groups are places where points lie close together; how many there are comes out of the data, and a point that belongs to none gets -1."""
import numpy as np


def tree(z, core):
    """Shortest links that join all points, a link being at least as long as both ends' distance to their core-th neighbour -> (n-1, 3): a, b, length, shortest first"""
    n = len(z); sq = (z ** 2).sum(1); near = lambda i: np.sqrt(np.maximum(sq + sq[i] - 2 * z @ z[i], 0)); c = np.array([np.partition(near(i), core)[core] for i in range(n)])
    best, frm, out, done, i = np.full(n, np.inf), np.zeros(n, int), [], np.zeros(n, bool), 0
    for _ in range(n - 1):
        done[i] = True; d = np.maximum(np.maximum(near(i), c), c[i]); m = (d < best) & ~done; best[m], frm[m] = d[m], i; best[i] = np.inf; i = int(np.where(done, np.inf, best).argmin()); out.append((frm[i], i, best[i]))
    return np.array(sorted(out, key=lambda x: x[2]))


def hdbscan(z, size=40, core=10):
    """-> group of every point (-1 = none), groups ordered by size. size: the fewest points that count as a group"""
    n = len(z); L = tree(np.asarray(z, float), core); top = np.arange(n); parent = np.arange(2 * n - 1); kids, length, count = {}, {}, np.ones(2 * n - 1, int)

    def root(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for k, (a, b, d) in enumerate(L):
        x, y, new = root(int(a)), root(int(b)), n + k; parent[x] = parent[y] = new; kids[new] = (x, y); length[new] = max(d, 1e-12); count[new] = count[x] + count[y]

    def points(x):
        s, o = [x], []
        while s:
            y = s.pop(); s.extend(kids[y]) if y >= n else o.append(y)
        return o
    born, stab, sub, members, stack, ids = {0: 0.0}, {0: 0.0}, {0: []}, {0: 2 * n - 2}, [(2 * n - 2, 0)], 1
    while stack:  # from the top: a split into two big enough parts makes two new groups, otherwise single points drop off
        x, g = stack.pop()
        if x < n: continue
        lam = 1 / length[x]; big = [y for y in kids[x] if count[y] >= size]
        if len(big) == 2:
            stab[g] += count[x] * (lam - born[g])
            for y in big: born[ids], stab[ids], sub[ids], members[ids] = lam, 0.0, [], y; sub[g].append(ids); stack.append((y, ids)); ids += 1
        else:
            for y in kids[x]:
                if y in big: stack.append((y, g))
                else: stab[g] += count[y] * (lam - born[g])
    take = {}
    for g in range(ids - 1, 0, -1):  # keep a group or its parts, whichever holds together longer; never all points as one group
        parts = sum(stab[s] for s in sub[g]); take[g] = stab[g] >= parts
        if not take[g]: stab[g] = parts
    out, stack, k = np.full(n, -1), list(sub[0]), 0; found = []
    while stack:
        g = stack.pop()
        if take[g]: found.append(points(members[g]))
        else: stack.extend(sub[g])
    for k, p in enumerate(sorted(found, key=len, reverse=True)): out[p] = k
    return out
