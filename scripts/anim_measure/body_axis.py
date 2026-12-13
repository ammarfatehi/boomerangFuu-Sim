"""Track the carrot's body axis in a real clip. usage: axis.py video t0 dur cx cy w h
Body = largest orange blob after a small erosion (cuts off the same-orange arms).
Prints per frame: time, elongation, screen tilt (deg, + = top leans right) and the true pitch
for a lean along screen x under the 52 deg camera."""
import subprocess, sys, math
from collections import deque
import numpy as np

vid, t0, dur, cx, cy, w, h = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), *map(int, sys.argv[4:8])
CAM_COS = math.cos(math.radians(52))
cmd = ["ffmpeg", "-v", "error", "-ss", str(t0), "-t", str(dur), "-i", vid,
       "-vf", f"crop={w}:{h}:{cx}:{cy}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
raw = subprocess.run(cmd, capture_output=True).stdout
n = len(raw) // (w * h * 3)
frames = np.frombuffer(raw[: n * w * h * 3], np.uint8).reshape(n, h, w, 3).astype(int)


def largest(mask):
    sub = mask[::2, ::2]
    lab = np.zeros(sub.shape, bool)
    best = []
    for y0, x0 in zip(*np.nonzero(sub)):
        if lab[y0, x0]:
            continue
        q = deque([(y0, x0)]); lab[y0, x0] = True; pts = []
        while q:
            y, x = q.popleft(); pts.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < sub.shape[0] and 0 <= xx < sub.shape[1] and sub[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = True; q.append((yy, xx))
        if len(pts) > len(best):
            best = pts
    p = np.array(best).reshape(-1, 2) * 2
    return p[:, 0], p[:, 1]


for i, f in enumerate(frames):
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    m = (r > 215) & (g > 110) & (g < 190) & (b < 110) & (r - b > 120)  # bright carrot orange
    for _ in range(int(sys.argv[8]) if len(sys.argv) > 8 else 4):
        e = m.copy()
        e[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
        m = e
    ys, xs = largest(m)
    if len(xs) < 300:
        print(f"{t0 + i / 60:.3f} -"); continue
    mx, my = xs.mean(), ys.mean()
    ev, evec = np.linalg.eigh(np.cov(np.vstack([xs - mx, ys - my])))
    vx, vy = evec[:, 1]
    if vy > 0:
        vx, vy = -vx, -vy  # point up the screen
    phi = math.degrees(math.atan2(vx, -vy))
    theta = math.degrees(math.atan(CAM_COS * math.tan(math.radians(phi))))
    print(f"{t0 + i / 60:.3f} n={len(xs):5d} c=({mx + cx:4.0f},{my + cy:4.0f}) elong={math.sqrt(ev[1] / max(ev[0], 1)):.2f} screen={phi:6.1f} pitch={theta:6.1f}")
