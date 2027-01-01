"""The LSTM of the learning step in programs of our own for an NVIDIA card (Speed 40); metal_lstm.py is the same thing for Apple's chip and has the rest: the layout of the rows, the big products, the gradients.

cuDNN takes every sequence to the length of the longest, though only about a third of those time steps belong to a round, and sets a lot of the card's memory aside for the way back. Here only
the rows that count are worked on. One small job for every time step (1.4 us to start, once the learning step is recorded, graphed.py), in which 32 threads work out 8 gates of 8 sequences together:
every thread takes H / 32 of the cells before, and reads 16 numbers for 64 products. The sums are 32-bit ones; cuDNN's are not (torch lets it use the card's 10-bit products), so the numbers differ from
cuDNN's by 7e-4 of the largest, and from the true ones by 1e-6.

ALLEN_CUDA_LSTM=0: cuDNN again."""
from __future__ import annotations

import os
import sys

import torch

TEAMS = 2
SOURCE = r"""
#define H CELLS
#define NB (H / 32)
#define U 2  // numbers of its share a thread reads at once
#define Y TEAMS  // groups of eight sequences in one block: they need the same weights
typedef long long i64;
#define ALL _Pragma("unroll")
static __device__ __forceinline__ float squash(float x) { return 1.0f / (1.0f + expf(-x)); }

// 32 threads add up 8 x 8 sums over H numbers, every thread over its own H / 32 of them: v = eight weights, p = the same number of the eight sequences. at: which of the 64 a product belongs to.
// Then they swap halves until thread l holds the whole sums 2 l and 2 l + 1 (levels = 5), or threads 2 l and 2 l + 1 both the whole sums 4 l .. 4 l + 3 (levels = 4).
#define TIMES(wp, fp, at) { const float4* wq = (const float4*)(wp) + 2 * lane; const float4* fq = (const float4*)(fp) + 2 * lane; \
  for (int b = 0; b < NB; b += U) { \
    float4 v[U][2], p[U][2]; \
    ALL for (int u = 0; u < U; ++u) { v[u][0] = wq[(b + u) * 64]; v[u][1] = wq[(b + u) * 64 + 1]; } \
    ALL for (int u = 0; u < U; ++u) { p[u][0] = fq[(b + u) * 64]; p[u][1] = fq[(b + u) * 64 + 1]; } \
    ALL for (int u = 0; u < U; ++u) { \
      const float vv[8] = {v[u][0].x, v[u][0].y, v[u][0].z, v[u][0].w, v[u][1].x, v[u][1].y, v[u][1].z, v[u][1].w}, pp[8] = {p[u][0].x, p[u][0].y, p[u][0].z, p[u][0].w, p[u][1].x, p[u][1].y, p[u][1].z, p[u][1].w}; \
      ALL for (int y = 0; y < 8; ++y) ALL for (int m = 0; m < 8; ++m) s[at] = fmaf(vv[y], pp[m], s[at]); } } }
#define SWAP(half, bit) ALL for (int e = 0; e < half; ++e) { const bool up = lane & bit; const float give = up ? s[e] : s[e + half], keep = up ? s[e + half] : s[e]; s[e] = keep + __shfl_xor_sync(0xffffffffu, give, bit); }
#define HEAD(team) const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, group = blockIdx.y * Y + warp / (team), n0 = group * 8, G = gridDim.y * Y; \
  const bool any = seq[2 * n0 + 1] > t;  /* the longest is first */ \
  float s[64]; ALL for (int m = 0; m < 64; ++m) s[m] = 0.0f;

// w: (H / 2, H, 2, 4): for two cells at a time, what they take from each cell before, gate by gate. h: (2, groups, H, 8), this step's and the next one's
extern "C" __global__ void lstm_forward(const float* __restrict__ w, float* __restrict__ h, float* __restrict__ c, const float* __restrict__ z, const i64* __restrict__ seq, float* __restrict__ gates, float* __restrict__ hs, float* __restrict__ cs, int t) {
  HEAD(1)
  if (!any) return;
  const int two = blockIdx.x, i = two * 2 + (lane >> 4), m = (lane >> 1) & 7; const bool on = seq[2 * (n0 + m) + 1] > t;
  const i64 row = seq[2 * (n0 + m)] + t;
  float* cell = c + (group * H + i) * 8 + m;
  float z0 = 0, z1 = 0, z2 = 0, z3 = 0, was = 0;
  if (on) { const float* zr = z + row * 4 * H + i; z0 = zr[0]; z1 = zr[H]; z2 = zr[2 * H]; z3 = zr[3 * H]; was = *cell; }
  TIMES(w + (i64)two * H * 8, h + ((t & 1) * G + group) * H * 8, ((y >> 2) * 8 + m) * 4 + (y & 3))
  SWAP(32, 16) SWAP(16, 8) SWAP(8, 4) SWAP(4, 2)
  ALL for (int e = 0; e < 4; ++e) s[e] += __shfl_xor_sync(0xffffffffu, s[e], 1);
  if (!on || (lane & 1)) return;
  const float in = squash(s[0] + z0), keep = squash(s[1] + z1), what = tanhf(s[2] + z2), out = squash(s[3] + z3);
  const float cn = keep * was + in * what, hn = out * tanhf(cn);
  *cell = cn; h[(((t + 1) & 1) * G + group) * H * 8 + i * 8 + m] = hn;
  float* gr = gates + row * 4 * H + i;
  gr[0] = in; gr[H] = keep; gr[2 * H] = what; gr[3 * H] = out;
  hs[row * H + i] = hn; cs[row * H + i] = cn;
}

// w: (4, H / 8, H, 8): gate by gate, for eight cells at a time, what of theirs went into each cell after. d: (2, groups, 4, H, 8), the gradient of the gates, of the step after and of this one
extern "C" __global__ void lstm_backward(const float* __restrict__ w, float* __restrict__ d, float* __restrict__ dcs, const float* __restrict__ dh, const float* __restrict__ c0, const i64* __restrict__ seq, const float* __restrict__ gates, const float* __restrict__ cs, float* __restrict__ dz, int t) {
  if (seq[2 * (blockIdx.y * Y * 8) + 1] <= t) return;
  HEAD(4)
  __shared__ float a[Y][4][64];
  const int gate = warp % 4, who = threadIdx.x % 64, i = blockIdx.x * 8 + (who >> 3), m = who & 7, last = (int)seq[2 * (n0 + m) + 1] - 1; const bool on = gate < 2 && last >= t;
  const i64 row = seq[2 * (n0 + m)] + t;
  float* dcp = dcs + (group * H + i) * 8 + m;
  float in = 0, keep = 0, what = 0, out = 0, before = 0, cell = 0, y = 0, was = 0;
  if (on) { const float* gr = gates + row * 4 * H + i; in = gr[0]; keep = gr[H]; what = gr[2 * H]; out = gr[3 * H]; cell = cs[row * H + i]; before = t > 0 ? cs[(row - 1) * H + i] : c0[(n0 + m) * H + i]; y = dh[row * H + i]; was = t == last ? 0.0f : *dcp; }
  if (any) { TIMES(w + ((i64)gate * (H / 8) + blockIdx.x) * H * 8, d + ((((t + 1) & 1) * G + group) * 4 + gate) * H * 8, y * 8 + m)
  SWAP(32, 16) SWAP(16, 8) SWAP(8, 4) SWAP(4, 2) SWAP(2, 1)
  a[warp / 4][gate][2 * lane] = s[0]; a[warp / 4][gate][2 * lane + 1] = s[1]; }
  __syncthreads();
  if (!on) return;
  if (t < last) y += a[warp / 4][0][who] + a[warp / 4][1][who] + a[warp / 4][2][who] + a[warp / 4][3][who];
  const float tc = tanhf(cell), all = was + y * out * (1.0f - tc * tc);
  const float zi = all * what * in * (1.0f - in), zk = all * before * keep * (1.0f - keep), zw = all * in * (1.0f - what * what), zo = y * tc * out * (1.0f - out);
  *dcp = all * keep;
  float* mine = d + ((t & 1) * G + group) * 4 * H * 8 + i * 8 + m;
  mine[0] = zi; mine[H * 8] = zk; mine[2 * H * 8] = zw; mine[3 * H * 8] = zo;
  float* zr = dz + row * 4 * H + i;
  zr[0] = zi; zr[H] = zk; zr[2 * H] = zw; zr[3 * H] = zo;
}
"""
_made: dict = {}  # cells -> (forward, backward), or None


def _compile(H: int):
    from torch.utils import cpp_extension as ext
    was, ext.CUDA_HOME = ext.CUDA_HOME, ext.CUDA_HOME or "/usr"  # torch insists on a folder to look for headers in, and these programs need none
    try:
        return tuple(torch.cuda._compile_kernel(SOURCE.replace("CELLS", str(H)).replace("TEAMS", str(TEAMS)), f) for f in ("lstm_forward", "lstm_backward"))
    finally:
        ext.CUDA_HOME = was


def available(H: int) -> bool:
    """Whether this card can do it. The programs are held against plain 64-bit sums once before they are used."""
    if H % 64 or os.environ.get("ALLEN_CUDA_LSTM", "1") == "0":
        return False
    if H not in _made:
        try:
            _made[H] = _compile(H)
            apart = _apart(H)
            if not apart <= 1e-5:
                raise RuntimeError(f"it is off by {apart:.1e}")
        except Exception as e:  # whatever it is: cuDNN can do the work, only slower
            _made[H] = None
            print(f"LSTM of {H} with cuDNN, slower: {str(e).strip().splitlines()[0][:200]}", file=sys.stderr, flush=True)
    return _made[H] is not None


def _apart(H: int) -> float:
    """How far the programs are from the plain sums, as a share of the largest number: sequences of 0 to 24 steps"""
    import numpy as np

    from allen_bot import metal_lstm as L
    g, r = torch.Generator().manual_seed(H), np.random.default_rng(H)
    ln = np.sort(r.integers(0, 25, 21))[::-1]
    lay = L.layout(np.ascontiguousarray(ln), 64)
    M, N, n, seq = len(lay["who"]), len(ln), lay["used"], torch.from_numpy(lay["seq"])
    rand = lambda *s, k=1.0: torch.randn(*s, generator=g) * k
    given = z, w, h0, c0, dh = rand(M, 4 * H), rand(4 * H, H, k=H ** -0.5), rand(N, H), rand(N, H), rand(M, H)
    a = L._loop_forward(*(x.double() for x in given[:4]), seq)
    a = *a, L._loop_backward(dh.double(), w.double(), c0.double(), seq, a[0], a[2])
    z, w, h0, c0, dh, seq = (x.cuda() for x in (*given, seq))
    b = forward(z, w, h0, c0, seq)
    b = *b, backward(dh, w, c0, seq, b[0], b[2])
    return max(float((x[:n] - y[:n].cpu()).abs().max() / x[:n].abs().max()) for x, y in zip(a, b))


def _whole(seq, *states):
    """Whole blocks of sequences: some of no length at the end"""
    more = -len(seq) % (8 * TEAMS)
    return [torch.nn.functional.pad(a, (0, 0, 0, more)) if more else a for a in (seq, *states)]


def forward(z, w, h0, c0, seq, steps: int | None = None):
    """As metal_lstm._loop_forward. steps: no sequence is longer; not given, the card is asked, which a recording cannot do."""
    H, steps = w.shape[1], steps or int(seq[:, 1].max())
    seq, h0, c0 = _whole(seq, h0, c0)
    G = len(seq) // 8
    gates, hs, cs = torch.empty_like(z), z.new_zeros(len(z), H), z.new_zeros(len(z), H)  # nobody reads the gates of rows that only fill up
    h, c = z.new_empty(2, G, H, 8), c0.view(G, 8, H).transpose(1, 2).contiguous()
    h[0] = h0.view(G, 8, H).transpose(1, 2)
    w = w.view(4, H // 2, 2, H).permute(1, 3, 2, 0).contiguous()
    for t in range(steps):
        _made[H][0](grid=(H // 2, G // TEAMS, 1), block=(32 * TEAMS, 1, 1), args=[w, h, c, z, seq, gates, hs, cs, t])
    return gates, hs, cs


def backward(dh, w, c0, seq, gates, cs, steps: int | None = None):
    """As metal_lstm._loop_backward"""
    H, steps = w.shape[1], steps or int(seq[:, 1].max())
    seq, c0 = _whole(seq, c0)
    G = len(seq) // 8
    dz, d, dc = torch.zeros_like(gates), dh.new_empty(2, G, 4 * H, 8), dh.new_empty(G, H, 8)
    w = w.view(4, H, H // 8, 8).permute(0, 2, 1, 3).contiguous()
    for t in range(steps - 1, -1, -1):
        _made[H][1](grid=(H // 8, G // TEAMS, 1), block=(128 * TEAMS, 1, 1), args=[w, d, dc, dh, c0, seq, gates, cs, dz, t])
    return dz
