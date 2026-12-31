"""The LSTM of the learning step as one job for Apple's graphics chip (Speed 8).

torch's own LSTM on MPS sends two small jobs for every time step, forward and backward, each waiting for the one before: about 1,000 a step of learning. Alone on the chip
that is fine (14.5 ms against 11.5 here), but beside other trainings every one of them can wait in line (33 to 47 ms against 22 to 28). It also runs every sequence to the length
of the longest, though in real play only a third of those time steps belong to a round. Here all rows that
count lie one after the other (sequence by sequence), the input part of the gates and the gradients of the weights are one matrix product each over all of them, and only
what must go step by step (h -> gates -> h) is a program of its own: one job forward, one backward. Eight sequences of similar length (four of a net with more than 256
cells) share a threadgroup, thread i does cell i of all of them, and a group stops when its longest sequence ends. The same sums as nn.LSTM (weights, gate order, gradients), in another order: other last digits.

`run` is for one layer, one direction, batch-second, without dropout. `reference` does the same with plain torch, on any device, slowly: the tests compare both with nn.LSTM.
ALLEN_METAL_LSTM=0: torch's own."""
from __future__ import annotations

import os

import numpy as np
import torch

WIDEST = 512  # cells


def side(H: int) -> int:
    """Sequences a threadgroup does side by side: 4 * H * side floats have to fit into the 32 KB it may have"""
    return 8 if H <= 256 else 4

SOURCE = """
#include <metal_stdlib>
using namespace metal;
constant constexpr uint H = CELLS, Q = QUADS;  // Q float4 a cell: eight sequences, or four of a wide net

// z: (rows, 4H) the input part of the gates before the squashing, bias included. gates: the same shape, after it. h, c: (rows, H).
// seq[n] = (first row, length) of the n-th sequence, longest first; from[n]: which row of h0, c0 is its start.
kernel void lstm_forward(device const float* z [[buffer(0)]], device const float* w [[buffer(1)]], device const float* h0 [[buffer(2)]], device const float* c0 [[buffer(3)]],
                         device const long2* seq [[buffer(4)]], device float* gates [[buffer(5)]], device float* hs [[buffer(6)]], device float* cs [[buffer(7)]],
                         constant long& count [[buffer(8)]],
                         uint2 group [[threadgroup_position_in_grid]], uint2 at [[thread_position_in_threadgroup]]) {
  threadgroup float4 held[2 * H * Q];
  const uint N = count, i = at.x, first = group.y * Q * 4;
  int2 s[Q * 4];
  float4 c[Q];
  for (uint q = 0; q < Q; ++q)
    for (uint l = 0; l < 4; ++l) {
      const uint n = first + q * 4 + l;
      s[q * 4 + l] = n < N ? int2(seq[n]) : int2(0);
      c[q][l] = n < N ? c0[n * H + i] : 0.0f;
      held[i * Q + q][l] = n < N ? h0[n * H + i] : 0.0f;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int steps = s[0].y;  // the longest is first
  device const float* wi = w + i * H;
  for (int t = 0; t < steps; ++t) {
    threadgroup const float4* now = held + (t & 1) * H * Q;
    threadgroup float4* next = held + ((t + 1) & 1) * H * Q;
    float4 a[4][Q];
    for (uint g = 0; g < 4; ++g)
      for (uint q = 0; q < Q; ++q)
        a[g][q] = float4(0.0f);
    for (uint k = 0; k < H; ++k) {
      const float4 v(wi[k], wi[H * H + k], wi[2 * H * H + k], wi[3 * H * H + k]);
      for (uint q = 0; q < Q; ++q) {
        const float4 x = now[k * Q + q];
        a[0][q] = fma(float4(v.x), x, a[0][q]);
        a[1][q] = fma(float4(v.y), x, a[1][q]);
        a[2][q] = fma(float4(v.z), x, a[2][q]);
        a[3][q] = fma(float4(v.w), x, a[3][q]);
      }
    }
    for (uint q = 0; q < Q; ++q) {
      bool4 on;
      for (uint l = 0; l < 4; ++l) {
        const int2 r = s[q * 4 + l];
        on[l] = t < r.y;
        if (on[l]) {
          device const float* zr = z + uint(r.x + t) * 4 * H + i;
          a[0][q][l] += zr[0];
          a[1][q][l] += zr[H];
          a[2][q][l] += zr[2 * H];
          a[3][q][l] += zr[3 * H];
        }
      }
      const float4 in = 1.0f / (1.0f + exp(-a[0][q])), keep = 1.0f / (1.0f + exp(-a[1][q])), what = tanh(clamp(a[2][q], -30.0f, 30.0f)), out = 1.0f / (1.0f + exp(-a[3][q]));
      c[q] = keep * c[q] + in * what;
      const float4 h = out * tanh(clamp(c[q], -30.0f, 30.0f));
      next[i * Q + q] = h;
      for (uint l = 0; l < 4; ++l)
        if (on[l]) {
          const uint r = uint(s[q * 4 + l].x + t);
          device float* gr = gates + r * 4 * H + i;
          gr[0] = in[l];
          gr[H] = keep[l];
          gr[2 * H] = what[l];
          gr[3 * H] = out[l];
          hs[r * H + i] = h[l];
          cs[r * H + i] = c[q][l];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// dh: (rows, H) the gradient at every output; wt: the recurrent weights turned over, (H, 4H). dz: (rows, 4H) the gradient before the squashing.
kernel void lstm_backward(device const float* dh [[buffer(0)]], device const float* wt [[buffer(1)]], device const float* c0 [[buffer(2)]], device const long2* seq [[buffer(3)]],
                          device const float* gates [[buffer(4)]], device const float* cs [[buffer(5)]], device float* dz [[buffer(6)]], constant long& count [[buffer(7)]],
                          uint2 group [[threadgroup_position_in_grid]], uint2 at [[thread_position_in_threadgroup]]) {
  threadgroup float4 d[4 * H * Q];
  const uint N = count, i = at.x, first = group.y * Q * 4;
  int2 s[Q * 4];
  float4 back[Q], dc[Q];
  for (uint q = 0; q < Q; ++q) {
    back[q] = dc[q] = float4(0.0f);
    for (uint l = 0; l < 4; ++l)
      s[q * 4 + l] = first + q * 4 + l < N ? int2(seq[first + q * 4 + l]) : int2(0);
  }
  device const float* wi = wt + i * 4 * H;
  for (int t = s[0].y - 1; t >= 0; --t) {
    for (uint q = 0; q < Q; ++q) {
      float4 in(0.0f), keep(0.0f), what(0.0f), out(0.0f), c(0.0f), before(0.0f), y(0.0f);
      bool4 on;
      for (uint l = 0; l < 4; ++l) {
        const int2 r = s[q * 4 + l];
        on[l] = t < r.y;
        if (on[l]) {
          const uint row = uint(r.x + t);
          device const float* gr = gates + row * 4 * H + i;
          in[l] = gr[0];
          keep[l] = gr[H];
          what[l] = gr[2 * H];
          out[l] = gr[3 * H];
          c[l] = cs[row * H + i];
          before[l] = t > 0 ? cs[(row - 1) * H + i] : c0[(first + q * 4 + l) * H + i];
          y[l] = dh[row * H + i];
        }
      }
      const float4 g = y + back[q], tc = tanh(clamp(c, -30.0f, 30.0f));
      const float4 all = dc[q] + g * out * (1.0f - tc * tc);
      const float4 zi = all * what * in * (1.0f - in), zk = all * before * keep * (1.0f - keep), zw = all * in * (1.0f - what * what), zo = g * tc * out * (1.0f - out);
      dc[q] = all * keep;
      d[i * Q + q] = zi;
      d[(H + i) * Q + q] = zk;
      d[(2 * H + i) * Q + q] = zw;
      d[(3 * H + i) * Q + q] = zo;
      for (uint l = 0; l < 4; ++l)
        if (on[l]) {
          device float* zr = dz + uint(s[q * 4 + l].x + t) * 4 * H + i;
          zr[0] = zi[l];
          zr[H] = zk[l];
          zr[2 * H] = zw[l];
          zr[3 * H] = zo[l];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 a[Q];
    for (uint q = 0; q < Q; ++q)
      a[q] = float4(0.0f);
    for (uint k = 0; k < 4 * H; ++k) {
      const float v = wi[k];
      for (uint q = 0; q < Q; ++q)
        a[q] = fma(float4(v), d[k * Q + q], a[q]);
    }
    for (uint q = 0; q < Q; ++q)
      back[q] = a[q];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
"""
_lib: dict = {}  # cells -> the compiled programs


def available(device, w: int) -> bool:
    if torch.device(device).type != "mps" or w > WIDEST or w % 4 or os.environ.get("ALLEN_METAL_LSTM", "1") == "0" or not hasattr(torch.mps, "compile_shader"):
        return False
    return all(getattr(_metal(w), f).max_threads_per_threadgroup >= w for f in ("lstm_forward", "lstm_backward"))  # the chip's own word for these programs: one thread a cell


def layout(length: np.ndarray, even: int = 1024) -> dict[str, np.ndarray]:
    """length (N,): how many time steps each sequence needs (0: none). -> order (N,): longest first; seq (N, 2): first row and length, in that order; first (N,): first row of
    sequence n as the caller counts them; step, who (M,): what lies in every row. M is a multiple of `even` (few different sizes): the rows after the last one belong to no
    sequence."""
    order = np.argsort(-length, kind="stable")
    ln = length[order]
    start = np.concatenate([[0], np.cumsum(ln)[:-1]]).astype(np.int64)
    first = np.empty(len(ln), np.int64)
    first[order] = start
    who = np.repeat(order, ln)
    step = np.arange(len(who)) - np.repeat(start, ln)
    more = -len(who) % even
    return dict(order=order, seq=np.stack([start, ln], 1).astype(np.int64), first=first, step=np.pad(step, (0, more), "edge"), who=np.pad(who, (0, more), "edge"), used=len(who))


def _loop_forward(z, w, h0, c0, seq):
    """What lstm_forward does, one sequence and step after the other."""
    H, gates, hs, cs = w.shape[1], torch.zeros_like(z), z.new_zeros(len(z), w.shape[1]), z.new_zeros(len(z), w.shape[1])
    for n, (a, ln) in enumerate(seq.tolist()):
        h, c = h0[n], c0[n]
        for r in range(a, a + ln):
            i, f, g, o = (z[r] + w @ h).split(H)
            i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
            c = f * c + i * g
            h = o * torch.tanh(c)
            gates[r], hs[r], cs[r] = torch.cat([i, f, g, o]), h, c
    return gates, hs, cs


def _loop_backward(dh, w, c0, seq, gates, cs):
    H, dz = w.shape[1], torch.zeros_like(gates)
    for n, (a, ln) in enumerate(seq.tolist()):
        back, dc = torch.zeros_like(c0[n]), torch.zeros_like(c0[n])
        for r in range(a + ln - 1, a - 1, -1):
            i, f, g, o = gates[r].split(H)
            y, tc = dh[r] + back, torch.tanh(cs[r])
            dc = dc + y * o * (1 - tc * tc)
            dz[r] = torch.cat([dc * g * i * (1 - i), dc * (cs[r - 1] if r > a else c0[n]) * f * (1 - f), dc * i * (1 - g * g), y * tc * o * (1 - o)])
            dc, back = dc * f, w.T @ dz[r]
    return dz


def _metal(H: int):
    if H not in _lib:
        _lib[H] = torch.mps.compile_shader(SOURCE.replace("CELLS", str(H)).replace("QUADS", str(side(H) // 4)))
    return _lib[H]


def _forward(z, w, h0, c0, seq):
    if z.device.type != "mps":
        return _loop_forward(z, w, h0, c0, seq)
    H, N = w.shape[1], len(seq)
    gates, hs, cs = torch.zeros_like(z), z.new_zeros(len(z), H), z.new_zeros(len(z), H)
    _metal(H).lstm_forward(z, w, h0, c0, seq, gates, hs, cs, N, threads=(H, -(-N // side(H))), group_size=(H, 1))
    return gates, hs, cs


def _backward(dh, w, c0, seq, gates, cs):
    if dh.device.type != "mps":
        return _loop_backward(dh, w, c0, seq, gates, cs)
    H, N = w.shape[1], len(seq)
    dz = torch.zeros_like(gates)
    _metal(H).lstm_backward(dh, w.t().contiguous(), c0, seq, gates, cs, dz, N, threads=(H, -(-N // side(H))), group_size=(H, 1))
    return dz


class _Run(torch.autograd.Function):
    @staticmethod
    def forward(ctx, now, x, wi, wr, bi, br, h0, c0, seq, prev, at):
        """x (M, inputs), h0 and c0 (N, H) in the order of seq, prev (M,): the row before each, or M + n where sequence n begins -> h (M, H).
        now (..., inputs), at (...): the rows of x that want a gradient, and which ones they are; only they get one. Most rows of learning are play of long ago that wants none."""
        z = torch.addmm(bi + br, x, wi.t())
        gates, h, c = _forward(z, wr, h0, c0, seq)
        ctx.save_for_backward(x, wi, wr, h0, c0, seq, prev, at, gates, h, c)
        return h

    @staticmethod
    def backward(ctx, dh):
        x, wi, wr, h0, c0, seq, prev, at, gates, h, c = ctx.saved_tensors
        dz = _backward(dh.contiguous(), wr, c0, seq, gates, c)  # nought in the rows that only fill up
        db = dz.sum(0)
        dx = None
        if ctx.needs_input_grad[0]:
            dx = dz @ wi if at is None else (dz[at.reshape(-1)] @ wi).reshape(*at.shape, -1)
        return (dx, None, dz.t() @ x, dz.t() @ torch.cat([h, h0])[prev], db, db, None, None, None, None, None)


def run(lstm: torch.nn.LSTM, x: torch.Tensor, h0: torch.Tensor, c0: torch.Tensor, seq: torch.Tensor, prev: torch.Tensor, now: torch.Tensor | None = None,
        at: torch.Tensor | None = None) -> torch.Tensor:
    """All sequences of a `layout`: x (M, inputs) its rows, h0 and c0 (N, H) already in its order -> what the LSTM says in every row. now, at: only these rows of x get a gradient."""
    return _Run.apply(x if at is None else now, x.detach(), lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0, lstm.bias_hh_l0, h0.contiguous(), c0.contiguous(), seq, prev, at)


def before(lay: dict[str, np.ndarray]) -> np.ndarray:
    """prev for `run`: the row that holds the h each row starts from."""
    M = len(lay["step"])
    rank = np.empty(len(lay["order"]), np.int64)
    rank[lay["order"]] = np.arange(len(rank))
    return np.where(lay["step"] == 0, M + rank[lay["who"]], np.arange(M) - 1)
