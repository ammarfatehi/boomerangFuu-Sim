"""The LSTM of the learning step as one job for Apple's graphics chip (Speed 8).

torch's own LSTM on MPS sends two small jobs for every time step, forward and backward, each waiting for the one before: about 1,000 a step of learning. Alone on the chip
that is fine (14.5 ms against 11.5 here), but beside other trainings every one of them can wait in line (33 to 47 ms against 22 to 28). It also runs every sequence to the length
of the longest, though in real play only a third of those time steps belong to a round. Here all rows that
count lie one after the other (sequence by sequence), the input part of the gates and the gradients of the weights are one matrix product each over all of them, and only
what must go step by step (h -> gates -> h) is a program of its own: one job forward, one backward. Eight sequences of similar length (four of a net with more than 256
cells) share a threadgroup, thread i does cell i of all of them, and a group stops when its longest sequence ends. The same sums as nn.LSTM (weights, gate order, gradients), in another order: other last digits.

`run` is for one layer, one direction, batch-second, without dropout. `reference` does the same with plain torch, on any device, slowly: the tests compare both with nn.LSTM.
ALLEN_METAL_LSTM=0: torch's own. ALLEN_LSTM_UNIT=0: without the matrix unit (`unit`).
What goes into the products of the big nets is rounded to 16 bits first (about the fourth digit), the sums and everything the cells keep stay at 32: the matrix unit is about three times as fast then
(Speed 43, Allen's yes of 2027-01-01). ALLEN_LSTM_HALF=0: 32 bits everywhere."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

WIDEST = 512  # cells
HALF = os.environ.get("ALLEN_LSTM_HALF", "1") != "0"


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

# Speed 31: the same loops with Apple's matrix unit (Metal 4, MetalPerformancePrimitives) for h -> gates and back, always eight sequences in a group. It adds up in the order of the
# programs above, so the bits are the same. LOCAL: the products of all four gates in the group's own memory (up to 204 cells). Else they stay in the registers of the threads, gate by gate,
# and only h lies in that memory (up to 1024 cells).
UNIT = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
constant constexpr int H = CELLS, S = 8, G = GROUPS, T = 32 * G, MINE = (S * H + T - 1) / T;

// One cell, one step: a = what the cells before say to its four gates. -> h
static float ahead(float4 a, thread float& c, int row, int i, device const float* z, device float* gates, device float* hs, device float* cs) {
  device const float* zr = z + row * 4 * H + i;
  const float in = 1.0f / (1.0f + exp(-(a[0] + zr[0]))), keep = 1.0f / (1.0f + exp(-(a[1] + zr[H]))), what = tanh(clamp(a[2] + zr[2 * H], -30.0f, 30.0f)), out = 1.0f / (1.0f + exp(-(a[3] + zr[3 * H])));
  c = keep * c + in * what;
  const float h = out * tanh(clamp(c, -30.0f, 30.0f));
  device float* gr = gates + row * 4 * H + i;
  gr[0] = in; gr[H] = keep; gr[2 * H] = what; gr[3 * H] = out;
  hs[row * H + i] = h; cs[row * H + i] = c;
  return h;
}

// The same backwards: y = what comes back to this h from the step after, before = the cell one step earlier. -> the gradient of the four gates
static float4 back(float y, thread float& dc, float before, int row, int i, device const float* dh, device const float* gates, device const float* cs, device float* dz) {
  device const float* gr = gates + row * 4 * H + i;
  const float in = gr[0], keep = gr[H], what = gr[2 * H], out = gr[3 * H], g = dh[row * H + i] + y, tc = tanh(clamp(cs[row * H + i], -30.0f, 30.0f)), all = dc + g * out * (1.0f - tc * tc);
  const float4 d(all * what * in * (1.0f - in), all * before * keep * (1.0f - keep), all * in * (1.0f - what * what), g * tc * out * (1.0f - out));
  dc = all * keep;
  device float* zr = dz + row * 4 * H + i;
  zr[0] = d[0]; zr[H] = d[1]; zr[2 * H] = d[2]; zr[3 * H] = d[3];
  return d;
}

#define WAIT threadgroup_barrier(mem_flags::mem_threadgroup)
#define HEAD_ const int me = thread_, N = count, first = group.y * S; int2 s[S]; for (int n = 0; n < S; ++n) s[n] = first + n < N ? int2(seq[first + n]) : int2(0);
#define FORWARD kernel void lstm_forward(device const float* z [[buffer(0)]], device float* w [[buffer(1)]], device const float* h0 [[buffer(2)]], device const float* c0 [[buffer(3)]], \\
  device const long2* seq [[buffer(4)]], device float* gates [[buffer(5)]], device float* hs [[buffer(6)]], device float* cs [[buffer(7)]], constant long& count [[buffer(8)]], \\
  uint2 group [[threadgroup_position_in_grid]], uint thread_ [[thread_index_in_threadgroup]])
#define BACKWARD kernel void lstm_backward(device const float* dh [[buffer(0)]], device float* w [[buffer(1)]], device const float* c0 [[buffer(2)]], device const long2* seq [[buffer(3)]], \\
  device const float* gates [[buffer(4)]], device const float* cs [[buffer(5)]], device float* dz [[buffer(6)]], constant long& count [[buffer(7)]], \\
  uint2 group [[threadgroup_position_in_grid]], uint thread_ [[thread_index_in_threadgroup]])

#if LOCAL
#define EACH for (int j = me, m = 0, n = me / H, i = me % H; j < S * H; j += T, ++m, n = j / H, i = j % H)
typedef tensor<device float, extents<int, H, 4 * H>, tensor_inline> Weights;

FORWARD {
  threadgroup float held[S * H], a[S * 4 * H];
  HEAD_
  float c[MINE];
  EACH { c[m] = first + n < N ? c0[(first + n) * H + i] : 0.0f; held[j] = first + n < N ? h0[(first + n) * H + i] : 0.0f; }
  WAIT;
  tensor<threadgroup float, extents<int, H, S>, tensor_inline> A(held, extents<int, H, S>());
  tensor<threadgroup float, extents<int, 4 * H, S>, tensor_inline> R(a, extents<int, 4 * H, S>());
  Weights W(w, extents<int, H, 4 * H>());
  constexpr auto how = matmul2d_descriptor(S, 4 * H, H, false, true, false);
  matmul2d<how, execution_simdgroups<G>> times;
  for (int t = 0; t < s[0].y; ++t) {  // the longest is first
    times.run(A, W, R);
    WAIT;
    EACH if (t < s[n].y) {
      threadgroup const float* ar = a + n * 4 * H + i;
      held[j] = ahead(float4(ar[0], ar[H], ar[2 * H], ar[3 * H]), c[m], s[n].x + t, i, z, gates, hs, cs);
    }
    WAIT;
  }
}

BACKWARD {
  threadgroup float y[S * H], d[S * 4 * H];
  HEAD_
  float dc[MINE];
  EACH { dc[m] = y[j] = 0.0f; d[n * 4 * H + i] = d[(n * 4 + 1) * H + i] = d[(n * 4 + 2) * H + i] = d[(n * 4 + 3) * H + i] = 0.0f; }
  WAIT;
  tensor<threadgroup float, extents<int, 4 * H, S>, tensor_inline> A(d, extents<int, 4 * H, S>());
  tensor<threadgroup float, extents<int, H, S>, tensor_inline> R(y, extents<int, H, S>());
  Weights W(w, extents<int, H, 4 * H>());
  constexpr auto how = matmul2d_descriptor(S, H, 4 * H, false, false, false);
  matmul2d<how, execution_simdgroups<G>> times;
  for (int t = s[0].y - 1; t >= 0; --t) {
    EACH if (t < s[n].y) {
      const int row = s[n].x + t;
      const float4 g = back(y[j], dc[m], t > 0 ? cs[(row - 1) * H + i] : c0[(first + n) * H + i], row, i, dh, gates, cs, dz);
      threadgroup float* dr = d + n * 4 * H + i;
      dr[0] = g[0]; dr[H] = g[1]; dr[2 * H] = g[2]; dr[3 * H] = g[3];
    }
    WAIT;
    if (t == 0) break;
    times.run(A, W, R);
    WAIT;
  }
}
#else
typedef tensor<threadgroup float, extents<int, H, S>, tensor_inline> Near;
typedef tensor<device float, extents<int, H, H>, tensor_inline> Weights;
#define EACH _Pragma("clang loop unroll(full)") for (ushort k = 0; k < like.get_capacity(); ++k) if (like.is_valid_element(k))
#define WHO const auto at = like.get_multidimensional_index(k); const int i = at[0], n = at[1];
#define OWN times.template get_destination_cooperative_tensor<Near, Weights, float>()
#define GATES Weights W0(w, extents<int, H, H>()), W1(w + H * H, extents<int, H, H>()), W2(w + 2 * H * H, extents<int, H, H>()), W3(w + 3 * H * H, extents<int, H, H>());

FORWARD {
  threadgroup float held[S * H];
  HEAD_
  constexpr auto how = matmul2d_descriptor(S, H, H, false, true, false);
  matmul2d<how, execution_simdgroups<G>> times;
  auto like = OWN; auto a0 = OWN; auto a1 = OWN; auto a2 = OWN; auto a3 = OWN; auto cell = OWN;
  EACH { WHO cell[k] = first + n < N ? c0[(first + n) * H + i] : 0.0f; held[n * H + i] = first + n < N ? h0[(first + n) * H + i] : 0.0f; }
  WAIT;
  Near A(held, extents<int, H, S>());
  GATES
  for (int t = 0; t < s[0].y; ++t) {
    times.run(A, W0, a0); times.run(A, W1, a1); times.run(A, W2, a2); times.run(A, W3, a3);
    WAIT;
    EACH { WHO if (t < s[n].y) { float c = cell[k]; held[n * H + i] = ahead(float4(a0[k], a1[k], a2[k], a3[k]), c, s[n].x + t, i, z, gates, hs, cs); cell[k] = c; } }
    WAIT;
  }
}

BACKWARD {
  threadgroup float d[S * H];
  HEAD_
  constexpr auto how = matmul2d_descriptor(S, H, H, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<how, execution_simdgroups<G>> times;
  auto like = OWN; auto g0 = OWN; auto g1 = OWN; auto g2 = OWN; auto g3 = OWN; auto dc = OWN; auto y = OWN;
  EACH { g0[k] = 0.0f; g1[k] = 0.0f; g2[k] = 0.0f; g3[k] = 0.0f; dc[k] = 0.0f; y[k] = 0.0f; }
  Near A(d, extents<int, H, S>());
  GATES
#define ADD(g, W) WAIT; EACH { WHO d[n * H + i] = g[k]; } WAIT; times.run(A, W, y);
  for (int t = s[0].y - 1; t >= 0; --t) {
    EACH {
      WHO
      if (t < s[n].y) {
        const int row = s[n].x + t;
        float c = dc[k];
        const float4 g = back(y[k], c, t > 0 ? cs[(row - 1) * H + i] : c0[(first + n) * H + i], row, i, dh, gates, cs, dz);
        dc[k] = c; g0[k] = g[0]; g1[k] = g[1]; g2[k] = g[2]; g3[k] = g[3];
      }
      y[k] = 0.0f;
    }
    if (t == 0) break;
    ADD(g0, W0) ADD(g1, W1) ADD(g2, W2) ADD(g3, W3)
  }
}
#endif
"""
# 16-bit numbers in the products: h and the gradient of the gates on their way to the other cells, the weights, and z as the product of the inputs left it, without the bias, which comes
# by itself. (what it says at 32 bits, at 16)
HALVES = (("threadgroup float held[S * H];\n  HEAD_\n  constexpr", "threadgroup half held[S * H];\n  HEAD_\n  constexpr"), ("threadgroup float d[S * H];", "threadgroup half d[S * H];"),
          ("typedef tensor<threadgroup float, extents<int, H, S>, tensor_inline> Near;", "typedef tensor<threadgroup half, extents<int, H, S>, tensor_inline> Near;"),
          ("typedef tensor<device float, extents<int, H, H>, tensor_inline> Weights;", "typedef tensor<device half, extents<int, H, H>, tensor_inline> Weights;"),
          ("d[n * H + i] = g[k];", "d[n * H + i] = half(clamp(g[k], -6e4f, 6e4f));"), ("held[n * H + i] = first + n < N ? h0[(first + n) * H + i] : 0.0f;", "held[n * H + i] = half(first + n < N ? h0[(first + n) * H + i] : 0.0f);"),
          ("held[n * H + i] = ahead(", "held[n * H + i] = (half)ahead("), ("device float* w [[buffer(1)]]", "device half* w [[buffer(1)]]"), ("s[n].x + t, i, z, gates", "s[n].x + t, i, z, b, gates"),
          ("device const float* z [[buffer(0)]]", "device const half* z [[buffer(0)]]"), ("int row, int i, device const float* z,", "int row, int i, device const half* z, device const float* b,"),
          ("constant long& count [[buffer(8)]], \\", "constant long& count [[buffer(8)]], device const float* b [[buffer(9)]], \\"),
          ("device const float* zr = z + row * 4 * H + i;", "device const half* zr = z + row * 4 * H + i;\n  a += float4(b[i], b[H + i], b[2 * H + i], b[3 * H + i]);"))
# The gradient of the gates (rows, W) for a 16-bit product: the largest number and the sum of every column, 64 rows at a time; then each column at its own scale
COLUMNS = """
#include <metal_stdlib>
using namespace metal;
kernel void look(device const float* d [[buffer(0)]], device float* to [[buffer(1)]], constant long2& s [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  const uint W = s.x, end = min(uint(s.y), (at.y + 1) * 64);
  float top = 0.0f, sum = 0.0f;
  for (uint r = at.y * 64; r < end; ++r) { const float v = d[r * W + at.x]; top = max(top, fabs(v)); sum += v; }
  to[2 * at.y * W + at.x] = top; to[(2 * at.y + 1) * W + at.x] = sum;
}
kernel void shrink(device const float* d [[buffer(0)]], device const float* by [[buffer(1)]], device half* to [[buffer(2)]], constant long2& s [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
  to[at.y * s.x + at.x] = half(d[at.y * s.x + at.x] * by[at.x]);
}
"""
_lib: dict = {}  # cells -> the compiled programs
_units: dict = {}  # cells, 16 bits? -> (the programs with the matrix unit, threads of a group, 16 bits?), or None


def available(device, w: int) -> bool:
    """Whether `run` has programs of its own for this device. On an NVIDIA card: cuda_lstm.py."""
    if torch.device(device).type == "cuda":
        from allen_bot import cuda_lstm
        return cuda_lstm.available(w)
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


def unit(H: int, half: bool = False):
    """The programs with the matrix unit, if this chip and system have it and they say the same as those without: one of the sizes tried for them gave wrong numbers (2 x 32 threads, 128 cells),
    so each is held against the plain programs once before it is used. half: with 16-bit numbers in the products; those exist for the big nets only."""
    if (H, half) not in _units:
        _units[H, half] = None
        if H % 16 == 0 and os.environ.get("ALLEN_LSTM_UNIT", "1") != "0":
            local = 5 * 8 * H * 4 <= 32768 and not half
            groups = 32 if local else 16
            try:
                text = UNIT
                for a, b in HALVES if half else ():
                    assert a in text, a
                    text = text.replace(a, b)
                lib = torch.mps.compile_shader(text.replace("CELLS", str(H)).replace("GROUPS", str(groups)).replace("LOCAL", str(int(local))))
                if min(lib.lstm_forward.max_threads_per_threadgroup, lib.lstm_backward.max_threads_per_threadgroup) < 32 * groups:
                    raise RuntimeError("too few threads")
                apart = _apart(H, (lib, 32 * groups, half))
                if not apart <= (2e-3 if half else 1e-5):
                    raise RuntimeError(f"it is off by {apart:.1e}")
                _units[H, half] = lib, 32 * groups, half
            except (RuntimeError, SyntaxError) as e:
                print(f"LSTM of {H} without {'16 bits' if half else 'the matrix unit'}, slower: {str(e).strip().splitlines()[0][:200]}", file=sys.stderr, flush=True)
    return _units[H, half]


def _apart(H: int, lib) -> float:
    """How far the programs in `lib` are from the plain ones, as a share of the largest number: sequences of 0 to 40 steps, the last group not full"""
    g, r = torch.Generator().manual_seed(H), np.random.default_rng(H)
    ln = np.sort(r.integers(0, 41, 21))[::-1]
    lay = layout(np.ascontiguousarray(ln), 64)
    seq, M, N = torch.from_numpy(lay["seq"]).to("mps"), len(lay["who"]), len(ln)
    rand = lambda *s, k=1.0: (torch.randn(*s, generator=g) * k).to("mps")
    z, w, h0, c0, dh = rand(M, 4 * H), rand(4 * H, H, k=H ** -0.5), rand(N, H), rand(N, H), rand(M, H)
    plain, ours = ((a := _steps(p, z, w, h0, c0, seq), _steps_back(p, dh, w, c0, seq, a[0], a[2])) for p in (None, lib))
    n = lay["used"]  # the rows behind them only fill up: nobody writes their gates
    return max(float((x[:n] - y[:n]).abs().max() / x[:n].abs().max()) for x, y in zip((*plain[0], plain[1]), (*ours[0], ours[1])))


def _steps(lib, z, w, h0, c0, seq, b=None):
    """b: the bias, if it is not in z yet (16 bits)"""
    H, N = w.shape[1], len(seq)
    gates, hs, cs = torch.empty_like(z, dtype=w.dtype), w.new_zeros(len(z), H), w.new_zeros(len(z), H)  # nobody reads the gates of rows that only fill up
    lib, threads, half, wide = (*lib, 8) if lib else (_metal(H), H, False, side(H))
    more = (w.new_zeros(4 * H) if b is None else b,) if half else ()
    lib.lstm_forward(z.half() if half else z, w.half() if half else w, h0, c0, seq, gates, hs, cs, N, *more, threads=(threads, -(-N // wide)), group_size=(threads, 1))
    return gates, hs, cs


def _steps_back(lib, dh, w, c0, seq, gates, cs):
    H, N = w.shape[1], len(seq)
    dz = torch.zeros_like(gates)
    w = w if lib else w.t().contiguous()
    lib, threads, half, wide = (*lib, 8) if lib else (_metal(H), H, False, side(H))
    if half:  # brought to where 16 bits reach furthest: 1,000 down to 1e-7 and less; a gradient that grows on its way back stops at 60,000
        far = 1e3 / dh.abs().amax().clamp_min(1e-30)
        dh, w = dh * far, w.half()
    lib.lstm_backward(dh, w, c0, seq, gates, cs, dz, N, threads=(threads, -(-N // wide)), group_size=(threads, 1))
    return dz.div_(far) if half else dz


def _half(w: torch.Tensor):
    """The programs with 16-bit products, if they are wanted and there are any for this net"""
    return unit(w.shape[1], True) if HALF and w.device.type == "mps" and w.shape[1] > 256 else None


def _grads(dz: torch.Tensor, *by: torch.Tensor) -> list[torch.Tensor]:
    """dz' @ x for every x, in 16 bits, and dz added up. Each gate of a cell at a scale of its own: some get a millionth of what others do, and Adam makes as much of theirs"""
    if "columns" not in _lib:
        _lib["columns"] = torch.mps.compile_shader(COLUMNS)
    M, W = dz.shape
    look, d = dz.new_empty(-(-M // 64), 2, W), torch.empty_like(dz, dtype=torch.float16)
    _lib["columns"].look(dz, look, (W, M), threads=(W, len(look)))
    far = .25 / look[:, 0].amax(0).clamp_min(1e-30)
    _lib["columns"].shrink(dz, far, d, (W, M), threads=(W, M))
    return [*((d.t() @ x).float().div_(far[:, None]) for x in by), look[:, 1].sum(0)]


def _forward(z, w, h0, c0, seq, steps=None, b=None):
    if z.device.type == "cuda":
        from allen_bot import cuda_lstm
        return cuda_lstm.forward(z, w, h0, c0, seq, steps)
    return _steps(_half(w) or unit(w.shape[1]), z, w.contiguous(), h0, c0, seq, b) if z.device.type == "mps" else _loop_forward(z, w, h0, c0, seq)


def _backward(dh, w, c0, seq, gates, cs, steps=None):
    if dh.device.type == "cuda":
        from allen_bot import cuda_lstm
        return cuda_lstm.backward(dh, w, c0, seq, gates, cs, steps)
    return _steps_back(_half(w) or unit(w.shape[1]), dh, w.contiguous(), c0, seq, gates, cs) if dh.device.type == "mps" else _loop_backward(dh, w, c0, seq, gates, cs)


class _Run(torch.autograd.Function):
    @staticmethod
    def forward(ctx, now, x, wi, wr, bi, br, h0, c0, seq, prev, at, steps):
        """x (M, inputs), h0 and c0 (N, H) in the order of seq, prev (M,): the row before each, or M + n where sequence n begins -> h (M, H).
        now (..., inputs), at (...): the rows of x that want a gradient, and which ones they are; only they get one. Most rows of learning are play of long ago that wants none."""
        b = bi + br if _half(wr) else None
        x = x if b is None else x.half()
        z = torch.addmm(bi + br, x, wi.t()) if b is None else x @ wi.half().t()
        gates, h, c = _forward(z, wr, h0, c0, seq, steps, b)
        ctx.steps = steps
        ctx.save_for_backward(x, wi, wr, h0, c0, seq, prev, at, gates, h, c)
        return h

    @staticmethod
    def backward(ctx, dh):
        x, wi, wr, h0, c0, seq, prev, at, gates, h, c = ctx.saved_tensors
        dz = _backward(dh.contiguous(), wr, c0, seq, gates, c, ctx.steps)  # nought in the rows that only fill up
        dx = None
        if ctx.needs_input_grad[0]:
            dx = dz @ wi if at is None else (dz[at.reshape(-1)] @ wi).reshape(*at.shape, -1)
        was = torch.cat([h, h0])
        gi, gr, db = _grads(dz, x, was.half()[prev]) if x.dtype == torch.float16 else (dz.t() @ x, dz.t() @ was[prev], dz.sum(0))
        return (dx, None, gi, gr, db, db, None, None, None, None, None, None)


def run(lstm: torch.nn.LSTM, x: torch.Tensor, h0: torch.Tensor, c0: torch.Tensor, seq: torch.Tensor, prev: torch.Tensor, now: torch.Tensor | None = None,
        at: torch.Tensor | None = None, steps: int | None = None) -> torch.Tensor:
    """All sequences of a `layout`: x (M, inputs) its rows, h0 and c0 (N, H) already in its order -> what the LSTM says in every row. now, at: only these rows of x get a gradient.
    steps: no sequence is longer than this (cuda_lstm.forward)."""
    return _Run.apply(x if at is None else now, x.detach(), lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0, lstm.bias_hh_l0, h0.contiguous(), c0.contiguous(), seq, prev, at, steps)


def before(lay: dict[str, np.ndarray]) -> np.ndarray:
    """prev for `run`: the row that holds the h each row starts from."""
    M = len(lay["step"])
    rank = np.empty(len(lay["order"]), np.int64)
    rank[lay["order"]] = np.arange(len(rank))
    return np.where(lay["step"] == 0, M + rank[lay["who"]], np.arange(M) - 1)
