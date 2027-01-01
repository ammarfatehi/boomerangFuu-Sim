"""The two picture layers of the map (policy.GridEncoder) as one job forward and one backward for Apple's graphics chip (Speed 31).

torch does them in some ten jobs, and each takes the whole picture between the layers (22 MB for 1,536 rows) out of the memory and puts it back; the gradient of the first layer's
weights alone took five times as long as its forward pass. Here a threadgroup does a few rows, one after the other, and everything between the layers stays in its own memory. The same
sums as torch's, in another order: other last digits. Only for inputs that want no gradient, as the pictures never do.

ALLEN_METAL_PICTURES=0: torch's own."""
from __future__ import annotations

import os

import torch
import torch.nn as nn

SOURCE = """
#include <metal_stdlib>
using namespace metal;
// C pictures of SIDE x SIDE -> M of A x A (stride SA) -> O of K x K (stride SB); 3 x 3 windows, one row of zeros around
constant constexpr int C = IN, M = MID, O = OUT, SIDE = SIDE_, SA = STRIDE1, A = (SIDE + SA - 1) / SA, SB = STRIDE2, K = (A + SB - 1) / SB, M4 = M / 4, O4 = O / 4;
constant constexpr int PX = SIDE + 2, PA = A + 2, T = THREADS, B = ROWS;
#define MINE(j, n) for (int j = me; j < (n); j += T)
#define WAIT threadgroup_barrier(mem_flags::mem_threadgroup)

// w1: (3, 3, C, M), w2: (3, 3, M, O). mid: (rows, A * A, M) after the ReLU, y: (rows, O, K, K) after the ReLU
kernel void forward(device const float* x [[buffer(0)]], device const float4* w1 [[buffer(1)]], device const float4* b1 [[buffer(2)]], device const float4* w2 [[buffer(3)]],
                    device const float4* b2 [[buffer(4)]], device float4* mid [[buffer(5)]], device float* y [[buffer(6)]], constant long& N [[buffer(7)]],
                    uint2 group [[threadgroup_position_in_grid]], uint thread_ [[thread_index_in_threadgroup]]) {
  const int me = thread_;
  threadgroup float p[PX * PX * C];
  threadgroup float4 a[PA * PA * M4];
  MINE(j, PX * PX * C) p[j] = 0.0f;
  MINE(j, PA * PA * M4) a[j] = 0.0f;
  for (int n = group.y * B; n < min(int(group.y + 1) * B, int(N)); ++n) {
    WAIT;
    MINE(j, C * SIDE * SIDE) { const int c = j / (SIDE * SIDE), q = j % (SIDE * SIDE); p[((q / SIDE + 1) * PX + q % SIDE + 1) * C + c] = x[n * C * SIDE * SIDE + j]; }
    WAIT;
    MINE(j, A * A) {
      const int r = j / A, s = j % A;
      float4 h[M4];
      for (int m = 0; m < M4; ++m) h[m] = b1[m];
      for (int k = 0; k < 9; ++k) {
        threadgroup const float* v = p + ((r * SA + k / 3) * PX + s * SA + k % 3) * C;
        for (int c = 0; c < C; ++c)
          for (int m = 0; m < M4; ++m) h[m] = fma(w1[(k * C + c) * M4 + m], float4(v[c]), h[m]);
      }
      for (int m = 0; m < M4; ++m) { h[m] = max(h[m], 0.0f); a[((r + 1) * PA + s + 1) * M4 + m] = h[m]; mid[(n * A * A + j) * M4 + m] = h[m]; }
    }
    WAIT;
    MINE(j, K * K * O4) {
      const int o = j % O4, q = j / O4, r = q / K, s = q % K;
      float4 h = b2[o];
      for (int k = 0; k < 9; ++k) {
        threadgroup const float4* v = a + ((r * SB + k / 3) * PA + s * SB + k % 3) * M4;
        for (int m = 0; m < M4; ++m) {
          const float4 u = v[m];
          for (int l = 0; l < 4; ++l) h = fma(w2[(k * M + m * 4 + l) * O4 + o], float4(u[l]), h);
        }
      }
      h = max(h, 0.0f);
      for (int l = 0; l < 4; ++l) y[(n * O + o * 4 + l) * K * K + q] = h[l];
    }
  }
}

// dy: the gradient of y. w2t: (3, 3, O, M). d1, e1, d2, e2: the gradients of w1, b1, w2, b2, one of each a group, to be added up
kernel void backward(device const float* dy [[buffer(0)]], device const float* y [[buffer(1)]], device const float4* mid [[buffer(2)]], device const float* x [[buffer(3)]],
                     device const float4* w2t [[buffer(4)]], device float4* d1 [[buffer(5)]], device float4* e1 [[buffer(6)]], device float4* d2 [[buffer(7)]], device float4* e2 [[buffer(8)]],
                     constant long& N [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]], uint thread_ [[thread_index_in_threadgroup]]) {
  const int me = thread_;
  constexpr int SPARE = K * K * O4 > (PX * PX * C + 3) / 4 ? K * K * O4 : (PX * PX * C + 3) / 4, FIRST = PA * PA * M4 > 2 * T ? PA * PA * M4 : 2 * T;
  threadgroup float4 a[FIRST], spare[SPARE];
  threadgroup float4* g = spare;
  threadgroup float* p = (threadgroup float*)spare;
  constexpr int L1 = (9 * C * M4 + T - 1) / T, L2 = (9 * M4 * O4 + T - 1) / T;
  float4 s1[L1], s2[L2][4], t1 = 0.0f, t2 = 0.0f;  // thread i holds the same part of every sum for all rows
  for (int l = 0; l < L1; ++l) s1[l] = 0.0f;
  for (int l = 0; l < L2; ++l) for (int i = 0; i < 4; ++i) s2[l][i] = 0.0f;
  MINE(j, PA * PA * M4) a[j] = 0.0f;
  for (int n = group.y * B; n < min(int(group.y + 1) * B, int(N)); ++n) {
    WAIT;
    MINE(j, A * A * M4) { const int q = j / M4; a[((q / A + 1) * PA + q % A + 1) * M4 + j % M4] = mid[n * A * A * M4 + j]; }
    MINE(j, K * K * O4) {
      const int o = j % O4, q = j / O4;
      float4 v;
      for (int l = 0; l < 4; ++l) { const int at = (n * O + o * 4 + l) * K * K + q; v[l] = y[at] > 0.0f ? dy[at] : 0.0f; }
      g[j] = v; t2 += v;
    }
    WAIT;
    for (int j = me, l = 0; j < 9 * M4 * O4; j += T, ++l) {  // the second layer's weights
      const int o = j % O4, m = j / O4 % M4, k = j / (O4 * M4);
      float4 q0 = s2[l][0], q1 = s2[l][1], q2 = s2[l][2], q3 = s2[l][3];
      for (int r = 0; r < K; ++r)
        for (int s = 0; s < K; ++s) {
          const float4 v = a[((r * SB + k / 3) * PA + s * SB + k % 3) * M4 + m], u = g[(r * K + s) * O4 + o];
          q0 = fma(float4(v.x), u, q0); q1 = fma(float4(v.y), u, q1); q2 = fma(float4(v.z), u, q2); q3 = fma(float4(v.w), u, q3);
        }
      s2[l][0] = q0; s2[l][1] = q1; s2[l][2] = q2; s2[l][3] = q3;
    }
    WAIT;
    MINE(j, A * A * M4) {  // the gradient between the layers takes the place of the picture there
      const int m = j % M4, q = j / M4, r = q / A, s = q % A, at = ((r + 1) * PA + s + 1) * M4 + m;
      float4 h = 0.0f;
      for (int kr = (r + 1) % SB; kr < 3; kr += SB) {
        const int u = (r + 1 - kr) / SB;
        if (r + 1 < kr || u >= K) continue;
        for (int ks = (s + 1) % SB; ks < 3; ks += SB) {
          const int v = (s + 1 - ks) / SB;
          if (s + 1 < ks || v >= K) continue;
          device const float4* w = w2t + (kr * 3 + ks) * O * M4 + m;
          for (int o = 0; o < O4; ++o) {
            const float4 e = g[(u * K + v) * O4 + o];
            h = fma(w[(o * 4) * M4], float4(e.x), h); h = fma(w[(o * 4 + 1) * M4], float4(e.y), h); h = fma(w[(o * 4 + 2) * M4], float4(e.z), h); h = fma(w[(o * 4 + 3) * M4], float4(e.w), h);
          }
        }
      }
      h = select(float4(0.0f), h, a[at] > 0.0f);
      a[at] = h; t1 += h;
    }
    WAIT;
    MINE(j, PX * PX * C) p[j] = 0.0f;
    WAIT;
    MINE(j, C * SIDE * SIDE) { const int c = j / (SIDE * SIDE), q = j % (SIDE * SIDE); p[((q / SIDE + 1) * PX + q % SIDE + 1) * C + c] = x[n * C * SIDE * SIDE + j]; }
    WAIT;
    for (int j = me, l = 0; j < 9 * C * M4; j += T, ++l) {  // the first layer's weights
      const int m = j % M4, c = j / M4 % C, k = j / (M4 * C);
      float4 h = s1[l];
      for (int r = 0; r < A; ++r)
        for (int s = 0; s < A; ++s) h = fma(float4(p[((r * SA + k / 3) * PX + s * SA + k % 3) * C + c]), a[((r + 1) * PA + s + 1) * M4 + m], h);
      s1[l] = h;
    }
  }
  for (int j = me, l = 0; j < 9 * C * M4; j += T, ++l) d1[group.y * 9 * C * M4 + j] = s1[l];
  for (int j = me, l = 0; j < 9 * M4 * O4; j += T, ++l) for (int i = 0; i < 4; ++i) d2[((group.y * 9 * M4 + j / O4) * 4 + i) * O4 + j % O4] = s2[l][i];
  WAIT;
  a[me] = t1;  // T is a multiple of M4 and O4: thread i had the same channels every time
  a[T + me] = t2;
  WAIT;
  if (me < M4) { float4 h = 0.0f; for (int j = me; j < T; j += M4) h += a[j]; e1[group.y * M4 + me] = h; }
  if (me < O4) { float4 h = 0.0f; for (int j = me; j < T; j += O4) h += a[T + j]; e2[group.y * O4 + me] = h; }
}
"""


_lib: dict = {}  # sizes -> the compiled program
FORWARD, BACKWARD = (256, 8), (288, 16)  # threads of a group and rows it does; 288: a multiple of the quads of channels of both layers


def program(C: int, M: int, O: int, side: int, s1: int, s2: int, threads: int, rows: int):
    key = (C, M, O, side, s1, s2, threads, rows)
    if key not in _lib:
        src = SOURCE
        for a, b in (("SIDE_", side), ("STRIDE1", s1), ("STRIDE2", s2), ("THREADS", threads), ("ROWS", rows), ("= IN,", f"= {C},"), ("= MID,", f"= {M},"), ("= OUT,", f"= {O},")):
            src = src.replace(a, str(b))
        _lib[key] = torch.mps.compile_shader(src)
    return _lib[key]


def fits(net: nn.Sequential, x: torch.Tensor) -> bool:
    """Two layers of 3 x 3 with a ReLU behind each, on Apple's chip, and nobody wants the gradient of x. Not inside vmap (cardplay.Together: many nets at once), torch takes no Function there."""
    if x.device.type != "mps" or x.requires_grad or x.dtype != torch.float32 or not len(x) or os.environ.get("ALLEN_METAL_PICTURES", "1") == "0" or not hasattr(torch.mps, "compile_shader") \
            or torch._C._are_functorch_transforms_active():
        return False
    return len(net) == 4 and all(isinstance(c, nn.Conv2d) and c.kernel_size == (3, 3) and c.padding == (1, 1) and c.stride in ((1, 1), (2, 2)) and c.groups == 1 and c.dilation == (1, 1)
                                 and c.bias is not None and c.out_channels in (4, 8, 16, 32) for c in (net[0], net[2])) and all(isinstance(r, nn.ReLU) for r in (net[1], net[3]))


def run(net: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """net(x), for a net that `fits`. x: (rows, C, side, side)"""
    a, b = net[0], net[2]
    return _Run.apply(x.contiguous(), a.weight, a.bias, b.weight, b.bias, a.stride[0], b.stride[0])


class _Run(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, b1, w2, b2, s1, s2):
        N, C, side = x.shape[:3]
        M, O = len(b1), len(b2)
        A = (side + s1 - 1) // s1
        K = (A + s2 - 1) // s2
        mid, y = x.new_empty(N, A * A, M), x.new_empty(N, O, K, K)
        T, B = FORWARD
        program(C, M, O, side, s1, s2, T, B).forward(x, w1.permute(2, 3, 1, 0).contiguous(), b1, w2.permute(2, 3, 1, 0).contiguous(), b2, mid, y, N, threads=(T, -(-N // B)), group_size=(T, 1))
        ctx.save_for_backward(x, w2, mid, y)
        ctx.strides = s1, s2
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w2, mid, y = ctx.saved_tensors
        N, C, side = x.shape[:3]
        M, O = mid.shape[2], len(w2)
        T, B = BACKWARD
        G = -(-N // B)
        d1, e1, d2, e2 = x.new_empty(G, 3, 3, C, M), x.new_empty(G, M), x.new_empty(G, 3, 3, M, O), x.new_empty(G, O)
        program(C, M, O, side, *ctx.strides, T, B).backward(dy.contiguous(), y, mid, x, w2.permute(2, 3, 0, 1).contiguous(), d1, e1, d2, e2, N, threads=(T, G), group_size=(T, 1))
        return None, d1.sum(0).permute(3, 2, 0, 1), e1.sum(0), d2.sum(0).permute(3, 2, 0, 1), e2.sum(0), None, None
