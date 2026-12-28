"""One life, one model of worth (v5), on kernels that carry several lives at once. No body net, no correction term, no discount, every weight learnt at every turn.

    rho + q(s, a) = r + q(s', m(s'))        a, r, s' as lived; m the rule as it is now

q(s, a) is the whole later pay above the average rho after act a at s, when m is followed afterwards. The row is an answer for the act that was lived, so
rows of older rules need no correction. The actor climbs q(s, m(s)) at lived places; m = clip(v, -1, 1), with only pushes out of the box dropped.

Why. v1-v4 climbed dr^/da + dh/ds' * df^/da: a product of two learnt slopes. A body that fits its rows well still has poor slopes in the act
(WHAT_TEACHES_THE_SLOPES.md), and those lives flatten near 4,800 a thousand turns. Here the slope is taken from the one net whose errors are in units of pay.
What it does not do: count what an act will teach the agent's own later acts. Set by hand: act_std, gamma, learning rates, update counts, widths, batch.

Several lives (--lives) share kernels and nothing else: each computes, to the bit, what it would compute alone. Args that shape the kernels must be common to
them (total_timesteps, batch_size, widths); seed, act_std, gamma, learning rates, update counts and the clip are each life's own.
To change the rule, edit worth_loss, actor_loss, rule or lessons: plain torch, x (lives, rows, .); a net's slope needs no code of its own.
"""
import math
import os
import time
from dataclasses import dataclass, fields, replace

import numpy as np
import torch
import torch.nn as nn
import tyro
from torch.utils.tensorboard import SummaryWriter

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args:
    exp_name: str = "one_life_neural_v5_lives"
    seed: int = 1
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 20000
    act_std: float = 0.1
    batch_size: int = 256
    u_q: int = 8
    u_act: int = 4
    lr_q: float = 3e-4
    lr_rho: float = 3e-3
    gamma: float = 1.0
    lr_act: float = 3e-4
    max_grad_norm: float = 0.5
    q_width: int = 256
    act_width: int = 128
    compile: bool = True
    save_dir: str = "/var/tmp/oab/lead/one_life_neural_v5_lives"
    lives: tuple[str, ...] = ()
    """Several lives side by side; a turn of four takes 1.5 to 1.8 times a turn of one. Each is given by what it changes: --lives exp_name=a,gamma=0.99 exp_name=b,u_q=1,u_act=1
    A life without a save_dir of its own saves under save_dir with its exp_name added."""


def make_mlp(d_in: int, widths: tuple[int, ...], d_out: int, zero_last: bool = False, last_gain: float = 1.0):
    layers: list[nn.Module] = []
    prev = d_in
    for w in widths:
        lin = nn.Linear(prev, w)
        nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        layers.extend([lin, nn.LayerNorm(w), nn.SiLU()])
        prev = w
    out = nn.Linear(prev, d_out)
    if zero_last:
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
    else:
        nn.init.orthogonal_(out.weight, gain=last_gain)
        nn.init.zeros_(out.bias)
    layers.append(out)
    return nn.Sequential(*layers)


class WorthNet(nn.Module):
    """q(s, a)"""

    def __init__(self, obs_dim: int, act_dim: int, width: int):
        super().__init__()
        self.net = make_mlp(obs_dim + act_dim, (width, width, width), 1, zero_last=True)


class ActorNet(nn.Module):
    """Deterministic actor m = clip(v(s), -1, 1)^6."""

    def __init__(self, obs_dim: int, act_dim: int, width: int):
        super().__init__()
        self.net = make_mlp(obs_dim, (width, width), act_dim, last_gain=0.05)

    def forward(self, s: torch.Tensor, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        return self.net(((s - obs_mean) / obs_std).clamp(-10.0, 10.0)).clamp(-1.0, 1.0)


class Box(torch.autograd.Function):
    """clip(v, -1, 1); of the slope only what would push v further out is dropped."""

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return v.clamp(-1.0, 1.0)

    @staticmethod
    def backward(ctx, g):  # g: slope of the loss, so descent moves v along -g
        (v,) = ctx.saved_tensors
        return torch.where(((v >= 1.0) & (g < 0.0)) | ((v <= -1.0) & (g > 0.0)), torch.zeros_like(g), g)


KERNELS = """
// Several nets of one shape side by side, each a plain MLP: L hidden layers of Linear, LayerNorm, SiLU of width H, then a Linear. NI inputs, NO outputs. FP32, fixed summation orders, no float atomics.
// P: its parameters in the order of parameters(). W is (out, in) there, which a backward pass reads along its result; F holds every W once more as (in, out) for forward passes.
// A launch covers all the nets, one after another in every array and in the grid. `same` nets in a row read the same x.
#ifdef HALF
#include <cuda_fp16.h>
typedef __half weight_t;
__device__ __forceinline__ float real(__half w) { return __half2float(w); }
#else
typedef float weight_t;
__device__ __forceinline__ float real(float w) { return w; }
#endif
#define INL __device__ __forceinline__
constexpr int W0 = H * NI, STEP = H * H + 3 * H;
INL constexpr int pw(int l) { return l ? W0 + 3 * H + (l - 1) * STEP : 0; }          // weight of layer l, L being the last
INL constexpr int pb(int l) { return pw(l) + (l == 0 ? W0 : l < L ? H * H : NO * H); }  // its bias; the scale and shift of the norm follow
INL constexpr int fw(int l) { return l ? W0 + (l - 1) * H * H : 0; }
constexpr int SIZE = (W0 + 3 * H + (L - 1) * STEP + NO * H + NO + 3) / 4 * 4, FSIZE = W0 + (L - 1) * H * H + H * NO, TAPE = L * (2 * H + 1);  // SIZE of P, to an even float4, FSIZE of F, TAPE a row
// A block carries R rows through the whole net, so every SM must read every weight, and what an SM can read from L2 (32 bytes a clock) bounds a pass. The weights therefore stream
// without a pause: while one round of them is multiplied the next is on its way, the next layer's first while a norm is taken. The block's S * T threads are S teams: in a product
// every team takes its share of the inputs for all R rows, the teams' parts are added up, and each team goes on with R / S of the rows. A thread owns K units.
constexpr int S = 4, T = 128, ROUND = 16;
constexpr int K = H / T, WARPS = T / 32, OWN = R / S, ALL = S * T;
INL constexpr int least(int a, int b) { return a < b ? a : b; }
INL constexpr int each_(int n) { return least((n + 4 * S - 1) / (4 * S) * 4, n); }  // of n inputs, a team's
INL constexpr int teams_(int n) { return (n + each_(n) - 1) / each_(n); }
INL constexpr int rounds_(int n) { return (each_(n) + ROUND - 1) / ROUND; }

template <int U> INL void load(const float* m, float (&w)[U][K], int stride, int u) {
#pragma unroll
  for (int c = 0; c < U; ++c) {
    const float* p = m + c * stride + u * K;
    if constexpr (K == 4) { float4 v = *(const float4*)p; w[c][0] = v.x; w[c][1] = v.y; w[c][2] = v.z; w[c][3] = v.w; }
    else if constexpr (K == 2) { float2 v = *(const float2*)p; w[c][0] = v.x; w[c][1] = v.y; }
    else w[c][0] = *p;
  }
}
// Round j of the weights m (N, H) sets out
template <int N> INL void send(const weight_t* m, float (&w)[ROUND][K], int j, int s, int u) {
  constexpr int EACH = each_(N);
#pragma unroll
  for (int c = 0; c < ROUND; ++c) {
    const int i = j * ROUND + c;
    if (i < EACH) {
      const weight_t* p = m + (long)(s * EACH + i) * H + u * K;
      const bool there = N % (S * EACH) == 0 || s * EACH + i < N;
#ifdef HALF
#pragma unroll
      for (int k = 0; k < K; ++k) w[c][k] = 0;
      if (there) { if constexpr (K == 2) { float2 v = __half22float2(*(const __half2*)p); w[c][0] = v.x; w[c][1] = v.y; } else w[c][0] = __half2float(*p); }
#else
      if constexpr (K == 2) { float2 v = there ? *(const float2*)p : make_float2(0, 0); w[c][0] = v.x; w[c][1] = v.y; }
      else if constexpr (K == 1) w[c][0] = there ? *p : 0;
      else { float4 v = there ? *(const float4*)p : make_float4(0, 0, 0, 0); w[c][0] = v.x; w[c][1] = v.y; w[c][2] = v.z; w[c][3] = v.w; }
#endif
    }
  }
}
template <int N> INL void times(const float* x, const float (&w)[ROUND][K], float (&a)[R][K], int j, int s) {
  constexpr int EACH = each_(N);
  if (s < teams_(N))
#pragma unroll
  for (int c = 0; c < ROUND; c += 4)
    if (j * ROUND + c < EACH)
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float4 q = *(const float4*)(x + r * H + s * EACH + j * ROUND + c);
        float v[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if (j * ROUND + c + i < EACH)
#pragma unroll
            for (int k = 0; k < K; ++k) a[r][k] = fmaf(w[c + i][k], v[i], a[r][k]);
      }
}
// The teams' parts of a product come together: each team goes on with its own rows
template <int N> INL void join(const float (&a)[R][K], float* part, float (&own)[OWN][K], int s, int u) {
  constexpr int TEAMS = teams_(N);
  if (s < TEAMS)
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int k = 0; k < K; ++k) part[(s * R + r) * H + u * K + k] = a[r][k];
  __syncthreads();
#pragma unroll
  for (int r = 0; r < OWN; ++r)
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float sum = 0;
#pragma unroll
      for (int j = 0; j < TEAMS; ++j) sum += part[(j * R + s * OWN + r) * H + u * K + k];
      own[r][k] = sum;
    }
  __syncthreads();
}
// x (R, H stride) times m (N, H), whose first round is on its way in w[0]; `after` sends what comes next into w[0] before the last round is used
template <int N, class After> INL void wide(const weight_t* m, const float* x, float* part, float (&w)[2][ROUND][K], float (&own)[OWN][K], int s, int u, After after) {
  constexpr int G = rounds_(N);
  static_assert(G == 1 || G % 2 == 0);
  float a[R][K];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int k = 0; k < K; ++k) a[r][k] = 0;
  if constexpr (G == 1) {
#pragma unroll
    for (int c = 0; c < ROUND; ++c)
#pragma unroll
      for (int k = 0; k < K; ++k) w[1][c][k] = w[0][c][k];
    after();
    times<N>(x, w[1], a, 0, s);
  } else {
#pragma unroll
    for (int j = 0; j < G; ++j) {
      if (j + 1 < G) send<N>(m, w[(j + 1) % 2], j + 1, s, u); else after();
      times<N>(x, w[j % 2], a, j, s);
    }
  }
  join<N>(a, part, own, s, u);
}
// y = x m for m (H, O), O small: threads share the H inputs out, then their parts are summed. Result of (r, o) at y[r * O + o].
template <int O> struct Narrow {
  static constexpr int C = least(ALL / O, 32), N = (H + C - 1) / C;
  float w[N];
  INL void send(const weight_t* m, int t) {
    const int c = t / O, o = t % O;
#pragma unroll
    for (int j = 0; j < N; ++j) { int i = c * N + j; w[j] = c < C && i < H ? real(m[i * O + o]) : 0; }
  }
  INL void times(const float* x, float* part, float* y, const float* add, int t) {
    const int c = t / O, o = t % O;
    if (c < C)
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float a = 0;
#pragma unroll
        for (int j = 0; j < N; ++j) { int i = c * N + j; a = fmaf(w[j], i < H ? x[r * H + i] : 0, a); }
        part[(r * O + o) * C + c] = a;
      }
    __syncthreads();
    for (int q = t; q < R * O; q += ALL) {
      float s = 0;
#pragma unroll
      for (int j = 0; j < C; ++j) s += part[q * C + j];
      y[q] = s + (add ? add[q % O] : 0);
    }
    __syncthreads();
  }
};
// v[r] summed over the team
template <int M> INL void sums(float (&v)[M], float* part, int s, int u) {
  part += s * M * WARPS;
#pragma unroll
  for (int r = 0; r < M; ++r) {
#pragma unroll
    for (int b = 16; b; b >>= 1) v[r] += __shfl_xor_sync(0xffffffff, v[r], b);
    if (u % 32 == 0) part[r * WARPS + u / 32] = v[r];
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < M; ++r) {
    v[r] = 0;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) v[r] += part[r * WARPS + w];
  }
  __syncthreads();
}
INL constexpr int most(int a, int b) { return a > b ? a : b; }
constexpr int PART = most(most(32 * R * most(NI, NO), 2 * R * WARPS), S * R * H);

// y (rows, NO) of x (rows, NI). For the first `keep` rows: xs, a copy of x if it is wanted, and tape: h (L, keep, H), z (L, keep, H), 1 / sigma (L, keep)
extern "C" __global__ void __launch_bounds__(512, 1) mlp_forward(const float* P, const weight_t* F, const float* x, float* y, float* tape, float* xs, int rows, int keep, int same) {
  __shared__ __align__(16) float at[R * H];
  __shared__ float part[PART], out[R * NO];
  const int t = threadIdx.x, s = t / T, u = t % T, per = (rows + R - 1) / R, net = blockIdx.x / per, first = blockIdx.x % per * R, row = first + s * OWN;
  P += (long)net * SIZE; F += (long)net * FSIZE; x += (long)(net / same) * rows * NI; y += (long)net * rows * NO; tape += (long)net * keep * TAPE;
  if (xs) xs += (long)net * keep * NI;
  float w[2][ROUND][K], a[OWN][K], m[OWN], v[OWN], b[3][K];
  Narrow<NO> last;
  send<NI>(F, w[0], 0, s, u);
  load<3>(P + pb(0), b, H, u);
  constexpr int WIDE = each_(NI) * teams_(NI);  // NI and a few zeros
  for (int q = t; q < R * WIDE; q += ALL) { int r = q / WIDE, i = q % WIDE; at[r * H + i] = first + r < rows && i < NI ? x[(first + r) * NI + i] : 0; if (xs && first + r < keep && i < NI) xs[(first + r) * NI + i] = at[r * H + i]; }
  __syncthreads();
#pragma unroll
  for (int l = 0; l < L; ++l) {
    float add[K], scale[K], shift[K];
#pragma unroll
    for (int k = 0; k < K; ++k) { add[k] = b[0][k]; scale[k] = b[1][k]; shift[k] = b[2][k]; }
    auto after = [&]() {
      if (l + 1 < L) { send<H>(F + fw(l + 1), w[0], 0, s, u); load<3>(P + pb(l + 1), b, H, u); } else last.send(F + fw(L), t);
    };
    if (l) wide<H>(F + fw(l), at, part, w, a, s, u, after); else wide<NI>(F, at, part, w, a, s, u, after);
#pragma unroll
    for (int r = 0; r < OWN; ++r) {
      m[r] = 0;
#pragma unroll
      for (int k = 0; k < K; ++k) { a[r][k] += add[k]; m[r] += a[r][k]; }
    }
    sums<OWN>(m, part, s, u);
#pragma unroll
    for (int r = 0; r < OWN; ++r) {
      v[r] = 0;
#pragma unroll
      for (int k = 0; k < K; ++k) { a[r][k] -= m[r] / H; v[r] += a[r][k] * a[r][k]; }
    }
    sums<OWN>(v, part, s, u);
#pragma unroll
    for (int r = 0; r < OWN; ++r) {
      const float inv = rsqrtf(v[r] / H + 1e-5f);
      const bool kept = row + r < keep;
      if (kept && u == 0) tape[2 * L * keep * H + l * keep + row + r] = inv;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const int i = u * K + k;
        const float z = a[r][k] * inv, g = z * scale[k] + shift[k], h = __fdividef(g, 1.0f + expf(-g));
        at[(s * OWN + r) * H + i] = h;
        if (kept) { tape[(l * keep + row + r) * H + i] = h; tape[((L + l) * keep + row + r) * H + i] = z; }
      }
    }
    __syncthreads();
  }
  last.times(at, part, out, P + pb(L), t);
  for (int q = t; q < R * NO; q += ALL) if (first + q / NO < rows) y[first * NO + q] = out[q];
}

// From dy (rows, NO): what reaches every layer's linear output, d (L, rows, H), and its norm's output, e (L, rows, H), as `back`; what reaches x, as dx if `through`
extern "C" __global__ void __launch_bounds__(512, 1) mlp_backward(const float* P, const weight_t* W, const float* tape, const float* dy, float* back, float* dx, int rows, int learn, int through) {
  __shared__ __align__(16) float at[R * H];
  __shared__ float part[PART], out[R * NI];
  const int t = threadIdx.x, s = t / T, u = t % T, per = rows / R, net = blockIdx.x / per, first = blockIdx.x % per * R, row = first + s * OWN;
  P += (long)net * SIZE; W += (long)net * SIZE; tape += (long)net * rows * TAPE; dy += (long)net * rows * NO; back += (long)net * 2 * L * rows * H; dx += (long)net * rows * NI;
  float w[2][ROUND][K], a[OWN][K], sum[2 * OWN], b[2][K], z[OWN][K], inv[OWN];
  Narrow<NI> last;
  auto norms = [&](int l) {
    load<2>(P + pb(l) + H, b, H, u);
    load<OWN>(tape + ((L + l) * rows + row) * H, z, H, u);
#pragma unroll
    for (int r = 0; r < OWN; ++r) inv[r] = tape[2 * L * rows * H + l * rows + row + r];
  };
  send<NO>(W + pw(L), w[0], 0, s, u);
  norms(L - 1);
  constexpr int WIDE = each_(NO) * teams_(NO);
  for (int q = t; q < R * WIDE; q += ALL) { int i = q % WIDE; at[q / WIDE * H + i] = i < NO ? dy[(first + q / WIDE) * NO + i] : 0; }
  __syncthreads();
#pragma unroll
  for (int l = L - 1; l >= 0; --l) {
    auto after = [&]() { if (l) send<H>(W + pw(l), w[0], 0, s, u); else if (through) last.send(W, t); };
    if (l == L - 1) wide<NO>(W + pw(L), at, part, w, a, s, u, after); else wide<H>(W + pw(l + 1), at, part, w, a, s, u, after);
    float zz[OWN][K], ii[OWN], bb[2][K];
#pragma unroll
    for (int r = 0; r < OWN; ++r) {
      ii[r] = inv[r];
#pragma unroll
      for (int k = 0; k < K; ++k) zz[r][k] = z[r][k];
    }
#pragma unroll
    for (int k = 0; k < 2 * K; ++k) bb[k / K][k % K] = b[k / K][k % K];
    if (l) norms(l - 1);
#pragma unroll
    for (int r = 0; r < OWN; ++r) {
      sum[r] = sum[OWN + r] = 0;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const float v = zz[r][k] * bb[0][k] + bb[1][k], g = __fdividef(1.0f, 1.0f + expf(-v)), e = a[r][k] * g * (1.0f + v * (1.0f - g));
        if (learn) back[((L + l) * rows + row + r) * H + u * K + k] = e;
        a[r][k] = e * bb[0][k];
        sum[r] += a[r][k];
        sum[OWN + r] += a[r][k] * zz[r][k];
      }
    }
    sums<2 * OWN>(sum, part, s, u);
#pragma unroll
    for (int r = 0; r < OWN; ++r)
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const float d = (a[r][k] - sum[r] / H - zz[r][k] * (sum[OWN + r] / H)) * ii[r];
        at[(s * OWN + r) * H + u * K + k] = d;
        if (learn) back[(l * rows + row + r) * H + u * K + k] = d;
      }
    __syncthreads();
  }
  if (through) {
    last.times(at, part, out, nullptr, t);
    for (int q = t; q < R * NI; q += ALL) dx[first * NI + q] = out[q];
  }
}

// The gradient of every parameter, its clip by the norm of the whole, and Adam(W), a tile a block: TILE x TILE of a weight, or TILE units of a layer's bias, scale and shift.
// mlp_gradient: in a tile every thread sums 4 outputs x 8 inputs over an 8th of the rows, so that what it loads is used often; tiles are square, so that they read little. Each
// block leaves its tile of G and its sum of squares. mlp_adam reads all of those sums first. No block ever waits for another, so any kernels may run beside these.
constexpr int TILE = 32, Q = 8, MI = 8, MO = 4, CELLS = TILE * TILE / (MI * MO);
INL constexpr int up(int a, int b) { return (a + b - 1) / b; }
INL constexpr int nin(int l) { return l ? H : NI; }
INL constexpr int nout(int l) { return l < L ? H : NO; }
INL constexpr int tiles(int l) { return up(nout(l), TILE) * up(nin(l), TILE); }
template <int N, bool WHOLE> INL void some(const float* p, int left, float* v) {  // N numbers of which `left` exist
  if constexpr (WHOLE) {
#pragma unroll
    for (int j = 0; j < N; j += 4) { float4 q = *(const float4*)(p + j); v[j] = q.x; v[j + 1] = q.y; v[j + 2] = q.z; v[j + 3] = q.w; }
  } else {
#pragma unroll
    for (int j = 0; j < N; ++j) v[j] = j < left ? p[j] : 0;
  }
}
template <int IN, int OUT, bool WI, bool WO> INL void cell(const float* x, const float* d, int i, int o, int r, int rows, float* g) {
  constexpr int U = 4;
#pragma unroll
  for (int e = 0; e < MI * MO; ++e) g[e] = 0;
  if (i < IN && o < OUT)
    for (int end = r + rows; r < end; r += U) {
      float v[U][MI], w[U][MO];
#pragma unroll
      for (int k = 0; k < U; ++k) { some<MI, WI>(x + (r + k) * IN + i, IN - i, v[k]); some<MO, WO>(d + (r + k) * OUT + o, OUT - o, w[k]); }
#pragma unroll
      for (int k = 0; k < U; ++k)
#pragma unroll
        for (int e = 0; e < MI * MO; ++e) g[e] = fmaf(v[k][e % MI], w[k][e / MI], g[e]);
    }
}
constexpr int TT = CELLS * Q, EACH = TILE * TILE / TT;  // threads; numbers of a tile a thread steps
INL constexpr int tiles() { int n = L * up(H, TILE) + up(NO, TILE); for (int l = 0; l <= L; ++l) n += tiles(l); return n; }  // blocks a net
struct Tile {  // block b's: layer, the first input and output, and where its e-th number is. Thread t has numbers t, t + TT, ..: a warp's lie side by side
  int l = 0, i0 = 0, o0, in, out;
  bool weight;
  INL Tile(int b) {
    while (l <= L && b >= tiles(l)) b -= tiles(l++);
    weight = l <= L;
    if (weight) { i0 = b % up(nin(l), TILE) * TILE; o0 = b / up(nin(l), TILE) * TILE; } else { l = b / up(H, TILE); o0 = b % up(H, TILE) * TILE; }
    in = weight ? nin(l) : 0; out = nout(l);
  }
  INL bool has(int e) const { const int r = e / TILE, c = e % TILE; return weight ? o0 + r < out && i0 + c < in : r < (l < L ? 3 : 1) && o0 + c < out; }
  INL long at(int e) const { const int r = e / TILE, c = e % TILE; return weight ? pw(l) + (long)(o0 + r) * in + i0 + c : pb(l) + r * H + o0 + c; }
};
extern "C" __global__ void mlp_gradient(const float* x, const float* dy, const float* tape, const float* back, float* G, float* share, int rows) {
  __shared__ float part[Q][TILE * TILE];
  const int t = threadIdx.x, c = t % CELLS, q = t / CELLS, N = rows / Q;
  const int net = blockIdx.x / tiles();
  const Tile T_(blockIdx.x % tiles());
  x += (long)net * rows * NI; dy += (long)net * rows * NO; tape += (long)net * rows * TAPE; back += (long)net * 2 * L * rows * H;
  const int l = T_.l, i0 = T_.i0, o0 = T_.o0;
  const bool weight = T_.weight;
  float touched = 0;
  if (weight) {  // the tile's rows of both factors are called into L1 at once; the sums below read them many times
    const float *x_ = l ? tape + (l - 1) * rows * H : x, *d_ = l < L ? back + l * rows * H : dy;
#pragma unroll 8
    for (int e = t; e < rows * (TILE / 8); e += TT) {
      const int r = e / (TILE / 8), k = e % (TILE / 8) * 8;
      if (i0 + k < nin(l)) touched += x_[r * nin(l) + i0 + k];
      if (o0 + k < nout(l)) touched += d_[r * nout(l) + o0 + k];
    }
  }
  if (weight) {
    const int ci = c % (TILE / MI) * MI, co = c / (TILE / MI) * MO;
    float g[MI * MO];
    if (l == 0) cell<NI, H, false, true>(x, back, i0 + ci, o0 + co, q * N, N, g);
    else if (l < L) cell<H, H, true, true>(tape + (l - 1) * rows * H, back + l * rows * H, i0 + ci, o0 + co, q * N, N, g);
    else cell<H, NO, true, false>(tape + (l - 1) * rows * H, dy, i0 + ci, o0 + co, q * N, N, g);
#pragma unroll
    for (int e = 0; e < MI * MO; ++e) part[q][(co + e / MI) * TILE + ci + e % MI] = g[e];
  } else {
    const int o = o0 + c;
    float g[3] = {0, 0, 0};
    if (l < L) {
#pragma unroll 16
      for (int r = q * N; r < (q + 1) * N; ++r) {
        const float e = back[((L + l) * rows + r) * H + o];
        g[0] += back[(l * rows + r) * H + o];
        g[1] = fmaf(e, tape[((L + l) * rows + r) * H + o], g[1]);
        g[2] += e;
      }
    } else if (o < NO) {
      for (int r = q * N; r < (q + 1) * N; ++r) g[0] += dy[r * NO + o];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) part[q][j * TILE + c] = g[j];
  }
  __syncthreads();
  float s = 0;
#pragma unroll
  for (int k = 0; k < EACH; ++k) {
    float g = 0;
#pragma unroll
    for (int j = 0; j < Q; ++j) g += part[j][k * TT + t];
    if (!T_.has(k * TT + t)) g = 0;
    G[blockIdx.x * TILE * TILE + k * TT + t] = g;
    s += g * g;
  }
#pragma unroll
  for (int b = 16; b; b >>= 1) s += __shfl_xor_sync(0xffffffff, s, b);
  __syncthreads();
  if (t % 32 == 0) part[0][t / 32] = s;
  __syncthreads();
  if (t == 0) {
    s = 0;
#pragma unroll
    for (int w = 0; w < TT / 32; ++w) s += part[0][w];
    share[blockIdx.x] = s;
  }
  asm volatile("" :: "f"(touched));
}
struct Knobs { float b1, b2, c1, c2, shrink, clip; };  // c = 1 - b
// rate (nets, most, 2): lr / (1 - b1^step), 1 / sqrt(1 - b2^step). steps: one count a block. norm (nets, updates), of which this is update u. on: whether a net steps, `group` nets a flag
extern "C" __global__ void mlp_adam(float* P, float* F, float* M, float* V, const float* G, const float* share, const float2* rate, const Knobs* knobs, int* steps, float* norm, const int* on, int group, int most_, int updates, int u) {
  __shared__ float part[TT / 32], turned[TILE * TILE];
  const int t = threadIdx.x, blocks = tiles(), net = blockIdx.x / blocks;
  if (on && !on[net / group]) { if (t == 0 && blockIdx.x % blocks == 0) norm[net * updates + u] = 0; return; }
  const Tile T_(blockIdx.x % blocks);
  P += (long)net * SIZE; F += (long)net * FSIZE; M += (long)net * SIZE; V += (long)net * SIZE; share += net * blocks;
  const int now = steps[blockIdx.x] + 1;
  float g[EACH], p[EACH], m[EACH], v[EACH], s = 0;
#pragma unroll
  for (int k = 0; k < EACH; ++k) {
    const int e = k * TT + t;
    const long at = T_.at(e);
    g[k] = G[blockIdx.x * TILE * TILE + e]; p[k] = m[k] = v[k] = 0;
    if (T_.has(e)) { p[k] = P[at]; m[k] = M[at]; v[k] = V[at]; }
  }
  for (int b = t; b < blocks; b += TT) s += share[b];
  const float2 lr = rate[(long)net * most_ + now];
  const Knobs a = knobs[net];
#pragma unroll
  for (int b = 16; b; b >>= 1) s += __shfl_xor_sync(0xffffffff, s, b);
  if (t % 32 == 0) part[t / 32] = s;
  __syncthreads();
  s = 0;
#pragma unroll
  for (int w = 0; w < TT / 32; ++w) s += part[w];
  s = sqrtf(s);
  if (t == 0) { steps[blockIdx.x] = now; if (blockIdx.x % blocks == 0) norm[net * updates + u] = s; }
  const float scale = fminf(a.clip / (s + 1e-6f), 1.0f);
#pragma unroll
  for (int k = 0; k < EACH; ++k) {
    const float d = g[k] * scale;
    m[k] = a.b1 * m[k] + a.c1 * d;
    v[k] = a.b2 * v[k] + a.c2 * d * d;
    p[k] = p[k] * a.shrink - lr.x * m[k] / (sqrtf(v[k]) * lr.y + 1e-8f);
    const int e = k * TT + t;
    const long at = T_.at(e);
    if (T_.has(e)) { P[at] = p[k]; M[at] = m[k]; V[at] = v[k]; }
    turned[e % TILE * TILE + e / TILE] = p[k];
  }
  if (!T_.weight) return;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < EACH; ++k) {
    const int e = k * TT + t, i = T_.i0 + e / TILE, o = T_.o0 + e % TILE;
    if (i < T_.in && o < T_.out) F[fw(T_.l) + (long)i * T_.out + o] = turned[e];
  }
}
"""


CHUNK = 500  # turns whose draws are made at once
FLAT = []  # every FlatNet, by the number its custom ops carry


class FlatNet:
    """One net of every life, or a ModuleList of one shape of every life, as flat arrays of which the modules' own parameters become views, with Adam and the kernels.

    net(x): x (lives, rows, NI) to (lives, rows, NO), or to (lives, nets, rows, NO) of ModuleLists, which may also be given x as (lives, nets, rows, NI). Weights are frozen;
    slopes go through to x. net(x, learn=True): the pass to learn from, one before every ``adam``. A loss's slope for net.out, the outputs of the first ``batch`` rows, is all
    that ``adam`` needs (rows after them are constants): dy = torch.autograd.grad(loss, net.out)[0]; net.adam(dy, u). lr, betas, decay, clip: one of each a life.
    """

    def __init__(self, modules, lr, betas, decay, clip, updates, turns, batch):
        self.lead = [len(modules)] + ([len(modules[0])] if isinstance(modules[0], nn.ModuleList) else [])  # of the shape of outputs
        modules = [m for life in modules for m in (life if len(self.lead) > 1 else [life])]
        self.nets, self.batch, params = len(modules), batch, [list(m.parameters()) for m in modules]
        self.group, self.updates, self.most = self.nets // self.lead[0], updates, updates * (turns + 8)
        linears = [m for m in modules[0].net if isinstance(m, nn.Linear)]
        NI, H, NO, L = self.NI, self.H, self.NO, self.L = linears[0].in_features, linears[0].out_features, linears[-1].out_features, len(linears) - 1
        assert H in (128, 256) and NI <= 64 and NO <= 32 and batch % 32 == 0 and all(m.in_features == m.out_features == H for m in linears[1:-1])
        zeros = lambda *n, **k: torch.zeros(self.nets, *n, device=params[0][0].device, **k)
        sizes = [p.numel() for p in params[0]]
        self.P = zeros(-(-sum(sizes) // 4) * 4)  # to an even float4
        for ps, flat in zip(params, self.P):
            for p, view in zip(ps, flat[: sum(sizes)].split(sizes)):
                view.copy_(p.detach().flatten())
                p.data = view.view_as(p)
        self.weights = [(sum(sizes[:i]), p.shape) for i, p in enumerate(params[0]) if p.dim() == 2]
        self.F = zeros(sum(o * i for _, (o, i) in self.weights))  # every weight once more, as (in, out)
        self.sync()
        up = lambda n: -(-n // 32)
        self.tiles = sum(up(H if l else NI) * up(H if l < L else NO) for l in range(L + 1)) + L * up(H) + 1  # blocks of mlp_gradient and mlp_adam
        self.M, self.V, self.G, self.share = torch.zeros_like(self.P), torch.zeros_like(self.P), zeros(self.tiles * 1024), zeros(self.tiles)
        self.steps = zeros(self.tiles, dtype=torch.int32)
        self.norm = zeros(updates)  # of the gradients of a turn's updates, before the clip
        self.x, self.tape, self.back = zeros(batch, NI), zeros(batch * L * (2 * H + 1)), zeros(2 * L * batch * H)  # of the pass to learn from
        self.out = torch.zeros(*self.lead, batch, NO, device=self.P.device).requires_grad_()
        t = np.arange(self.most, dtype=np.float64).clip(1)
        each = lambda f: torch.tensor(np.repeat(np.stack([f(*a) for a in zip(lr, betas, decay, clip)]), self.group, 0), dtype=torch.float32, device=self.P.device)
        self.rate = each(lambda lr, b, d, c: np.stack([lr / (1 - b[0] ** t), (1 - b[1] ** t) ** -0.5], 1))
        self.knobs = each(lambda lr, b, d, c: np.array([b[0], b[1], 1 - b[0], 1 - b[1], 1 - lr * d, c]))
        self.state = [self.P, self.F, self.M, self.V, self.steps, self.norm]
        self.kernels, self.number = {}, len(FLAT)
        FLAT.append(self)

    @torch.no_grad()
    def sync(self):
        """After writing P by hand."""
        for P, F in zip(self.P, self.F):
            F.copy_(torch.cat([P[at : at + o * i].view(o, i).T.flatten() for at, (o, i) in self.weights]))

    def launch(self, name, rows, args):
        """A pass over ``rows`` rows of every net, or a step (rows None)."""
        R = 4 if rows is None or self.nets * rows <= 256 else 8  # rows a block: few blocks, so that all the nets are on the GPU at once; the sums are the same
        if (name, R) not in self.kernels:
            sizes = "".join(f"#define {k} {v}\n" for k, v in dict(NI=self.NI, NO=self.NO, H=self.H, L=self.L, R=R).items())
            self.kernels[name, R] = torch.cuda._compile_kernel(sizes + KERNELS, name)
        blocks, threads = (self.tiles, 256) if rows is None else (-(-rows // R), 512)
        self.kernels[name, R](grid=(self.nets * blocks, 1, 1), block=(threads, 1, 1), args=args)

    def __call__(self, x, learn=False):
        if learn:
            return _learn(self.out, x.detach(), self.number, [*self.lead, x.shape[-2], self.NO])
        keep = x.shape[-2] if torch.is_grad_enabled() and x.requires_grad else 0
        return _forward(x, self.number, [*self.lead, x.shape[-2], self.NO], [self.nets, max(keep * self.L * (2 * self.H + 1), 1)])[0]

    @torch.no_grad()
    def adam(self, dy, u, on=None):
        """Update u of the turn. on: int32 (lives,), 0 for a life that sits this one out."""
        dy, B = dy.contiguous(), self.batch
        self.launch("mlp_backward", B, [self.P, self.P, self.tape, dy, self.back, dy, B, 1, 0])
        self.launch("mlp_gradient", None, [self.x, dy, self.tape, self.back, self.G, self.share, B])
        state = [self.P, self.F, self.M, self.V, self.G, self.share, self.rate, self.knobs, self.steps, self.norm]
        self.launch("mlp_adam", None, [*state, 0 if on is None else on, self.group, self.most, self.updates, u])


def _same(n, x):
    """How many nets in a row read the same x."""
    return n.nets // math.prod(x.shape[:-2])


# The ops are told the shapes they return, as compiled losses are cached on disk by their graph, which has to name all that they depend on.
@torch.library.custom_op("one_life_neural_v5_lives::forward", mutates_args=(), device_types="cuda")
def _forward(x: torch.Tensor, net: int, shape: list[int], tape_shape: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    n, x, rows = FLAT[net], x.contiguous(), x.shape[-2]
    y, tape = x.new_empty(shape), x.new_empty(tape_shape)
    n.launch("mlp_forward", rows, [n.P, n.F, x, y, tape, 0, rows, rows if tape_shape[1] > 1 else 0, _same(n, x)])
    return y, tape


@torch.library.custom_op("one_life_neural_v5_lives::learn", mutates_args=(), device_types="cuda")
def _learn(out: torch.Tensor, x: torch.Tensor, net: int, shape: list[int]) -> torch.Tensor:
    n, x, rows = FLAT[net], x.contiguous(), x.shape[-2]
    y = x.new_empty(shape)
    n.launch("mlp_forward", rows, [n.P, n.F, x, y, n.tape, n.x, rows, n.batch, _same(n, x)])
    return y


@torch.library.custom_op("one_life_neural_v5_lives::backward", mutates_args=(), device_types="cuda")
def _backward(tape: torch.Tensor, dy: torch.Tensor, net: int, inputs: int) -> torch.Tensor:
    n, dy, rows = FLAT[net], dy.contiguous(), dy.shape[-2]
    assert rows % 8 == 0
    dx = dy.new_empty(*dy.shape[:-1], inputs)
    n.launch("mlp_backward", rows, [n.P, n.P, tape, dy, dy, dx, rows, 0, 1])
    return dx


_forward.register_fake(lambda x, net, shape, tape_shape: (x.new_empty(shape), x.new_empty(tape_shape)))
_learn.register_fake(lambda out, x, net, shape: x.new_empty(shape))
_backward.register_fake(lambda tape, dy, net, inputs: dy.new_empty(*dy.shape[:-1], inputs))


def _keep_tape(ctx, inputs, output):
    ctx.dims, ctx.inputs, ctx.net = inputs[0].dim(), inputs[0].shape[-1], inputs[1]
    ctx.save_for_backward(output[1])


def _through(ctx, dy, _):
    dx = _backward(ctx.saved_tensors[0], dy, ctx.net, ctx.inputs)
    return dx.sum(1) if dx.dim() > ctx.dims else dx, None, None, None


def _keep_batch(ctx, inputs, output):
    ctx.batch = inputs[0].shape[-2]


_forward.register_autograd(_through, setup_context=_keep_tape)
_learn.register_autograd(lambda ctx, dy: (dy[..., : ctx.batch, :], None, None, None), setup_context=_keep_batch)

PUBLISH = """
extern "C" __global__ void publish(const float* act, const float* turn, volatile float* host, int n) {
  for (int i = 0; i < n; ++i) host[i] = act[i];
  __threadfence_system();
  host[n] = *turn;  // what the host waits for
}
"""


class Agent:
    """The whole learner, of one life or of several side by side that share nothing but kernels. Every tensor of a loss leads with the lives.
    ``learn`` hands it a row of each and launches the turn's graph; ``act`` waits for the acts that turn ends in."""

    def __init__(self, variants, obs_dim, act_dim, device, capture=True):
        self.variants, self.A, args = variants, act_dim, variants[0]
        self.args = args  # for what the lives have in common
        same = ("total_timesteps", "batch_size", "q_width", "act_width", "env_id", "compile")
        if any(getattr(v, k) != getattr(args, k) for v in variants for k in same):
            raise ValueError(f"lives side by side must share {same}")
        O, A, T, B, D = obs_dim, act_dim, args.total_timesteps, args.batch_size, len(variants)
        zeros = lambda *n, **k: torch.zeros(*n, device=device, **k)
        each = lambda f, **k: torch.tensor([f(v) for v in variants], device=device, **k)
        self.modules = []
        for v in variants:  # each as if it were alone
            torch.manual_seed(v.seed)
            self.modules.append((WorthNet(O, A, v.q_width).to(device), ActorNet(O, A, v.act_width).to(device)))
        worths, actors = zip(*self.modules)
        self.split = U, W = max(v.u_q for v in variants), max(v.u_act for v in variants)  # a life with fewer updates sits the last ones out
        self.on_q, self.on_act = (each(lambda v: [int(u < getattr(v, k)) for u in range(n)], dtype=torch.int32).T.contiguous() for k, n in (("u_q", U), ("u_act", W)))
        clip, get = [v.max_grad_norm for v in variants], lambda k: [getattr(v, k) for v in variants]
        self.worth = FlatNet(worths, get("lr_q"), [(0.0, 0.999)] * D, [0.0] * D, clip, U, T, B)
        self.actor = FlatNet(actors, get("lr_act"), [(0.9, 0.999)] * D, [0.0] * D, clip, W, T, B)
        self.hyper = {k: each(lambda v: [float(getattr(v, k))]) for k in ("act_std", "gamma", "lr_rho")}  # (lives, 1): what the losses read
        self.rho = zeros(D, 1)
        # What the host sends, a life a line: the row s, a, s', y = (s' - s, r); the place now reached (s', or a new start); mean and std of s and y; the number of rows.
        self.columns = [O, A, O, O + 1]
        sizes = [sum(self.columns), O, O, O, O + 1, O + 1, 1]
        self.host_row, self.packet = torch.zeros(D, sum(sizes), pin_memory=True), zeros(D, sum(sizes))
        self.row, self.here, self.s_mean, self.s_std, self.y_mean, self.y_std, n = self.packet.split(sizes, 1)
        self.n = n[0]
        self.host_act = torch.zeros(D * A + 1, pin_memory=True)
        self.inbox, self.outbox, self.turn_count = self.host_row.numpy(), self.host_act.numpy(), 0
        self.life, self.lives = zeros(D, T, sum(self.columns)), torch.arange(D, device=device)
        self.rngs = [torch.Generator(device=device).manual_seed(v.seed + 100) for v in variants]
        self.draws, self.act_noise = zeros(CHUNK, U + W, D, B, dtype=torch.int32), zeros(CHUNK, D, A)
        self.row_noise = zeros(CHUNK, U + W, D, B, A)  # of the acts a' the value and the actor score
        self.sums = zeros(D, 5, dtype=torch.float64)
        self.publish = torch.cuda._compile_kernel(PUBLISH, "publish")
        if args.compile:
            torch._dynamo.config.trace_autograd_ops = True  # a loss and its slope in one compiled call
            for name in ("lessons", "worth_step", "actor_step", "choose", "measure"):
                setattr(self, name, torch.compile(getattr(self, name), fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
        self.state = [*self.worth.state, *self.actor.state, self.rho, self.packet, self.life, self.sums]
        self.launch = self.turn
        if capture:
            self.inbox[:, -1] = 1
            self.launch = capture_steps([self.turn], optimizers=[], state_tensors=self.state)[0].replay
            torch.cuda.synchronize()
            self.outbox[:] = 0  # the rehearsal's act must not be taken for the first turn's

    # ---- What is computed: x (lives, rows, .). learn=True marks the net a gradient is for; every other net is frozen there. ----
    def norm(self, s):
        return ((s - self.s_mean[:, None]) / self.s_std[:, None]).clamp(-10.0, 10.0)

    def rule(self, s, e, learn=False):
        """The acts at s (as ``norm`` gives it), pushed by the noise e."""
        return (Box.apply(self.actor(s, learn)) + e).clamp(-1.0, 1.0)

    def worth_loss(self, sa, r, sa_next, rho):
        """rho + q(s, a) = r + gamma q(s', a'), slope through q(s, a) alone, q held to mean 0. sa_next: s' and the rule's act there."""
        h = self.hyper
        q, q_next = self.worth(torch.cat([sa, sa_next], 1), learn=True)[..., 0].chunk(2, 1)
        with torch.no_grad():
            delta = r + h["gamma"] * q_next - rho - q
            target = q + delta - q.mean(1, True)
            rho = rho + h["lr_rho"] * delta.mean(1, True)
        return 0.5 * (q - target).square().mean(1), rho, delta, q

    def actor_loss(self, s, e):
        return -self.worth(torch.cat([s, self.rule(s, e, learn=True)], -1)).mean((1, 2))

    @torch.no_grad()
    def choose(self):
        k = (self.n.long() - 1) % CHUNK
        return self.rule(self.norm(self.here[:, None]), (self.hyper["act_std"] * self.act_noise[k][0])[:, None])

    # ---- How it is run ----
    @torch.no_grad()
    def lessons(self):
        """The turn's batches (updates, lives, batch, .), the newest row first in each: (s, a), r and (s', a') for q, s and the noise for the actor."""
        n, (U, W) = self.n.long(), self.split
        at = (self.draws[(n - 1) % CHUNK][0].long() * n) >> 31
        at = torch.cat([(n - 1).expand(*at.shape[:2], 1), at[..., 1:]], -1)
        w, p = self.life[self.lives[:, None], at].split([U, W])
        s, a, sn, y = w.split(self.columns, -1)
        noise = self.hyper["act_std"][..., None] * self.row_noise[(n - 1) % CHUNK][0]
        e, e_actor = noise.split([U, W])
        sn, e = (x.transpose(0, 1).flatten(1, 2) for x in (self.norm(sn), e))  # the rule stands still while q learns: one pass for all of its acts
        sa_next = torch.cat([sn, self.rule(sn, e)], -1).unflatten(1, (U, -1)).transpose(0, 1)
        return torch.cat([self.norm(s), a], -1), y[..., -1], sa_next.contiguous(), self.norm(p[..., : self.columns[0]]), e_actor.contiguous()

    def worth_step(self, *lesson):
        loss, rho, delta, q = self.worth_loss(*lesson)
        return torch.autograd.grad(loss.sum(), self.worth.out)[0], rho, delta, q.detach()

    def actor_step(self, s, e):
        return torch.autograd.grad(self.actor_loss(s, e).sum(), self.actor.out)[0]

    @torch.no_grad()
    def measure(self, delta, q, norms):
        """rms and mean of the row's miss, std and mean of q, the actor's gradient norm: means over the updates a life made."""
        on, on_act = self.on_q[..., None], self.on_act.T
        per = torch.stack([delta.square().mean(-1).sqrt(), delta.mean(-1), q.std(-1), q.mean(-1)], -1)
        return torch.cat([(per * on).sum(0) / on.sum(0), (norms * on_act).sum(1, True) / on_act.sum(1, True)], 1).double()

    def turn(self):
        self.packet.copy_(self.host_row, non_blocking=True)
        self.life.index_copy_(1, self.n.long() - 1, self.row[:, None])
        sa, r, sa_next, s_actor, noise = self.lessons()
        seen, rho, (U, W) = [], self.rho, self.split
        for u in range(U):
            dy, new, *x = self.worth_step(sa[u], r[u], sa_next[u], rho)
            whole = all(v.u_q > u for v in self.variants)
            self.worth.adam(dy, u, None if whole else self.on_q[u])
            rho = new if whole else torch.where(self.on_q[u][:, None] > 0, new, rho)
            seen.append(x)
        self.rho.copy_(rho)
        for u in range(W):
            self.actor.adam(self.actor_step(s_actor[u], noise[u]), u, None if all(v.u_act > u for v in self.variants) else self.on_act[u])
        act = self.choose()
        self.publish(grid=(1, 1, 1), block=(1, 1, 1), args=[act.contiguous(), self.n, self.host_act, act.numel()])
        # The host has its acts: the rest runs beside the physics.
        self.sums.add_(self.measure(*(torch.stack(x) for x in zip(*seen)), self.actor.norm))

    def draw(self):
        """The same numbers a life would draw alone."""
        U = self.split[0]
        for d, (v, rng) in enumerate(zip(self.variants, self.rngs)):
            slots = torch.tensor([*range(v.u_q), *range(U, U + v.u_act)], device=self.life.device)
            shape, new = (CHUNK, len(slots), self.args.batch_size), self.row_noise.new_empty
            self.draws[:, :, d].index_copy_(1, slots, self.draws.new_empty(shape).random_(generator=rng))
            self.act_noise[:, d].normal_(generator=rng)
            self.row_noise[:, :, d].index_copy_(1, slots, new(*shape, self.A).normal_(generator=rng))

    @torch.no_grad()
    def first_act(self, obs):
        """Before any row: norms are 0 and 1, as in v1."""
        acts = []
        for v, (_, actor), rng, s in zip(self.variants, self.modules, self.rngs, obs):
            m = actor(torch.from_numpy(s.astype(np.float32)).to(self.life.device)[None], torch.zeros_like(self.s_mean[0]), torch.ones_like(self.s_std[0]))[0]
            acts.append((m + v.act_std * torch.randn(self.A, device=m.device, generator=rng)).clamp(-1.0, 1.0))
        return torch.stack(acts).cpu().numpy()

    def learn(self, row, here, norms):
        """row: s, a, s', y. here: where the next act is taken. norms: mean and std of s, then of y, this row counted. A line a life."""
        if self.turn_count % CHUNK == 0:
            self.draw()
        self.turn_count += 1
        R, O = row.shape[1], here.shape[1]
        self.inbox[:, :R], self.inbox[:, R : R + O], self.inbox[:, R + O : -1], self.inbox[:, -1] = row, here, norms, self.turn_count
        self.launch()

    def act(self):
        outbox, turn = self.outbox, self.turn_count
        while outbox[-1] != turn:
            pass
        return outbox[:-1].reshape(-1, self.A).copy()


class RunningStats:
    """Exact online Welford mean/std in float64 of (s, y), a line a life, given out as float32: mean s, std s, mean y, std y."""

    def __init__(self, lives, obs_dim, min_std=1e-2):
        self.n, self.O, self.min_std = 0, obs_dim, min_std
        self.mean, self.m2 = np.zeros((2, lives, 2 * obs_dim + 1))

    def update(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)
        std = np.maximum(np.sqrt(self.m2 / (self.n - 1)), self.min_std) if self.n > 1 else np.ones_like(self.mean)
        O = self.O
        return np.concatenate([self.mean[:, :O], std[:, :O], self.mean[:, O:], std[:, O:]], 1)


def expand(args):
    """One Args a life: args itself, or args with each of args.lives's changes."""
    kinds = {f.name: f.type for f in fields(args)}
    read = lambda k, v: {"True": True, "False": False}[v] if kinds[k] is bool else kinds[k](v)
    changes = [dict(pair.split("=", 1) for pair in line.split(",")) for line in args.lives] or [{}]
    lives = [replace(args, lives=(), **{k: read(k, v) for k, v in c.items()}) for c in changes]
    names = [(v.exp_name, v.seed) for v in lives]
    if len({*names}) < len(names):
        raise ValueError("lives side by side need an exp_name or a seed of their own")
    lives = [v if "save_dir" in c or not args.lives else replace(v, save_dir=f"{v.save_dir}_{v.exp_name}") for v, c in zip(lives, changes)]
    if len({folder(v) for v in lives}) < len(lives):
        raise ValueError("lives side by side need a save_dir of their own")
    return lives


def folder(args):
    return f"{args.save_dir}_s{args.seed}_std{args.act_std}"


class Record:
    """What is kept and told of one life: TensorBoard, checkpoints, its rows."""

    AUDIT = {2, 5, 10, 15, 19, 29, 39, 49}

    def __init__(self, agent, d, t0, tag):
        self.agent, self.d, self.args, self.t0, self.tag = agent, d, agent.variants[d], t0, tag
        a = self.args
        self.writer = SummaryWriter(f"runs/{a.env_id}__{a.exp_name}__s{a.seed}__{int(time.time())}")
        self.writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(a).items()))
        self.dir = folder(a)
        os.makedirs(self.dir, exist_ok=True)
        self.returns, self.before = [], None

    @torch.no_grad()
    def episode(self, t, ret, length, sums, at_limit, timing):
        """An episode's end, t rows into the life."""
        ag, d, a, log = self.agent, self.d, self.args, self.writer.add_scalar
        worth, actor = ag.modules[d]
        ep = len(self.returns)
        self.returns.append(ret)
        log("charts/episodic_return", ret, t)
        log("charts/episodic_length", length, t)
        m = sums / length
        s, now = ag.life[d, t - length : t, : ag.columns[0]], (ag.s_mean[d].clone(), ag.s_std[d].clone())
        move = 0.0
        if self.before is not None:
            old = ActorNet(ag.columns[0], ag.A, a.act_width).to(s.device)
            old.load_state_dict(self.before[0])
            move = float((actor(s, *now) - old(s, *self.before[1])).square().mean().sqrt())
        self.before = {k: v.clone() for k, v in actor.state_dict().items()}, now
        rho, pay, limit, passed = float(ag.rho[d]), ret / length, at_limit / (length * ag.A), time.perf_counter() - self.t0
        sps = int(t / passed)
        log("charts/SPS", sps, t)
        for name, x in zip(("value/td_rmse", "value/td_mean", "value/std_q", "value/mean_q", "actor/grad_norm"), m):
            log(name, x, t)
        for name, x in {"value/rho": rho, "value/real_mean_pay": pay, "actor/rms_move_1k": move, "actor/act_at_limit": limit}.items():
            log(name, x, t)
        for phase, x in timing.items():
            log(f"timing/{phase}_s", x["total_s"], t)
        print(
            f"{self.tag}ep {ep:2d} (t={t:5d}) | ret={ret:+.1f} | rho={rho:+.2f} (real {pay:+.2f}) | std_q={m[2]:6.2f} td={m[0]:5.2f} "
            f"| move={move:.3f} lim={limit:.2f} | {passed:.1f}s ({sps} SPS)",
            flush=True,
        )
        if ep in self.AUDIT:
            cpu = lambda net: {k: v.cpu() for k, v in net.state_dict().items()}
            stats = dict(obs_mean=ag.s_mean, obs_std=ag.s_std, y_mean=ag.y_mean, y_std=ag.y_std)
            state = {"ep": ep, "step": t, "args": vars(a), "actor": cpu(actor), "worth": cpu(worth), "rho": rho}
            torch.save(state | {k: v[d].cpu().clone() for k, v in stats.items()}, os.path.join(self.dir, f"ckpt_ep{ep:02d}.pt"))

    def close(self):
        """Save the whole life's rows for offline inspection and auditing."""
        S, A, Sn, Y = (x.clone() for x in self.agent.life[self.d].cpu().split(self.agent.columns, 1))
        torch.save({"S": S, "A": A, "R": Y[:, -1].clone(), "Sn": Sn, "ep_returns": self.returns, "args": vars(self.args)}, os.path.join(self.dir, "life_rows.pt"))
        r = self.returns
        mean = lambda a, b: float(np.mean(r[a:b])) if len(r) >= b else float("nan")
        print(
            f"\n== Summary ({self.args.exp_name}, seed={self.args.seed}, act_std={self.args.act_std}): ep returns = {[round(x) for x in r]}\n"
            f"   mean eps 1..9 = {mean(1, 10):+.1f} | mean eps 10..19 = {mean(10, 20):+.1f} | best ep = {max(r, default=float('nan')):+.1f} "
            f"| total {time.perf_counter() - self.t0:.1f}s | saved to {self.dir} ==",
            flush=True,
        )
        self.writer.close()


def main():
    variants = expand(tyro.cli(Args))
    args = variants[0]  # for what the lives have in common
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    D, T = len(variants), args.total_timesteps
    if args.env_id != "HalfCheetah-v4":
        raise ValueError("HalfCheetah-v4 only (no early termination; s' bootstraps every physical step)")
    env = make_mujoco_vector_env(args.env_id, D, num_threads=D, copy=False)  # gym's own physics and pay, to the bit; an ended episode restarts within the step
    O, A = env.single_observation_space.shape[0], env.single_action_space.shape[0]

    t0 = time.perf_counter()
    agent = Agent(variants, O, A, torch.device("cuda"))
    print(f"== {D} live(s) of {T} turns: {', '.join(f'{v.exp_name} (seed={v.seed}, act_std={v.act_std})' for v in variants)}; built and captured in {time.perf_counter() - t0:.1f}s ==", flush=True)
    records = [Record(agent, d, t0, f"{v.exp_name} s{v.seed} | " if D > 1 else "") for d, v in enumerate(variants)]
    stats, timer = RunningStats(D, O), PhaseTimer()
    obs = env.reset(seed=[v.seed for v in variants])[0].copy()
    ret, length, at_limit = np.zeros(D), 0, np.zeros(D, dtype=int)
    acts = agent.first_act(obs)
    for t in range(1, T + 1):
        with timer.span("env", use_cuda=False):
            here, pay, _, ended, info = env.step(acts)
            done = bool(ended[0])  # no early termination: every life's episodes end together
            after = np.stack(info["final_observation"]) if done else here
        with timer.span("host", use_cuda=False):
            y = np.concatenate([after - obs, pay[:, None]], 1).astype(np.float32)
            at_limit += np.count_nonzero(np.abs(acts) >= 0.999, axis=1)
            agent.learn(np.concatenate([obs, acts, after, y], 1), here, stats.update(np.concatenate([obs, y], 1)))
            obs = here.copy()
        with timer.span("update", use_cuda=False):  # and the next acts
            acts = agent.act()
        ret += pay
        length += 1
        if done:
            sums, timing = agent.sums.cpu().numpy(), timer.summary()
            agent.sums.zero_()
            for d, record in enumerate(records):
                record.episode(t, float(ret[d]), length, sums[d], at_limit[d], timing)
            timer.reset()
            ret[:], length, at_limit[:] = 0.0, 0, 0
    for record in records:
        record.close()
    env.close()


if __name__ == "__main__":
    main()
