"""One life, every weight learnt at every turn (v6 = v4 with the term its row left out).

b(s,a) = r^(s,a) + h(f^(s,a)) is the body's word on an act; D(s,a) = R(s,a) - R(s,m) is what lived pay says b has wrong about it. For a lived row
    rho + h(s) + D(s,a) = r + h(s') + b(s,a') - b(s,a) + D(s,a'),        a' = clip(m + fresh noise), the rule's own act now,
and the actor climbs b + R. With h the worth of the rule this is the mean-pay equation itself, a change of variables with no weight between the two parts (Astra).
D = 0 is v4: the body's errors then stay in the slope the actor climbs for good. b = 0 is an advantage learnt from lived pay alone.
The slope of the row goes through h(s) and D(s,a) only. K = 1 body. No discount, no bonus. Set by hand: act_std, learning rates, update counts, widths, batch.
"""
import math
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import tyro
from torch.utils.tensorboard import SummaryWriter

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args:
    exp_name: str = "one_life_neural_v6"
    seed: int = 1
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 20000
    act_std: float = 0.1
    batch_size: int = 256
    bodies: int = 1
    """K, the nets whose mean is the body"""
    u_body: int = 8
    """updates a turn of each body"""
    u_h: int = 4
    u_act: int = 4
    lr_body: float = 1e-3
    wd_body: float = 1e-4
    lr_h: float = 3e-4
    lr_r: float = 3e-4
    lr_rho: float = 3e-3
    lr_act: float = 3e-4
    max_grad_norm: float = 0.5
    body_width: int = 256
    h_width: int = 256
    act_width: int = 128
    compile: bool = True
    save_dir: str = "/var/tmp/oab/lead/one_life_neural_v6"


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


class BodyNet(nn.Module):
    """Mean 1-step body: (s, a) -> normalized (ds, r), then unnormalized (r_hat, f_hat = s + ds_hat)."""

    def __init__(self, obs_dim: int, act_dim: int, width: int):
        super().__init__()
        self.net = make_mlp(obs_dim + act_dim, (width, width, width), obs_dim + 1, zero_last=True)

    def forward_norm(self, s: torch.Tensor, a: torch.Tensor, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        s_n = ((s - obs_mean) / obs_std).clamp(-10.0, 10.0)
        return self.net(torch.cat([s_n, a], dim=-1))

    def predict(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        y_mean: torch.Tensor,
        y_std: torch.Tensor,
    ):
        y_n = self.forward_norm(s, a, obs_mean, obs_std)
        y = y_n * y_std + y_mean
        return y[..., -1], s + y[..., :-1]


class ContrastNet(nn.Module):
    """R(s, a), read only through differences between acts at one place."""

    def __init__(self, obs_dim: int, act_dim: int, width: int):
        super().__init__()
        self.net = make_mlp(obs_dim + act_dim, (width, width), 1, zero_last=True)


class ValueNet(nn.Module):
    """Pure-state differential value h(s): no action input (Q_fake impossible)."""

    def __init__(self, obs_dim: int, width: int):
        super().__init__()
        self.net = make_mlp(obs_dim, (width, width), 1, zero_last=True)

    def forward(self, s: torch.Tensor, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        s_n = ((s - obs_mean) / obs_std).clamp(-10.0, 10.0)
        return self.net(s_n)[..., 0]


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
// One plain MLP: L hidden layers of Linear, LayerNorm, SiLU of width H, then a Linear. NI inputs, NO outputs. FP32, fixed summation orders, no float atomics.
// P: its parameters in the order of parameters(). W is (out, in) there, which a backward pass reads along its result; F holds every W once more as (in, out) for forward passes.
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
constexpr int SIZE = W0 + 3 * H + (L - 1) * STEP + NO * H + NO;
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
  static constexpr int C = ALL / O < 32 ? ALL / O : 32, N = (H + C - 1) / C;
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

// y (rows, NO) of x (rows, NI). tape, for the first `keep` rows: h (L, keep, H), z (L, keep, H), 1 / sigma (L, keep)
extern "C" __global__ void __launch_bounds__(512, 1) mlp_forward(const float* P, const weight_t* F, const float* x, float* y, float* tape, int rows, int keep) {
  __shared__ __align__(16) float at[R * H];
  __shared__ float part[PART], out[R * NO];
  const int t = threadIdx.x, s = t / T, u = t % T, first = blockIdx.x * R, row = first + s * OWN;
  float w[2][ROUND][K], a[OWN][K], m[OWN], v[OWN], b[3][K];
  Narrow<NO> last;
  send<NI>(F, w[0], 0, s, u);
  load<3>(P + pb(0), b, H, u);
  constexpr int WIDE = each_(NI) * teams_(NI);  // NI and a few zeros
  for (int q = t; q < R * WIDE; q += ALL) { int r = q / WIDE, i = q % WIDE; at[r * H + i] = first + r < rows && i < NI ? x[(first + r) * NI + i] : 0; }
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
  const int t = threadIdx.x, s = t / T, u = t % T, first = blockIdx.x * R, row = first + s * OWN;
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
// In a tile every thread sums 4 outputs x 8 inputs over an 8th of the rows, so that what it loads is used often; tiles are square, so that they read little. Then each block offers
// its share of the norm as one word with the launch's number and waits for the others': all must be resident at once (168 blocks for the largest net, two fit an SM).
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
  constexpr int U = 8;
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
extern "C" __global__ void __launch_bounds__(256, 2) mlp_learn(const float* x, const float* dy, const float* tape, const float* back, float* P, float* F, float* M, float* V, const float2* rate, int* step,
                                                               unsigned long long* share, unsigned* launches, float* norm, int rows, int updates, double b1_, double b2_, double shrink_, double clip_) {
  __shared__ float part[Q][TILE * TILE];
  constexpr int TT = CELLS * Q;
  const int t = threadIdx.x, c = t % CELLS, q = t / CELLS, N = rows / Q, blocks = gridDim.x, now = *step + 1;
  const unsigned launch = *launches + 1;
  int b = blockIdx.x, l = 0, i0 = 0, o0;
  while (l <= L && b >= tiles(l)) b -= tiles(l++);
  const bool weight = l <= L;
  if (weight) {
    const int in = nin(l);
    i0 = b % up(in, TILE) * TILE; o0 = b / up(in, TILE) * TILE;
    const int ci = c % (TILE / MI) * MI, co = c / (TILE / MI) * MO;
    float g[MI * MO];
    if (l == 0) cell<NI, H, false, true>(x, back, i0 + ci, o0 + co, q * N, N, g);
    else if (l < L) cell<H, H, true, true>(tape + (l - 1) * rows * H, back + l * rows * H, i0 + ci, o0 + co, q * N, N, g);
    else cell<H, NO, true, false>(tape + (l - 1) * rows * H, dy, i0 + ci, o0 + co, q * N, N, g);
#pragma unroll
    for (int e = 0; e < MI * MO; ++e) part[q][(co + e / MI) * TILE + ci + e % MI] = g[e];
  } else {
    l = b / up(H, TILE); o0 = b % up(H, TILE) * TILE;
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
  constexpr int EACH = TILE * TILE / TT;  // numbers a thread
  const int in = weight ? nin(l) : 0, out = nout(l), tr = t / (TILE / EACH), tc = t % (TILE / EACH) * EACH;
  const long at = weight ? pw(l) + (long)(o0 + tr) * in + i0 + tc : pb(l) + tr * H + o0 + tc;
  const int have = weight ? (o0 + tr < out ? in - i0 - tc : 0) : tr < (l < L ? 3 : 1) ? out - o0 - tc : 0;  // of the EACH, those that are
  float g[EACH], p[EACH], m[EACH], v[EACH], s = 0;
#pragma unroll
  for (int k = 0; k < EACH; ++k) { p[k] = m[k] = v[k] = 0; if (k < have) { p[k] = P[at + k]; m[k] = M[at + k]; v[k] = V[at + k]; } }
#pragma unroll
  for (int k = 0; k < EACH; ++k) {
    g[k] = 0;
#pragma unroll
    for (int j = 0; j < Q; ++j) g[k] += part[j][tr * TILE + tc + k];
    if (k >= have) g[k] = 0;
    s += g[k] * g[k];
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
    ((volatile unsigned long long*)share)[blockIdx.x] = (unsigned long long)launch << 32 | __float_as_uint(s);
  }
  const float2 lr = rate[now];
  s = 0;
  for (int b = t; b < blocks; b += TT) {
    unsigned long long w;
    do w = ((volatile unsigned long long*)share)[b]; while ((unsigned)(w >> 32) != launch);
    s += __uint_as_float((unsigned)w);
  }
#pragma unroll
  for (int b = 16; b; b >>= 1) s += __shfl_xor_sync(0xffffffff, s, b);
  __syncthreads();  // t = 0 has read its warp's part by now
  if (t % 32 == 0) part[0][t / 32] = s;
  __syncthreads();
  s = 0;
#pragma unroll
  for (int w = 0; w < TT / 32; ++w) s += part[0][w];
  s = sqrtf(s);
  if (t == 0 && blockIdx.x == 0) { norm[(now - 1) % updates] = s; *step = now; *launches = launch; }  // every block has read both: it has offered its share
  const float b1 = b1_, b2 = b2_, c1 = 1.0 - b1_, c2 = 1.0 - b2_, shrink = shrink_, scale = fminf((float)clip_ / (s + 1e-6f), 1.0f);
#pragma unroll
  for (int k = 0; k < EACH; ++k) {
    const float d = g[k] * scale;
    m[k] = b1 * m[k] + c1 * d;
    v[k] = b2 * v[k] + c2 * d * d;
    p[k] = p[k] * shrink - lr.x * m[k] / (sqrtf(v[k]) * lr.y + 1e-8f);
    if (k < have) {
      P[at + k] = p[k]; M[at + k] = m[k]; V[at + k] = v[k];
      if (weight) F[fw(l) + (long)(i0 + tc + k) * out + o0 + tr] = p[k];
    }
  }
}
"""


CHUNK = 500  # turns whose draws are made at once
FLAT = []  # every FlatNet, by the number its custom ops carry


class FlatNet:
    """One of the nets above, or a ModuleList of one shape, as flat vectors of which the modules' own parameters become views, with Adam's state and the kernels.

    net(x): outputs (rows, NO), or (nets, rows, NO) of a ModuleList, with frozen weights; slopes go through to x.
    net(x, learn=True): the pass to learn from, one before every ``adam``. For a ModuleList x is (nets, rows, NI) then. A loss's slope for net.out, the outputs of the
    first ``batch`` rows, is all that ``adam`` needs (rows after them are constants): dy = torch.autograd.grad(loss, net.out)[0]; net.adam(dy).
    """

    def __init__(self, modules, lr, betas, decay, clip, updates, turns, batch):
        self.lead = [len(modules)] if isinstance(modules, nn.ModuleList) else []  # of the shape of outputs
        modules = list(modules) if self.lead else [modules]
        self.nets, self.batch, params = len(modules), batch, [list(m.parameters()) for m in modules]
        linears = [m for m in modules[0].net if isinstance(m, nn.Linear)]
        NI, H, NO, L = self.NI, self.H, self.NO, self.L = linears[0].in_features, linears[0].out_features, linears[-1].out_features, len(linears) - 1
        assert H in (128, 256) and NI <= 64 and NO <= 64 and batch % 8 == 0 and all(m.in_features == m.out_features == H for m in linears[1:-1])
        zeros = lambda *n, **k: torch.zeros(*n, device=params[0][0].device, **k)
        sizes = [p.numel() for p in params[0]]
        self.P = zeros(self.nets, sum(sizes))
        for ps, flat in zip(params, self.P):
            for p, view in zip(ps, flat.split(sizes)):
                view.copy_(p.detach().flatten())
                p.data = view.view_as(p)
        self.weights = [(sum(sizes[:i]), p.shape) for i, p in enumerate(params[0]) if p.dim() == 2]
        self.F = zeros(self.nets, sum(o * i for _, (o, i) in self.weights))  # every weight once more, as (in, out)
        self.sync()
        self.M, self.V = torch.zeros_like(self.P), torch.zeros_like(self.P)
        self.step = zeros(self.nets, dtype=torch.int32)
        self.norm = zeros(self.nets, updates)  # of the gradients of a turn's updates, before the clip
        up = lambda n: -(-n // 32)
        self.tiles = sum(up(H if l else NI) * up(H if l < L else NO) for l in range(L + 1)) + L * up(H) + up(NO)  # blocks of mlp_learn
        self.share, self.launches = zeros(self.nets, self.tiles, dtype=torch.int64), zeros(self.nets, dtype=torch.int32)
        self.x, self.tape, self.back = zeros(self.nets, batch, NI), zeros(self.nets, batch * L * (2 * H + 1)), zeros(self.nets, 2 * L * batch * H)  # of the pass to learn from
        self.out = zeros(*self.lead, batch, NO).requires_grad_()
        t = np.arange(updates * (turns + 8), dtype=np.float64).clip(1)
        self.rate = torch.tensor(np.stack([lr / (1 - betas[0] ** t), (1 - betas[1] ** t) ** -0.5], 1), dtype=torch.float32, device=self.P.device)
        self.adam_args = [betas[0], betas[1], 1 - lr * decay, clip]
        self.state = [self.P, self.F, self.M, self.V, self.step, self.norm]
        self.kernels, self.number = {}, len(FLAT)
        FLAT.append(self)

    @torch.no_grad()
    def sync(self):
        """After writing P by hand."""
        for P, F in zip(self.P, self.F):
            F.copy_(torch.cat([P[at : at + o * i].view(o, i).T.flatten() for at, (o, i) in self.weights]))

    def launch(self, name, grid, args, R=4):
        """R: rows a block, for the passes."""
        if (name, R) not in self.kernels:
            sizes = "".join(f"#define {k} {v}\n" for k, v in dict(NI=self.NI, NO=self.NO, H=self.H, L=self.L, R=R).items())
            self.kernels[name, R] = torch.cuda._compile_kernel(sizes + KERNELS, name)
        self.kernels[name, R](grid=(grid, 1, 1), block=(256 if name == "mlp_learn" else 512, 1, 1), args=args)

    def __call__(self, x, learn=False):
        if learn:
            return _learn(self.out, x.detach(), self.number, [*x.shape[:-1], self.NO])
        keep = torch.is_grad_enabled() and x.requires_grad
        return _forward(x, self.number, [*self.lead, len(x), self.NO], [self.nets, len(x) * self.L * (2 * self.H + 1) if keep else 1])[0]

    def forward(self, k, x, y, tape, keep):
        R = 4 if len(x) <= 256 else 8
        self.launch("mlp_forward", -(-len(x) // R), [self.P[k], self.F[k], x, y, tape, len(x), keep], R)

    @torch.no_grad()
    def adam(self, dy):
        for k, dy in enumerate(dy.contiguous().view(self.nets, self.batch, self.NO)):
            self.launch("mlp_backward", self.batch // 4, [self.P[k], self.P[k], self.tape[k], dy, self.back[k], dy, self.batch, 1, 0])
            state = [x[k] for x in (self.P, self.F, self.M, self.V)] + [self.rate, self.step[k:], self.share[k], self.launches[k:], self.norm[k]]
            self.launch("mlp_learn", self.tiles, [self.x[k], dy, self.tape[k], self.back[k], *state, self.batch, self.norm.shape[1], *self.adam_args])


# The ops are told the shapes they return, as compiled losses are cached on disk by their graph, which has to name all that they depend on.
@torch.library.custom_op("one_life_neural_v6::forward", mutates_args=(), device_types="cuda")
def _forward(x: torch.Tensor, net: int, shape: list[int], tape_shape: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    n, x = FLAT[net], x.contiguous()
    y, tape = x.new_empty(shape), x.new_empty(tape_shape)
    for k in range(n.nets):
        n.forward(k, x, y[k] if n.lead else y, tape[k], len(x) if tape_shape[1] > 1 else 0)
    return y, tape


@torch.library.custom_op("one_life_neural_v6::learn", mutates_args=(), device_types="cuda")
def _learn(out: torch.Tensor, x: torch.Tensor, net: int, shape: list[int]) -> torch.Tensor:
    n, x = FLAT[net], x.contiguous()
    y = x.new_empty(shape)
    for k, (x, y_k) in enumerate(zip(x.view(n.nets, -1, n.NI), y.view(n.nets, -1, n.NO))):
        n.x[k].copy_(x[: n.batch])
        n.forward(k, x, y_k, n.tape[k], n.batch)
    return y


@torch.library.custom_op("one_life_neural_v6::backward", mutates_args=(), device_types="cuda")
def _backward(tape: torch.Tensor, dy: torch.Tensor, net: int, inputs: int) -> torch.Tensor:
    n, rows = FLAT[net], dy.shape[-2]
    assert rows % 4 == 0
    dx = dy.new_empty(n.nets, rows, inputs)
    for k, dy in enumerate(dy.contiguous().view(n.nets, rows, n.NO)):
        n.launch("mlp_backward", rows // 4, [n.P[k], n.P[k], tape[k], dy, dy, dx[k], rows, 0, 1])
    return dx


_forward.register_fake(lambda x, net, shape, tape_shape: (x.new_empty(shape), x.new_empty(tape_shape)))
_learn.register_fake(lambda out, x, net, shape: x.new_empty(shape))
_backward.register_fake(lambda tape, dy, net, inputs: dy.new_empty(len(tape), dy.shape[-2], inputs))


def _keep_tape(ctx, inputs, output):
    ctx.net, ctx.inputs = inputs[1], inputs[0].shape[-1]
    ctx.save_for_backward(output[1])


def _through(ctx, dy, _):
    dx = _backward(ctx.saved_tensors[0], dy, ctx.net, ctx.inputs)
    return dx.sum(0) if len(dx) > 1 else dx[0], None, None, None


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
    """The whole learner. ``learn`` hands it a row and launches the turn's graph; ``act`` waits for the act that turn ends in."""

    def __init__(self, args, obs_dim, act_dim, device, capture=True):
        self.args, self.A = args, act_dim
        O, A, T, B, self.split = obs_dim, act_dim, args.total_timesteps, args.batch_size, (args.bodies * args.u_body, args.u_h, args.u_act)
        zeros = lambda *n, **k: torch.zeros(*n, device=device, **k)
        self.modules = nn.ModuleList(BodyNet(O, A, args.body_width) for _ in range(args.bodies)).to(device), ValueNet(O, args.h_width).to(device), ActorNet(O, A, args.act_width).to(device), ContrastNet(O, A, args.h_width).to(device)
        self.body = FlatNet(self.modules[0], args.lr_body, (0.9, 0.999), args.wd_body, args.max_grad_norm, args.u_body, T, B)
        self.value = FlatNet(self.modules[1], args.lr_h, (0.0, 0.999), 0.0, args.max_grad_norm, args.u_h, T, B)
        self.actor = FlatNet(self.modules[2], args.lr_act, (0.9, 0.999), 0.0, args.max_grad_norm, args.u_act, T, B)
        self.contrast = FlatNet(self.modules[3], args.lr_r, (0.0, 0.999), 0.0, args.max_grad_norm, args.u_h, T, 2 * B)
        self.rho = zeros(())
        # What the host sends: the row s, a, s', y = (s' - s, r); the place now reached (s', or a new start); mean and std of s and y; the number of rows.
        self.columns = [O, A, O, O + 1]
        sizes = [sum(self.columns), O, O, O, O + 1, O + 1, 1]
        self.host_row, self.packet = torch.zeros(sum(sizes), pin_memory=True), zeros(sum(sizes))
        self.row, self.here, self.s_mean, self.s_std, self.y_mean, self.y_std, self.n = self.packet.split(sizes)
        self.host_act = torch.zeros(A + 1, pin_memory=True)
        self.inbox, self.outbox, self.turn_count = self.host_row.numpy(), self.host_act.numpy(), 0
        self.life = zeros(T, sum(self.columns))
        self.rng = torch.Generator(device=device).manual_seed(args.seed + 100)
        self.draws, self.act_noise = zeros(CHUNK, sum(self.split), B, dtype=torch.int32), zeros(CHUNK, A)
        self.row_noise = zeros(CHUNK, args.u_h + args.u_act, B, A)  # of the acts a' the value and the actor score
        self.sums, self.guess = zeros(10, dtype=torch.float64), zeros(O + 1)
        self.publish = torch.cuda._compile_kernel(PUBLISH, "publish")
        if args.compile:
            torch._dynamo.config.trace_autograd_ops = True  # a loss and its slope in one compiled call
            for name in ("lessons", "body_step", "value_known", "value_step", "actor_step", "choose", "foresee", "measure"):
                setattr(self, name, torch.compile(getattr(self, name), fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
        self.state = [*self.body.state, *self.value.state, *self.contrast.state, *self.actor.state, self.rho, self.packet, self.life, self.sums, self.guess]
        self.launch = self.turn
        if capture:
            self.inbox[-1] = 1
            self.launch = capture_steps([self.turn], optimizers=[], state_tensors=self.state)[0].replay
            torch.cuda.synchronize()
            self.outbox[:] = 0  # the rehearsal's act must not be taken for the first turn's

    # ---- What is computed. learn=True marks the net a gradient is for; every other net is frozen there. ----
    def norm(self, s):
        return ((s - self.s_mean) / self.s_std).clamp(-10.0, 10.0)

    def policy(self, s, learn=False):
        return Box.apply(self.actor(self.norm(s), learn))

    def mean_body(self, s, a):
        x = torch.cat([self.norm(s), a], -1)
        return self.body(x).mean(0) * self.y_std + self.y_mean

    def world(self, s, a):
        """Pay and next place, the mean of the bodies."""
        y = self.mean_body(s, a)
        return y[:, -1], s + y[:, :-1]

    def body_loss(self, sa, want):
        """The bodies side by side, each with its own batch (bodies, batch, .): each learns from the mean over its own."""
        err2 = (self.body(sa, learn=True) - want).square()
        return err2.mean((1, 2)).sum(), err2

    @torch.no_grad()
    def value_known(self, s, a, sn, e):
        """What the value's row needs of body and actor, which stay put while h and R learn: all of the turn's batches at once."""
        m = self.policy(s)
        ap = (m + e).clamp(-1.0, 1.0)
        (rm, ra), (fm, fa) = (x.chunk(2) for x in self.world(torch.cat([s, s]), torch.cat([ap, a])))
        cut = lambda x: x.unflatten(0, (self.args.u_h, -1))
        acts = torch.cat([cut(torch.cat([self.norm(s), x], -1)) for x in (a, m, ap)], 1)
        return torch.cat([cut(self.norm(x)) for x in (s, sn, fm, fa)], 1), acts, cut(rm), cut(ra)

    def value_loss(self, places, acts, r, rm, ra, rho):
        h, h_sn, h_fm, h_fa = self.value(places, learn=True)[:, 0].chunk(4)
        R, R_m, R_ap = self.contrast(acts, learn=True)[:, 0].chunk(3)
        D = R - R_m
        with torch.no_grad():
            corr = (rm + h_fm) - (ra + h_fa)
            delta = r + h_sn + corr + (R_ap - R_m) - rho - h - D
            target, target_D = h + delta - h.mean(), D + delta
            rho = rho + self.args.lr_rho * delta.mean()
        return 0.5 * ((h - target).square() + (D - target_D).square()).mean(), rho, delta, corr, h, D

    def actor_loss(self, s, e):
        a = (self.policy(s, learn=True) + e).clamp(-1.0, 1.0)
        r, f = self.world(s, a)
        return -(r + self.value(self.norm(f))[:, 0] + self.contrast(torch.cat([self.norm(s), a], -1))[:, 0]).mean()

    @torch.no_grad()
    def choose(self):
        k = (self.n.long() - 1) % CHUNK
        return (self.policy(self.here[None]) + self.args.act_std * self.act_noise[k]).clamp(-1.0, 1.0)

    # ---- How it is run ----
    @torch.no_grad()
    def lessons(self):
        """The turn's batches, the newest row first in each: (s, a), y as the body meets them, then the rows of the value and the actor."""
        n = self.n.long()
        at = (self.draws[(n - 1) % CHUNK][0].long() * n) >> 31
        at = torch.cat([(n - 1).expand(len(at), 1), at[:, 1:]], 1)
        b, h, p = self.life[at].split(self.split)
        s, a, _, y = b.split(self.columns, -1)
        hs, ha, hsn, hy = h.flatten(0, 1).split(self.columns, -1)
        return torch.cat([self.norm(s), a], -1), (y - self.y_mean) / self.y_std, hs, ha, hsn, hy[:, -1].view(h.shape[:2]), p[..., : self.columns[0]], self.args.act_std * self.row_noise[(n - 1) % CHUNK][0]

    def body_step(self, *lesson):
        loss, err2 = self.body_loss(*lesson)
        return torch.autograd.grad(loss, self.body.out)[0], err2.detach()

    def value_step(self, *lesson):
        loss, rho, delta, corr, h, D = self.value_loss(*lesson)
        return *torch.autograd.grad(loss, (self.value.out, self.contrast.out)), rho, delta, corr, h.detach(), D.detach()

    def actor_step(self, s, e):
        return torch.autograd.grad(self.actor_loss(s, e), self.actor.out)[0]

    @torch.no_grad()
    def foresee(self, a):
        """The body's guess of the next row, before it is seen."""
        return self.mean_body(self.here[None], a)[0]

    @torch.no_grad()
    def measure(self, err2, delta, corr, h, D, norms):
        """body/dyn_mse_norm, body/rew_mse_norm, td_rmse, corr rms, std h, mean h, the actor's gradient norm; squared error of the last guess: places, pay."""
        miss = (self.guess - self.row[-self.columns[-1] :]).square() * (self.n > 1)
        rms = lambda x: x.square().mean(1).sqrt().mean()
        return torch.stack([err2[..., :-1].mean(), err2[..., -1].mean(), rms(delta), rms(corr), h.std(1).mean(), h.mean(), norms.mean(), miss[:-1].sum(), miss[-1], rms(D)]).double()

    def turn(self):
        self.packet.copy_(self.host_row, non_blocking=True)
        self.life.index_copy_(0, self.n.long() - 1, self.row[None])
        sa, want, s, a, sn, r, s_actor, noise = self.lessons()
        U = self.args.u_h
        errors, values, rho = [], [], self.rho
        sa, want = (x.unflatten(0, (self.args.u_body, self.args.bodies)) for x in (sa, want))
        for u in range(self.args.u_body):
            G, err2 = self.body_step(sa[u], want[u])
            self.body.adam(G)
            errors.append(err2)
        places, acts, rm, ra = self.value_known(s, a, sn, noise[:U].flatten(0, 1))
        for u in range(self.args.u_h):
            G, G_R, rho, *seen = self.value_step(places[u], acts[u], r[u], rm[u], ra[u], rho)
            self.value.adam(G)
            self.contrast.adam(G_R)
            values.append(seen)
        self.rho.copy_(rho)
        for u in range(self.args.u_act):
            self.actor.adam(self.actor_step(s_actor[u], noise[U + u]))
        act = self.choose()
        self.publish(grid=(1, 1, 1), block=(1, 1, 1), args=[act.contiguous(), self.n, self.host_act, self.A])
        # The host has its act: the rest runs beside the physics.
        self.sums.add_(self.measure(torch.stack(errors), *(torch.stack(x) for x in zip(*values)), self.actor.norm))
        self.guess.copy_(self.foresee(act))

    def draw(self):
        self.draws.random_(generator=self.rng)
        self.act_noise.normal_(generator=self.rng)
        self.row_noise.normal_(generator=self.rng)

    def first_act(self, s):
        """Before any row: norms are 0 and 1, as in v1."""
        m = self.modules[2](torch.from_numpy(s.astype(np.float32)).to(self.life.device)[None], torch.zeros_like(self.s_mean), torch.ones_like(self.s_std))[0]
        noise = torch.randn(self.A, device=m.device, generator=self.rng)
        return (m + self.args.act_std * noise).clamp(-1.0, 1.0).detach().cpu().numpy()

    def learn(self, row, here, norms):
        """row: s, a, s', y. here: where the next act is taken. norms: mean and std of s, then of y, this row counted."""
        if self.turn_count % CHUNK == 0:
            self.draw()
        self.turn_count += 1
        for part, x in zip(np.split(self.inbox, [len(row), len(row) + len(here), len(self.inbox) - 1]), (row, here, norms, self.turn_count)):
            part[:] = x
        self.launch()

    def act(self):
        outbox, turn = self.outbox, self.turn_count
        while outbox[-1] != turn:
            pass
        return outbox[:-1].copy()


class RunningStats:
    """Exact online Welford mean/std in float64 of (s, y), given out as float32: mean s, std s, mean y, std y."""

    def __init__(self, obs_dim, min_std=1e-2):
        self.n, self.O, self.min_std = 0, obs_dim, min_std
        self.mean, self.m2 = np.zeros((2, 2 * obs_dim + 1))

    def update(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)
        std = np.maximum(np.sqrt(self.m2 / (self.n - 1)), self.min_std) if self.n > 1 else np.ones_like(self.mean)
        O = self.O
        return np.concatenate([self.mean[:O], std[:O], self.mean[O:], std[O:]])


def main():
    args = tyro.cli(Args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    if args.env_id != "HalfCheetah-v4":
        raise ValueError("HalfCheetah-v4 only (no early termination; buf_sn bootstraps every physical step)")
    env = gym.make(args.env_id)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    assert obs_dim == 17 and act_dim == 6

    run_name = f"{args.env_id}__{args.exp_name}__s{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

    ckpt_dir = f"{args.save_dir}_K{args.bodies}_s{args.seed}_std{args.act_std}"
    os.makedirs(ckpt_dir, exist_ok=True)
    audit_eps = {2, 5, 10, 15, 19, 29, 39, 49}

    t0 = time.perf_counter()
    agent = Agent(args, obs_dim, act_dim, device)
    bodies, value, actor, contrast = agent.modules
    stats, T = RunningStats(obs_dim), args.total_timesteps

    def slope_split_diag(s_eval: torch.Tensor):
        om, osd, ym, ysd = agent.s_mean, agent.s_std, agent.y_mean, agent.y_std
        with torch.no_grad():
            m0 = actor(s_eval, om, osd)
        a_v = m0.detach().clone().requires_grad_(True)
        rm, fm = (sum(x) / len(bodies) for x in zip(*(b.predict(s_eval, a_v, om, osd, ym, ysd) for b in bodies)))
        g_pay = torch.autograd.grad(rm.sum(), a_v, retain_graph=True)[0].detach()
        g_h = torch.autograd.grad(value(fm, om, osd).sum(), a_v)[0].detach()
        rms_p = float(g_pay.square().mean().sqrt().item())
        rms_h = float(g_h.square().mean().sqrt().item())
        cos_ph = float(nn.functional.cosine_similarity(g_pay.flatten(), g_h.flatten(), dim=0).item()) if rms_p > 0 and rms_h > 0 else 0.0
        return rms_p, rms_h, cos_ph

    obs, _ = env.reset(seed=args.seed)
    timer = PhaseTimer()
    built = time.perf_counter() - t0
    ep_ret, ep_len, ep_idx = 0.0, 0, 0
    ep_returns = []
    Y = np.zeros((args.total_timesteps, obs_dim + 1))  # the life's (s' - s, r) in float64, for the variances the unseen error is held against
    at_limit_cnt = 0
    prev_ep_actor_state = None
    prev_ep_obs_norm = None
    a_np = agent.first_act(obs)

    print(f"== Starting {args.exp_name} (seed={args.seed}, T={T}, act_std={args.act_std}, compile={args.compile}), built and captured in {built:.1f}s ==", flush=True)
    for t in range(T):
        with timer.span("env", use_cuda=False):
            next_obs, rew, terminated, truncated, _ = env.step(a_np)
            done = terminated or truncated
            here = env.reset()[0] if done else next_obs
        with timer.span("host", use_cuda=False):
            Y[t, :-1], Y[t, -1] = next_obs - obs, rew
            y = Y[t].astype(np.float32)
            at_limit_cnt += np.count_nonzero(np.abs(a_np) >= 0.999)
            agent.learn(np.concatenate([obs, a_np, next_obs, y]), here, stats.update(np.concatenate([obs, y])))
        with timer.span("update", use_cuda=False):  # and the next act
            a_np = agent.act()

        ep_ret += float(rew)
        ep_len += 1
        if done:
            writer.add_scalar("charts/episodic_return", ep_ret, t + 1)
            writer.add_scalar("charts/episodic_length", ep_len, t + 1)
            ep_returns.append(ep_ret)

            # Diagnostics at end of each 1000-step episode
            sums = agent.sums.cpu().numpy()
            agent.sums.zero_()
            m_avg = sums[:7] / ep_len
            n_un = max(ep_len - (1 if ep_idx == 0 else 0), 1)
            y_ep = Y[t + 1 - ep_len : t + 1][1 if ep_idx == 0 else 0 :]
            dyn_var = max(float(np.sum(np.mean(y_ep[:, :-1] ** 2, 0) - np.mean(y_ep[:, :-1], 0) ** 2)), 1e-12)
            rew_var = max(float(np.mean(y_ep[:, -1] ** 2) - np.mean(y_ep[:, -1]) ** 2), 1e-12)
            dyn_r2 = 1.0 - (sums[7] / n_un) / dyn_var
            rew_r2 = 1.0 - (sums[8] / n_un) / rew_var

            s_ep = agent.life[t + 1 - ep_len : t + 1, :obs_dim]
            rms_pay, rms_h, cos_ph = slope_split_diag(s_ep)
            rms_move = 0.0
            if prev_ep_actor_state is not None:
                with torch.no_grad():
                    m_now = actor(s_ep, agent.s_mean, agent.s_std)
                    tmp_actor = ActorNet(obs_dim, act_dim, args.act_width).to(device)
                    tmp_actor.load_state_dict(prev_ep_actor_state)
                    m_old = tmp_actor(s_ep, prev_ep_obs_norm[0], prev_ep_obs_norm[1])
                    rms_move = float((m_now - m_old).square().mean().sqrt().item())
            prev_ep_actor_state = {k: v.detach().clone() for k, v in actor.state_dict().items()}
            prev_ep_obs_norm = (agent.s_mean.detach().clone(), agent.s_std.detach().clone())
            frac_lim = at_limit_cnt / (ep_len * act_dim)
            at_limit_cnt = 0

            rho_val = float(agent.rho)
            real_pay = ep_ret / ep_len
            sps = int((t + 1) / (time.perf_counter() - t0))
            writer.add_scalar("charts/SPS", sps, t + 1)
            writer.add_scalar("body/dyn_mse_norm", m_avg[0], t + 1)
            writer.add_scalar("body/rew_mse_norm", m_avg[1], t + 1)
            writer.add_scalar("body/unseen_dyn_r2", dyn_r2, t + 1)
            writer.add_scalar("body/unseen_rew_r2", rew_r2, t + 1)
            writer.add_scalar("value/td_rmse", m_avg[2], t + 1)
            writer.add_scalar("value/corr_term_rms", m_avg[3], t + 1)
            writer.add_scalar("value/contrast_rms", sums[9] / ep_len, t + 1)
            writer.add_scalar("value/std_h", m_avg[4], t + 1)
            writer.add_scalar("value/mean_h", m_avg[5], t + 1)
            writer.add_scalar("value/rho", rho_val, t + 1)
            writer.add_scalar("value/real_mean_pay", real_pay, t + 1)
            writer.add_scalar("actor/grad_norm", m_avg[6], t + 1)
            writer.add_scalar("actor/rms_move_1k", rms_move, t + 1)
            writer.add_scalar("actor/act_at_limit", frac_lim, t + 1)
            writer.add_scalar("actor/grad_pay_rms", rms_pay, t + 1)
            writer.add_scalar("actor/grad_h_rms", rms_h, t + 1)
            writer.add_scalar("actor/cos_pay_h", cos_ph, t + 1)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], t + 1)
            timer.reset()

            elapsed = time.perf_counter() - t0
            print(
                f"ep {ep_idx:2d} (t={t+1:5d}) | ret={ep_ret:+7.1f} | rho={rho_val:+.2f} (real {real_pay:+.2f}) "
                f"| std_h={m_avg[4]:5.2f} td={m_avg[2]:5.2f} corr={m_avg[3]:4.2f} D={sums[9] / ep_len:4.2f} "
                f"| bodyR2(d={dyn_r2:.3f},r={rew_r2:.3f}) | rms(p={rms_pay:.2f},h={rms_h:.2f}) cos={cos_ph:+.2f} "
                f"| move={rms_move:.3f} lim={frac_lim:.2f} | {elapsed:.1f}s ({sps} SPS)",
                flush=True,
            )

            if ep_idx in audit_eps:
                torch.save(
                    {
                        "ep": ep_idx,
                        "step": t + 1,
                        "args": vars(args),
                        "contrast": {k: v.cpu() for k, v in contrast.state_dict().items()},
                        "actor": {k: v.cpu() for k, v in actor.state_dict().items()},
                        "value": {k: v.cpu() for k, v in value.state_dict().items()},
                        "body": {k: v.cpu() for k, v in bodies[0].state_dict().items()},
                        "bodies": [{k: v.cpu() for k, v in b.state_dict().items()} for b in bodies],
                        "rho": rho_val,
                        "obs_mean": agent.s_mean.cpu(),
                        "obs_std": agent.s_std.cpu(),
                        "y_mean": agent.y_mean.cpu(),
                        "y_std": agent.y_std.cpu(),
                    },
                    os.path.join(ckpt_dir, f"ckpt_ep{ep_idx:02d}.pt"),
                )

            ep_ret, ep_len = 0.0, 0
            ep_idx += 1
        obs = here

    # Save full life replay rows for offline inspection & auditing
    S, A, Sn, Yf = (x.clone() for x in agent.life.cpu().split(agent.columns, 1))
    torch.save(
        {
            "S": S,
            "A": A,
            "R": Yf[:, -1].clone(),
            "Sn": Sn,
            "ep_returns": ep_returns,
            "args": vars(args),
        },
        os.path.join(ckpt_dir, "life_rows.pt"),
    )
    mean_1_9 = float(np.mean(ep_returns[1:10])) if len(ep_returns) >= 10 else float("nan")
    mean_10_19 = float(np.mean(ep_returns[10:20])) if len(ep_returns) >= 20 else float("nan")
    print(
        f"\n== Summary ({args.exp_name}, seed={args.seed}, act_std={args.act_std}): "
        f"ep returns = {[round(x) for x in ep_returns]}\n"
        f"   mean eps 1..9 = {mean_1_9:+.1f} | mean eps 10..19 = {mean_10_19:+.1f} | "
        f"best ep = {max(ep_returns):+.1f} | total {time.perf_counter()-t0:.1f}s | saved to {ckpt_dir} ==",
        flush=True,
    )
    writer.close()
    env.close()


if __name__ == "__main__":
    main()
