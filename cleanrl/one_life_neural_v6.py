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
from functools import partial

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
#define INL __device__ __forceinline__
constexpr int W0 = H * NI, STEP = H * H + 3 * H;
INL constexpr int pw(int l) { return l ? W0 + 3 * H + (l - 1) * STEP : 0; }          // weight of layer l, L being the last
INL constexpr int pb(int l) { return pw(l) + (l == 0 ? W0 : l < L ? H * H : NO * H); }  // its bias; the scale and shift of the norm follow
INL constexpr int fw(int l) { return l ? W0 + (l - 1) * H * H : 0; }
constexpr int SIZE = W0 + 3 * H + (L - 1) * STEP + NO * H + NO;
constexpr int K = H / T, WARPS = T / 32;  // units a thread owns

template <int U> INL void load(const float* m, float (&w)[U][K], int stride, int t) {
#pragma unroll
  for (int c = 0; c < U; ++c) {
    const float* p = m + c * stride + t * K;
    if constexpr (K == 4) { float4 v = *(const float4*)p; w[c][0] = v.x; w[c][1] = v.y; w[c][2] = v.z; w[c][3] = v.w; }
    else if constexpr (K == 2) { float2 v = *(const float2*)p; w[c][0] = v.x; w[c][1] = v.y; }
    else w[c][0] = *p;
  }
}
template <int U> INL void take(const float* m, const float* x, float (&a)[R][K], int t) {
  float w[U][K];
  load<U>(m, w, H, t);
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int c = 0; c < U; ++c) {
      float v = x[r * H + c];
#pragma unroll
      for (int k = 0; k < K; ++k) a[r][k] = fmaf(w[c][k], v, a[r][k]);
    }
}
// a = x m for m (N, H): every thread K results of each of R rows
template <int N> INL void wide(const float* m, const float* x, float (&a)[R][K], int t) {
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int k = 0; k < K; ++k) a[r][k] = 0;
  constexpr int U = 32;
  for (int i = 0; i + U <= N; i += U) take<U>(m + i * H, x + i, a, t);
  if constexpr (N % U) take<N % U>(m + N / U * U * H, x + N / U * U, a, t);
}
// y = x m for m (H, O), O small: threads share the H inputs out, then their parts are summed. Result of (r, o) at y[r * O + o].
template <int O> INL void narrow(const float* m, const float* x, float* part, float* y, const float* add, int t) {
  constexpr int C = T / O < 32 ? T / O : 32, N = (H + C - 1) / C;
  int c = t / O, o = t % O;
  if (c < C) {
    float a[R], w[N];
#pragma unroll
    for (int r = 0; r < R; ++r) a[r] = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) { int i = c * N + j; w[j] = i < H ? m[i * O + o] : 0; }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int j = 0; j < N; ++j) { int i = c * N + j; a[r] = fmaf(w[j], i < H ? x[r * H + i] : 0, a[r]); }
      part[(r * O + o) * C + c] = a[r];
    }
  }
  __syncthreads();
  for (int q = t; q < R * O; q += T) {
    float s = 0;
#pragma unroll
    for (int j = 0; j < C; ++j) s += part[q * C + j];
    y[q] = s + (add ? add[q % O] : 0);
  }
}
// every thread's v[r] summed over the block
template <int M> INL void sums(float (&v)[M], float* part, int t) {
#pragma unroll
  for (int r = 0; r < M; ++r) {
#pragma unroll
    for (int b = 16; b; b >>= 1) v[r] += __shfl_xor_sync(0xffffffff, v[r], b);
    if (t % 32 == 0) part[r * WARPS + t / 32] = v[r];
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
constexpr int PART = 32 * R * (NI > NO ? NI : NO) > 2 * R * WARPS ? 32 * R * (NI > NO ? NI : NO) : 2 * R * WARPS;

// y (rows, NO) of x (rows, NI). tape, for the first `keep` rows: h (L, keep, H), z (L, keep, H), 1 / sigma (L, keep)
extern "C" __global__ void mlp_forward(const float* P, const float* F, const float* x, float* y, float* tape, int rows, int keep) {
  __shared__ __align__(16) float at[R * H];
  __shared__ float part[PART];
  int t = threadIdx.x, row = blockIdx.x * R;
  for (int q = t; q < R * NI; q += T) { int r = q / NI; at[r * H + q % NI] = row + r < rows ? x[(row + r) * NI + q % NI] : 0; }
  __syncthreads();
  float a[R][K], m[R], v[R];
#pragma unroll
  for (int l = 0; l < L; ++l) {
    if (l) wide<H>(F + fw(l), at, a, t); else wide<NI>(F, at, a, t);
    __syncthreads();
    float b[3][K];
    load<3>(P + pb(l), b, H, t);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      m[r] = 0;
#pragma unroll
      for (int k = 0; k < K; ++k) { a[r][k] += b[0][k]; m[r] += a[r][k]; }
    }
    sums<R>(m, part, t);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      v[r] = 0;
#pragma unroll
      for (int k = 0; k < K; ++k) { a[r][k] -= m[r] / H; v[r] += a[r][k] * a[r][k]; }
    }
    sums<R>(v, part, t);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float inv = 1.0f / sqrtf(v[r] / H + 1e-5f);
      bool kept = row + r < keep;
      if (kept && t == 0) tape[2 * L * keep * H + l * keep + row + r] = inv;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        int i = t * K + k;
        float z = a[r][k] * inv, u = z * b[1][k] + b[2][k], h = u / (1.0f + expf(-u));
        at[r * H + i] = h;
        if (kept) { tape[(l * keep + row + r) * H + i] = h; tape[((L + l) * keep + row + r) * H + i] = z; }
      }
    }
    __syncthreads();
  }
  __shared__ float out[R * NO];
  narrow<NO>(F + fw(L), at, part, out, P + pb(L), t);
  __syncthreads();
  for (int q = t; q < R * NO; q += T) if (row + q / NO < rows) y[row * NO + q] = out[q];
}

// From dy (rows, NO): what reaches every layer's linear output, d (L, rows, H), and its norm's output, e (L, rows, H), as `back`; what reaches x, as dx if `through`
extern "C" __global__ void mlp_backward(const float* P, const float* tape, const float* dy, float* back, float* dx, int rows, int params, int through) {
  __shared__ __align__(16) float at[R * H];
  __shared__ float part[PART];
  int t = threadIdx.x, row = blockIdx.x * R;
  for (int q = t; q < R * NO; q += T) at[q / NO * H + q % NO] = dy[row * NO + q];
  __syncthreads();
  float a[R][K], s[2 * R];
#pragma unroll
  for (int l = L - 1; l >= 0; --l) {
    if (l == L - 1) wide<NO>(P + pw(L), at, a, t); else wide<H>(P + pw(l + 1), at, a, t);
    __syncthreads();
    float b[2][K], z[R][K], inv[R];
    load<2>(P + pb(l) + H, b, H, t);
    load<R>(tape + ((L + l) * rows + row) * H, z, H, t);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      inv[r] = tape[2 * L * rows * H + l * rows + row + r];
      s[r] = s[R + r] = 0;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        float u = z[r][k] * b[0][k] + b[1][k], g = 1.0f / (1.0f + expf(-u)), e = a[r][k] * g * (1.0f + u * (1.0f - g));
        if (params) back[((L + l) * rows + row + r) * H + t * K + k] = e;
        a[r][k] = e * b[0][k];
        s[r] += a[r][k];
        s[R + r] += a[r][k] * z[r][k];
      }
    }
    sums<2 * R>(s, part, t);
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int k = 0; k < K; ++k) {
        float d = (a[r][k] - s[r] / H - z[r][k] * (s[R + r] / H)) * inv[r];
        at[r * H + t * K + k] = d;
        if (params) back[(l * rows + row + r) * H + t * K + k] = d;
      }
    __syncthreads();
  }
  if (through) {
    __shared__ float out[R * NI];
    narrow<NI>(P, at, part, out, nullptr, t);
    __syncthreads();
    for (int q = t; q < R * NI; q += T) dx[row * NI + q] = out[q];
  }
}

// The gradient of every parameter, G laid out as P, a tile a block: 16 outputs by 64 inputs of a weight, or 64 units of a layer's bias, scale and shift.
constexpr int OT = 16, IT = 64, TG = 512, Q = TG / IT;
INL constexpr int up(int a, int b) { return (a + b - 1) / b; }
INL constexpr int nin(int l) { return l ? H : NI; }
INL constexpr int nout(int l) { return l < L ? H : NO; }
INL constexpr int tiles(int l) { return up(nout(l), OT) * up(nin(l), IT); }
extern "C" __global__ void mlp_gradient(const float* x, const float* dy, const float* tape, const float* back, float* G, int rows) {
  __shared__ float part[Q][IT * OT];
  int t = threadIdx.x, i = t % IT, q = t / IT, b = blockIdx.x, l = 0, N = rows / Q;
  while (l <= L && b >= tiles(l)) b -= tiles(l++);
  if (l <= L) {
    int in = nin(l), out = nout(l), i0 = b % up(in, IT) * IT + i, o0 = b / up(in, IT) * OT;
    const float* left = l ? tape + (l - 1) * rows * H : x;
    const float* right = l < L ? back + l * rows * H : dy;
    float g[OT];
#pragma unroll
    for (int o = 0; o < OT; ++o) g[o] = 0;
    if (i0 < in) {
      if (out >= OT && out % 4 == 0) {
#pragma unroll 8
        for (int r = q * N; r < (q + 1) * N; ++r) {
          float v = left[r * in + i0];
#pragma unroll
          for (int o = 0; o < OT; o += 4) {
            float4 d = *(const float4*)(right + r * out + o0 + o);
            g[o] = fmaf(d.x, v, g[o]); g[o + 1] = fmaf(d.y, v, g[o + 1]); g[o + 2] = fmaf(d.z, v, g[o + 2]); g[o + 3] = fmaf(d.w, v, g[o + 3]);
          }
        }
      } else {
#pragma unroll 8
        for (int r = q * N; r < (q + 1) * N; ++r) {
          float v = left[r * in + i0];
#pragma unroll
          for (int o = 0; o < OT; ++o) if (o0 + o < out) g[o] = fmaf(right[r * out + o0 + o], v, g[o]);
        }
      }
    }
#pragma unroll
    for (int o = 0; o < OT; ++o) part[q][o * IT + i] = g[o];
    __syncthreads();
    for (int e = t; e < IT * OT; e += TG) {
      int ii = b % up(in, IT) * IT + e % IT, oo = o0 + e / IT;
      float s = 0;
#pragma unroll
      for (int j = 0; j < Q; ++j) s += part[j][e];
      if (ii < in && oo < out) G[pw(l) + oo * in + ii] = s;
    }
  } else {
    l = b / up(H, IT);
    float g[3] = {0, 0, 0};
    int o = b % up(H, IT) * IT + i;
    if (l < L) {
#pragma unroll 8
      for (int r = q * N; r < (q + 1) * N; ++r) {
        float e = back[((L + l) * rows + r) * H + o];
        g[0] += back[(l * rows + r) * H + o];
        g[1] = fmaf(e, tape[((L + l) * rows + r) * H + o], g[1]);
        g[2] += e;
      }
    } else if (o < NO) {
      for (int r = q * N; r < (q + 1) * N; ++r) g[0] += dy[r * NO + o];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) part[q][j * IT + i] = g[j];
    __syncthreads();
    if (q < (l < L ? 3 : 1) && (l < L || o < NO)) {
      float s = 0;
#pragma unroll
      for (int j = 0; j < Q; ++j) s += part[j][q * IT + i];
      G[pb(l) + q * H + o] = s;
    }
  }
}

// Clip by the norm of the whole gradient, then Adam(W). All blocks are resident at once (under 200 of 256 threads), so they can wait for one another's share of
// the norm. rate[step] = (lr / (1 - b1^step), 1 / sqrt(1 - b2^step)).
extern "C" __global__ void mlp_adam(float* P, float* F, float* M, float* V, const float* G, const float2* rate, int* step, float* share, unsigned* arrived, float* norm, int updates,
                                    double b1_, double b2_, double shrink_, double clip_) {
  constexpr int TA = 256, EACH = 4;
  __shared__ float part[TA / 32];
  int t = threadIdx.x, at = blockIdx.x * TA * EACH + t * EACH, blocks = gridDim.x;
  float g[EACH], p[EACH], m[EACH], v[EACH], s = 0;
  int now = *step + 1;
  float2 lr = rate[now];
#pragma unroll
  for (int k = 0; k < EACH; ++k) {
    bool in = at + k < SIZE;
    g[k] = in ? G[at + k] : 0; p[k] = in ? P[at + k] : 0; m[k] = in ? M[at + k] : 0; v[k] = in ? V[at + k] : 0;
    s += g[k] * g[k];
  }
#pragma unroll
  for (int b = 16; b; b >>= 1) s += __shfl_xor_sync(0xffffffff, s, b);
  if (t % 32 == 0) part[t / 32] = s;
  __syncthreads();
  if (t == 0) {
    s = 0;
#pragma unroll
    for (int w = 0; w < TA / 32; ++w) s += part[w];
    ((volatile float*)share)[blockIdx.x] = s;
    __threadfence();
    unsigned goal = (atomicAdd(arrived, 1u) / blocks + 1) * blocks;
    while ((int)(*(volatile unsigned*)arrived - goal) < 0) {}
    __threadfence();
  }
  __syncthreads();
  s = 0;
  for (int b = t; b < blocks; b += TA) s += ((volatile float*)share)[b];
#pragma unroll
  for (int b = 16; b; b >>= 1) s += __shfl_xor_sync(0xffffffff, s, b);
  if (t % 32 == 0) part[t / 32] = s;
  __syncthreads();
  s = 0;
#pragma unroll
  for (int w = 0; w < TA / 32; ++w) s += part[w];
  s = sqrtf(s);
  if (t == 0 && blockIdx.x == 0) { norm[(now - 1) % updates] = s; *step = now; }
  float b1 = b1_, b2 = b2_, c1 = 1.0 - b1_, c2 = 1.0 - b2_, shrink = shrink_, scale = fminf((float)clip_ / (s + 1e-6f), 1.0f);
#pragma unroll
  for (int k = 0; k < EACH; ++k) {
    int j = at + k;
    if (j >= SIZE) break;
    float d = g[k] * scale;
    m[k] = b1 * m[k] + c1 * d;
    v[k] = b2 * v[k] + c2 * d * d;
    p[k] = p[k] * shrink - lr.x * m[k] / (sqrtf(v[k]) * lr.y + 1e-8f);
    P[j] = p[k]; M[j] = m[k]; V[j] = v[k];
#pragma unroll
    for (int l = 0; l <= L; ++l) {
      int e = j - pw(l);
      if (e >= 0 && e < nin(l) * nout(l)) F[fw(l) + e % nin(l) * nout(l) + e / nin(l)] = p[k];
    }
  }
}
"""


CHUNK = 500  # turns whose draws are made at once
FLAT = []  # every FlatNet, by the number its custom ops carry


class FlatNet:
    """One of the nets above as a flat vector P, of which the module's own parameters become views, with Adam's state and the kernels.

    net(x): outputs, frozen weights. net(x, learn=True): a gradient reaches P. keep=n: only the first n rows carry gradients, the rest are constants.
    """

    def __init__(self, module, lr, betas, decay, clip, updates, turns):
        params, self.linears = list(module.parameters()), [m for m in module.net if isinstance(m, nn.Linear)]
        self.NI, self.H, self.NO, self.L = self.linears[0].in_features, self.linears[0].out_features, self.linears[-1].out_features, len(self.linears) - 1
        assert self.H in (64, 128, 256) and all(m.in_features == m.out_features == self.H for m in self.linears[1:-1])
        self.P = torch.cat([p.detach().flatten() for p in params]).requires_grad_()
        for p, view in zip(params, self.P.detach().split([p.numel() for p in params])):
            p.data = view.view_as(p)
        self.F = torch.empty(sum(m.weight.numel() for m in self.linears), device=self.P.device)
        self.sync()
        zeros = lambda n, **k: torch.zeros(n, device=self.P.device, **k)
        self.M, self.V, self.step = zeros(len(self.P)), zeros(len(self.P)), zeros(1, dtype=torch.int32)
        self.norm = zeros(updates)  # of the gradients of a turn's updates, before the clip
        self.blocks = -(-len(self.P) // 1024)
        self.share, self.arrived = zeros(self.blocks), zeros(1, dtype=torch.int32)
        t = np.arange(updates * (turns + 8), dtype=np.float64).clip(1)
        self.rate = torch.tensor(np.stack([lr / (1 - betas[0] ** t), (1 - betas[1] ** t) ** -0.5], 1), dtype=torch.float32, device=self.P.device)
        self.adam_args = [betas[0], betas[1], 1 - lr * decay, clip]
        self.state = [self.P, self.F, self.M, self.V, self.step, self.norm]
        self.kernels, self.number = {}, len(FLAT)
        FLAT.append(self)

    @torch.no_grad()
    def sync(self):
        """After writing P by hand."""
        self.F.copy_(torch.cat([m.weight.T.flatten() for m in self.linears]))

    def launch(self, name, grid, args, R=4, T=128):
        T = min(T, self.H)
        if (name, R, T) not in self.kernels:
            sizes = "".join(f"#define {k} {v}\n" for k, v in dict(NI=self.NI, NO=self.NO, H=self.H, L=self.L, R=R, T=T).items())
            self.kernels[name, R, T] = torch.cuda._compile_kernel(sizes + KERNELS, name)
        self.kernels[name, R, T](grid=(grid, 1, 1), block=({"mlp_gradient": 512, "mlp_adam": 256}.get(name, T), 1, 1), args=args)

    @staticmethod
    def rows_a_block(rows):
        return next(R for R in (4, 8, 2, 1) if rows % R == 0 and rows // R <= 256) if rows > 1 else 1

    def __call__(self, x, learn=False, keep=None):
        P = self.P if learn else self.P.detach()
        return _forward(P, self.F, x, self.number, len(x) if keep is None else keep)[0]

    @torch.no_grad()
    def adam(self, G):
        self.launch("mlp_adam", self.blocks, [self.P, self.F, self.M, self.V, G, self.rate, self.step, self.share, self.arrived, self.norm, len(self.norm), *self.adam_args])


@torch.library.custom_op("one_life_neural_v6::forward", mutates_args=(), device_types="cuda")
def _forward(P: torch.Tensor, F: torch.Tensor, x: torch.Tensor, net: int, keep: int) -> tuple[torch.Tensor, torch.Tensor]:
    n, rows = FLAT[net], len(x)
    y, tape = x.new_empty(rows, n.NO), x.new_empty(keep * n.L * (2 * n.H + 1))
    R = n.rows_a_block(rows)
    n.launch("mlp_forward", rows // R, [P, F, x.contiguous(), y, tape, rows, keep], R)
    return y, tape


@torch.library.custom_op("one_life_neural_v6::backward", mutates_args=(), device_types="cuda")
def _backward(P: torch.Tensor, tape: torch.Tensor, dy: torch.Tensor, net: int, learn: bool, through: bool) -> tuple[torch.Tensor, torch.Tensor]:
    n, rows = FLAT[net], len(dy)
    back, dx = dy.new_empty(2 * n.L * rows * n.H if learn else 1), dy.new_empty(rows if through else 1, n.NI)
    R = n.rows_a_block(rows)
    n.launch("mlp_backward", rows // R, [P, tape, dy.contiguous(), back, dx, rows, int(learn), int(through)], R)
    return back, dx


@torch.library.custom_op("one_life_neural_v6::gradient", mutates_args=(), device_types="cuda")
def _gradient(P: torch.Tensor, x: torch.Tensor, dy: torch.Tensor, tape: torch.Tensor, back: torch.Tensor, net: int) -> torch.Tensor:
    n, G = FLAT[net], torch.empty_like(P)
    assert len(x) % 8 == 0, "mlp_gradient splits the rows among 8"
    tiles = lambda i, o: -(-i // 64) * -(-o // 16)
    blocks = tiles(n.NI, n.H) + (n.L - 1) * tiles(n.H, n.H) + tiles(n.H, n.NO) + n.L * -(-n.H // 64) + 1
    n.launch("mlp_gradient", blocks, [x.contiguous(), dy.contiguous(), tape, back, G, len(x)])
    return G


@_forward.register_fake
def _(P, F, x, net, keep):
    n = FLAT[net]
    return x.new_empty(len(x), n.NO), x.new_empty(keep * n.L * (2 * n.H + 1))


@_backward.register_fake
def _(P, tape, dy, net, learn, through):
    n, rows = FLAT[net], len(dy)
    return dy.new_empty(2 * n.L * rows * n.H if learn else 1), dy.new_empty(rows if through else 1, n.NI)


@_gradient.register_fake
def _(P, x, dy, tape, back, net):
    return torch.empty_like(P)


def _forward_context(ctx, inputs, output):
    P, _, x, ctx.net, ctx.keep = inputs
    ctx.save_for_backward(P, x, output[1])


def _forward_backward(ctx, dy, _):
    P, x, tape = ctx.saved_tensors
    learn, through = ctx.needs_input_grad[0], ctx.needs_input_grad[2]
    dy, rows = dy[: ctx.keep], len(x)
    back, dx = _backward(P, tape, dy, ctx.net, learn, through)
    G = _gradient(P, x[: ctx.keep], dy, tape, back, ctx.net) if learn else None
    if through and ctx.keep < rows:
        dx = torch.cat([dx, dx.new_zeros(rows - ctx.keep, dx.shape[1])])
    return G, None, dx if through else None, None, None


_forward.register_autograd(_forward_backward, setup_context=_forward_context)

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
        self.bodies = [FlatNet(m, args.lr_body, (0.9, 0.999), args.wd_body, args.max_grad_norm, args.u_body, T) for m in self.modules[0]]
        self.value = FlatNet(self.modules[1], args.lr_h, (0.0, 0.999), 0.0, args.max_grad_norm, args.u_h, T)
        self.actor = FlatNet(self.modules[2], args.lr_act, (0.9, 0.999), 0.0, args.max_grad_norm, args.u_act, T)
        self.contrast = FlatNet(self.modules[3], args.lr_r, (0.0, 0.999), 0.0, args.max_grad_norm, args.u_h, T)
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
        self.body_steps = [partial(self.body_step, k) for k in range(args.bodies)]
        if args.compile:
            torch._dynamo.config.recompile_limit = 64  # the K bodies' steps share one code object
            torch._dynamo.config.trace_autograd_ops = True  # a loss and its slope in one compiled call
            self.body_steps = [torch.compile(partial(self.body_step, k), fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}) for k in range(args.bodies)]
            for name in ("lessons", "value_known", "value_step", "actor_step", "choose", "foresee", "measure"):
                setattr(self, name, torch.compile(getattr(self, name), fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
        self.state = [*(x for b in self.bodies for x in b.state), *self.value.state, *self.contrast.state, *self.actor.state, self.rho, self.packet, self.life, self.sums, self.guess]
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
        return sum(b(x) for b in self.bodies) / len(self.bodies) * self.y_std + self.y_mean

    def world(self, s, a):
        """Pay and next place, the mean of the bodies."""
        y = self.mean_body(s, a)
        return y[:, -1], s + y[:, :-1]

    def body_loss(self, k, sa, want):
        err2 = (self.bodies[k](sa, learn=True) - want).square()
        return err2.mean(), err2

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
        h, h_sn, h_fm, h_fa = self.value(places, learn=True, keep=len(r))[:, 0].chunk(4)
        R, R_m, R_ap = self.contrast(acts, learn=True, keep=2 * len(r))[:, 0].chunk(3)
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

    def body_step(self, k, *lesson):
        loss, err2 = self.body_loss(k, *lesson)
        return torch.autograd.grad(loss, self.bodies[k].P)[0], err2.detach()

    def value_step(self, *lesson):
        loss, rho, delta, corr, h, D = self.value_loss(*lesson)
        return *torch.autograd.grad(loss, (self.value.P, self.contrast.P)), rho, delta, corr, h.detach(), D.detach()

    def actor_step(self, s, e):
        return torch.autograd.grad(self.actor_loss(s, e), self.actor.P)[0]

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
        for i in range(len(sa)):
            k = i % len(self.bodies)
            G, err2 = self.body_steps[k](sa[i], want[i])
            self.bodies[k].adam(G)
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
