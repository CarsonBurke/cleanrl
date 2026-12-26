/* Whole HalfCheetah-v4 episodes of want-conditioned TD7 policies, one episode per claimed task, on plain threads.
 *
 * Per step: the policy (SALE encoder + actor, weights as (in, out)), Gymnasium's own step (mj_step x frame_skip, mj_rnePostConstraint, its
 * reward in its dtypes), the energy check of td7_practice_value_v11.Breaks, and the replay row. The simulation arithmetic is MuJoCo's and
 * Gymnasium's; no fast-math. Resets stay in Python: a caller resets its Gymnasium environment, then hands its mjData over for one episode.
 * An episode is ~20-100 ms, so threads are created per call and claim episodes one at a time.
 */
#include <math.h>
#include <mujoco/mujoco.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

_Static_assert(sizeof(mjtNum) == sizeof(double), "double-precision MuJoCo required");
#define MAX_WIDTH 1024
#define MAX_JOINTS 16

typedef struct {
  const mjModel *model;
  mjData *data;
  const mjModel *energy_model; /* a copy with energies enabled */
  mjData *scratch;
  const float *policy;  /* see policy_forward; NULL with actions given */
  const float *noise;   /* (steps, act) standard normals, or NULL: the mean */
  const float *actions; /* (steps, act) actions to take instead of the policy's, or NULL */
  const float *wants;   /* (steps, want) or, with want_stride 0, one want */
  float *rows;          /* (steps, row) replay rows, or NULL */
  double *raw;          /* (steps + 1, obs) raw observations, the first given by the caller; or NULL */
  double *rewards;      /* (steps,) or NULL */
  double *first, *final; /* (obs,) */
  const float *habit_in;  /* first layer of habits, on the state: (state, features) weight, then bias; or NULL */
  const float *habits;    /* their last layers, each (features, act) weight, then bias */
  const int32_t *habit_of; /* (steps,) which of them adds to the policy's mean; -1 none */
  double pay, speed;    /* out: sum of rewards, peak joint speed */
  int want_stride, steps, frame_skip, stop_when_broken;
  int obs, positions, act, want, zs, hidden;
  int features;
  int lived, broke;     /* out */
} life_t;

static inline float exp_nonpos(float x) {
  x = x < -87.0f ? -87.0f : x;
  const float n = rintf(x * 1.4426950408889634f);
  float r = fmaf(-n, 0.693147182464599609375f, x);
  r = fmaf(-n, -1.9046542e-9f, r);
  float p = fmaf(r, 1.0f / 5040.0f, 1.0f / 720.0f);
  p = fmaf(p, r, 1.0f / 120.0f);
  p = fmaf(p, r, 1.0f / 24.0f);
  p = fmaf(p, r, 1.0f / 6.0f);
  p = fmaf(p, r, 0.5f);
  p = fmaf(p, r, 1.0f);
  p = fmaf(p, r, 1.0f);
  union { int32_t i; float f; } scale = {((int32_t)n + 127) << 23};
  return p * scale.f;
}

/* y = b + x W for W (in, out), four rows at a time; returns the weights after this layer. */
static const float *dense(const float *w, const float *restrict x, int in, int out, float *restrict y) {
  const float *b = w + (size_t)in * out;
  for (int j = 0; j < out; ++j) y[j] = b[j];
  int i = 0;
  for (; i + 4 <= in; i += 4) {
    const float x0 = x[i], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
    const float *restrict a = w + (size_t)i * out, *restrict c = a + out, *restrict d = c + out, *restrict e = d + out;
    for (int j = 0; j < out; ++j) y[j] = fmaf(x3, e[j], fmaf(x2, d[j], fmaf(x1, c[j], fmaf(x0, a[j], y[j]))));
  }
  for (; i < in; ++i) {
    const float *restrict a = w + (size_t)i * out;
    for (int j = 0; j < out; ++j) y[j] = fmaf(x[i], a[j], y[j]);
  }
  return b + out;
}

static void elu(float *x, int n) {
  for (int i = 0; i < n; ++i) {
    const float e = exp_nonpos(x[i] < 0.0f ? x[i] : 0.0f) - 1.0f;
    x[i] = x[i] > 0.0f ? x[i] : e;
  }
}

static void relu(float *x, int n) {
  for (int i = 0; i < n; ++i) x[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

static void l1_norm(float *x, int n) {
  float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
  for (int i = 0; i < n; ++i) sum += fabsf(x[i]);
  const float mean = sum / n, scale = mean > 1e-8f ? mean : 1e-8f;
  for (int i = 0; i < n; ++i) x[i] /= scale;
}

/* policy = [zs1, zs2, zs3 | l0, l1, l2, head], each weight (in, out) then bias; head = mean and log-std logits. */
static void policy_forward(const life_t *l, const float *state, const float *want, float *mean, float *log_std) {
  float x[MAX_WIDTH], y[MAX_WIDTH], z[MAX_WIDTH], out[2 * MAX_JOINTS];
  const int s = l->obs + l->positions, h = l->hidden, a = l->act, k = l->want;
  const float *w = dense(l->policy, state, s, h, x);
  elu(x, h);
  w = dense(w, x, h, h, y);
  elu(y, h);
  w = dense(w, y, h, l->zs, z);
  l1_norm(z, l->zs);
  memcpy(x, state, s * sizeof(float));
  memcpy(x + s, want, k * sizeof(float));
  w = dense(w, x, s + k, h, y);
  l1_norm(y, h);
  memcpy(y + h, z, l->zs * sizeof(float));
  memcpy(y + h + l->zs, want, k * sizeof(float));
  w = dense(w, y, h + l->zs + k, h, x);
  relu(x, h);
  w = dense(w, x, h, h, y);
  relu(y, h);
  dense(w, y, h, 2 * a, out);
  for (int i = 0; i < a; ++i) {
    mean[i] = tanhf(out[i]);
    log_std[i] = -5.0f + 2.5f * (tanhf(out[a + i]) + 1.0f);
  }
}

/* A held deviation of the acts: a random layer of cosines of the state, and the habit's own last layer. */
static void habit_forward(const life_t *l, const float *state, const float *habit, float *mean) {
  float x[MAX_WIDTH], y[MAX_JOINTS];
  dense(l->habit_in, state, l->obs + l->positions, l->features, x);
  for (int i = 0; i < l->features; ++i) x[i] = cosf(x[i]);
  dense(habit, x, l->features, l->act, y);
  for (int i = 0; i < l->act; ++i) mean[i] += y[i];
}

static void observe(const life_t *l, double *raw) {
  memcpy(raw, l->data->qpos + 1, (l->model->nq - 1) * sizeof(double));
  memcpy(raw + l->model->nq - 1, l->data->qvel, l->model->nv * sizeof(double));
}

static void sense(const life_t *l, const double *raw, float *state) {
  const int p = l->positions;
  for (int i = 0; i < p; ++i) {
    state[i] = (float)sin(raw[i]);
    state[p + i] = (float)cos(raw[i]);
  }
  for (int i = p; i < l->obs; ++i) state[p + i] = (float)raw[i];
}

typedef struct { double potential, kinetic, at[MAX_JOINTS]; } energy_t;

static energy_t energies(const life_t *l) {
  energy_t e;
  memcpy(l->scratch->qpos, l->data->qpos, l->model->nq * sizeof(double));
  memcpy(l->scratch->qvel, l->data->qvel, l->model->nv * sizeof(double));
  mj_forward(l->energy_model, l->scratch);
  e.potential = l->scratch->energy[0];
  e.kinetic = l->scratch->energy[1];
  for (int j = 0; j < l->act; ++j) e.at[j] = l->data->qpos[l->model->jnt_qposadr[l->model->actuator_trnid[2 * j]]];
  return e;
}

static void live(life_t *l) {
  static const int WARNINGS[3] = {mjWARN_BADQPOS, mjWARN_BADQVEL, mjWARN_BADQACC};
  const int obs = l->obs, act = l->act, s = obs + l->positions;
  const double dt = l->model->opt.timestep * l->frame_skip;
  float state[MAX_WIDTH], next_state[MAX_WIDTH], mean[MAX_JOINTS], log_std[MAX_JOINTS], action[MAX_JOINTS];
  double raw[MAX_WIDTH], next[MAX_WIDTH];
  observe(l, raw);
  memcpy(l->first, raw, obs * sizeof(double));
  if (l->raw) memcpy(l->raw, raw, obs * sizeof(double));
  sense(l, raw, state);
  energy_t before = energies(l);
  l->pay = l->speed = 0;
  l->lived = l->broke = 0;
  for (int t = 0; t < l->steps; ++t) {
    if (l->actions) {
      memcpy(action, l->actions + (size_t)t * act, act * sizeof(float));
    } else {
      policy_forward(l, state, l->wants + (size_t)t * l->want_stride, mean, log_std);
      if (l->habit_in && l->habit_of[t] >= 0) habit_forward(l, state, l->habits + (size_t)l->habit_of[t] * (l->features + 1) * act, mean);
      for (int i = 0; i < act; ++i) {
        float x = l->noise ? mean[i] + expf(log_std[i]) * l->noise[(size_t)t * act + i] : mean[i];
        action[i] = l->noise ? (x < -1.0f ? -1.0f : x > 1.0f ? 1.0f : x) : x;
      }
    }
    const double x_before = l->data->qpos[0];
    for (int i = 0; i < act; ++i) l->data->ctrl[i] = action[i];
    for (int f = 0; f < l->frame_skip; ++f) mj_step(l->model, l->data);
    mj_rnePostConstraint(l->model, l->data);
    float squares = 0.0f;
    for (int i = 0; i < act; ++i) squares += action[i] * action[i];
    double reward = (l->data->qpos[0] - x_before) / dt - 0.1 * (double)squares;
    observe(l, next);

    energy_t after = energies(l);
    double work = 0, effort = 0;
    for (int j = 0; j < act; ++j) {
      const double w = l->model->actuator_gear[6 * j] * (double)action[j] * (after.at[j] - before.at[j]);
      work += w;
      effort += fabs(w);
    }
    const double made = after.potential + after.kinetic - (before.potential + before.kinetic) - work;
    int broke = !(made <= before.kinetic + effort);
    for (int i = 0; i < 3; ++i) {
      broke |= l->data->warning[WARNINGS[i]].number != 0;
      l->data->warning[WARNINGS[i]].number = 0;
    }
    before = after;
    l->broke |= broke;
    l->lived = t + 1;
    const int over = broke && l->stop_when_broken; /* the life ends where the body last was: no pay, no change, nothing after */
    if (over) {
      memcpy(next, raw, obs * sizeof(double));
      reward = 0;
    }
    sense(l, next, next_state);
    if (l->rows) {
      float *row = l->rows + (size_t)t * (2 * s + act + obs + 2);
      memcpy(row, state, s * sizeof(float));
      memcpy(row + s, action, act * sizeof(float));
      memcpy(row + s + act, next_state, s * sizeof(float));
      for (int i = 0; i < obs; ++i) row[2 * s + act + i] = (float)(next[i] - raw[i]);
      row[2 * s + act + obs] = (float)reward;
      row[2 * s + act + obs + 1] = over ? 0.0f : 1.0f;
    }
    l->pay += reward;
    if (l->rewards) l->rewards[t] = reward;
    for (int i = 3; i < l->model->nv; ++i) l->speed = fmax(l->speed, fabs(l->data->qvel[i]));
    if (l->raw) memcpy(l->raw + (size_t)(t + 1) * obs, next, obs * sizeof(double));
    memcpy(raw, next, obs * sizeof(double));
    memcpy(state, next_state, s * sizeof(float));
    if (over) break;
  }
  memcpy(l->final, raw, obs * sizeof(double));
}

typedef struct { life_t *lives; int count; _Atomic int next; } work_t;

static void *worker(void *arg) {
  work_t *work = arg;
  for (int i; (i = atomic_fetch_add(&work->next, 1)) < work->count;) live(work->lives + i);
  return NULL;
}

int cleanrl_live(life_t *lives, int count, int threads) {
  work_t work = {lives, count, 0};
  pthread_t helpers[64];
  int started = 0;
  if (threads > count) threads = count;
  while (started < threads - 1 && started < 64 && pthread_create(helpers + started, NULL, worker, &work) == 0) ++started;
  worker(&work);
  for (int i = 0; i < started; ++i) pthread_join(helpers[i], NULL);
  return 0;
}

int cleanrl_life_size(void) { return sizeof(life_t); }
