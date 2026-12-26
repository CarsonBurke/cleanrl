/* Whole episodes of want-conditioned TD7 policies on HalfCheetah-v4, Hopper-v4 and Walker2d-v4: hc_lives.c with what the other two bodies need.
 *
 * Policy, sensing, energies and the break check are hc_lives.c's own functions. New here: velocities read between -10 and 10, a pay for being up, and
 * an episode that ends when the body falls. The act that falls is paid and its change counts; its row says that nothing comes after (not done 0).
 */
#include "hc_lives.c"

typedef struct {
  life_t life;
  double cost, alive, speed_limit;                /* pay = forward speed + alive - cost * squares; speeds are read within +- speed_limit (0: as they are) */
  double low, high, lean, bound;                  /* up while low < height < high, |lean| < lean and, with bound > 0, every other coordinate and speed within +- bound */
  int energy;                                     /* does a jump of the energy count as a break, or MuJoCo's warnings alone */
  int falls, fell;                                /* does an episode end by falling; out: did it */
} body_t;

static void read_raw(const body_t *b, double *raw) {
  const life_t *l = &b->life;
  observe(l, raw);
  if (b->speed_limit > 0)
    for (int i = l->model->nq - 1; i < l->obs; ++i) raw[i] = raw[i] < -b->speed_limit ? -b->speed_limit : raw[i] > b->speed_limit ? b->speed_limit : raw[i];
}

static int up(const body_t *b) {
  const mjData *d = b->life.data;
  const double height = d->qpos[1], lean = d->qpos[2];
  int well = b->low < height && height < b->high && -b->lean < lean && lean < b->lean;
  if (b->bound > 0) {
    for (int i = 2; i < b->life.model->nq; ++i) well &= -b->bound < d->qpos[i] && d->qpos[i] < b->bound;
    for (int i = 0; i < b->life.model->nv; ++i) well &= -b->bound < d->qvel[i] && d->qvel[i] < b->bound;
  }
  return well;
}

static void live_body(body_t *b) {
  static const int WARNINGS[3] = {mjWARN_BADQPOS, mjWARN_BADQVEL, mjWARN_BADQACC};
  life_t *l = &b->life;
  const int obs = l->obs, act = l->act, s = obs + l->positions;
  const double dt = l->model->opt.timestep * l->frame_skip;
  float state[MAX_WIDTH], next_state[MAX_WIDTH], mean[MAX_JOINTS], log_std[MAX_JOINTS], action[MAX_JOINTS];
  double raw[MAX_WIDTH], next[MAX_WIDTH];
  read_raw(b, raw);
  memcpy(l->first, raw, obs * sizeof(double));
  if (l->raw) memcpy(l->raw, raw, obs * sizeof(double));
  sense(l, raw, state);
  energy_t before = energies(l);
  l->pay = l->speed = 0;
  l->lived = l->broke = b->fell = 0;
  for (int t = 0; t < l->steps; ++t) {
    if (l->actions) {
      memcpy(action, l->actions + (size_t)t * act, act * sizeof(float));
    } else {
      policy_forward(l, state, l->wants + (size_t)t * l->want_stride, mean, log_std);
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
    double reward = (l->data->qpos[0] - x_before) / dt + b->alive - b->cost * (double)squares;
    read_raw(b, next);

    energy_t after = energies(l);
    double work = 0, effort = 0;
    for (int j = 0; j < act; ++j) {
      const double w = l->model->actuator_gear[6 * j] * (double)action[j] * (after.at[j] - before.at[j]);
      work += w;
      effort += fabs(w);
    }
    const double made = after.potential + after.kinetic - (before.potential + before.kinetic) - work;
    int broke = b->energy && !(made <= before.kinetic + effort);
    for (int i = 0; i < 3; ++i) {
      broke |= l->data->warning[WARNINGS[i]].number != 0;
      l->data->warning[WARNINGS[i]].number = 0;
    }
    before = after;
    l->broke |= broke;
    l->lived = t + 1;
    const int over = broke && l->stop_when_broken;
    if (over) {
      memcpy(next, raw, obs * sizeof(double));
      reward = 0;
    }
    b->fell = !over && b->falls && !up(b);
    sense(l, next, next_state);
    if (l->rows) {
      float *row = l->rows + (size_t)t * (2 * s + act + obs + 2);
      memcpy(row, state, s * sizeof(float));
      memcpy(row + s, action, act * sizeof(float));
      memcpy(row + s + act, next_state, s * sizeof(float));
      for (int i = 0; i < obs; ++i) row[2 * s + act + i] = (float)(next[i] - raw[i]);
      row[2 * s + act + obs] = (float)reward;
      row[2 * s + act + obs + 1] = over || b->fell ? 0.0f : 1.0f;
    }
    l->pay += reward;
    if (l->rewards) l->rewards[t] = reward;
    for (int i = 3; i < l->model->nv; ++i) l->speed = fmax(l->speed, fabs(l->data->qvel[i]));
    if (l->raw) memcpy(l->raw + (size_t)(t + 1) * obs, next, obs * sizeof(double));
    memcpy(raw, next, obs * sizeof(double));
    memcpy(state, next_state, s * sizeof(float));
    if (over || b->fell) break;
  }
  memcpy(l->final, raw, obs * sizeof(double));
}

typedef struct { body_t *lives; int count; _Atomic int next; } body_work_t;

static void *body_worker(void *arg) {
  body_work_t *work = arg;
  for (int i; (i = atomic_fetch_add(&work->next, 1)) < work->count;) live_body(work->lives + i);
  return NULL;
}

int cleanrl_live_bodies(body_t *lives, int count, int threads) {
  body_work_t work = {lives, count, 0};
  pthread_t helpers[64];
  int started = 0;
  if (threads > count) threads = count;
  while (started < threads - 1 && started < 64 && pthread_create(helpers + started, NULL, body_worker, &work) == 0) ++started;
  body_worker(&work);
  for (int i = 0; i < started; ++i) pthread_join(helpers[i], NULL);
  return 0;
}

int cleanrl_body_size(void) { return sizeof(body_t); }
