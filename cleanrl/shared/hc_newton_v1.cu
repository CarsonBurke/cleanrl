// HalfCheetah-v4. One thread owns the whole five-tick transition.
// Compile after hc_dynamics_v1.h. No device malloc or batch-wide synchronization.
struct Parameters {
    Model m;
    Real lower[9], upper[9], joint_inv[9], body_inv[7], tolerance;
};

DEVICE Real dot9(const Real *x, const Real *y) {
    Real r = 0;
#pragma unroll
    for (int i = 0; i < 9; ++i)
        r += x[i] * y[i];
    return r;
}

// Reverse elimination preserves the two independent branches of the tree.
// Only the lower triangle is used, even after adding active contact Hessians.
DEVICE void solve(Real A[9][9], Real *b) {
#pragma unroll
    for (int i = 8; i >= 0; --i) {
        const Real inv = Real(1) / A[i][i];
        b[i] *= inv;
#pragma unroll
        for (int j = i - 1; j >= 0; --j) {
            if (i >= 6 && j >= 3 && j < 6)
                continue;
            b[j] -= A[i][j] * b[i];
            const Real l = A[i][j] * inv;
#pragma unroll
            for (int k = 0; k <= j; ++k)
                A[j][k] -= l * A[i][k];
            A[i][j] = l;
        }
    }
#pragma unroll
    for (int i = 1; i < 9; ++i)
#pragma unroll
        for (int j = 0; j < i; ++j)
            b[i] -= A[i][j] * b[j];
}

// In the planar subspace the two out-of-plane friction edges are identical.
// Combine their weights, retaining the full four-edge pyramidal objective.
struct Row {
    Real j[9], ref, weight;
    DEVICE void init(const Real *v, Real depth, Real width, Real diag, Real multiplicity) {
        const Real t = depth / width;
        const Real shape = t >= 1 ? 1 : (t < Real(.5) ? 2 * t * t : 1 - 2 * (1 - t) * (1 - t));
        const Real imp = Real(.0001) + Real(.7999) * shape;
        ref = Real(3906.25) * imp * depth - Real(125) * dot9(j, v);
        weight = multiplicity * imp / ((1 - imp) * diag);
    }
    DEVICE Real residual(const Real *a) const { return dot9(j, a) - ref; }
};

DEVICE int constraints(const Parameters &p, const Real *q, const Real *v, const Real *x, const Real *z,
                       const Real *cx, const Real *cz, Row *rows) {
    int count = 0;
    for (int i = 3; i < 9; ++i) {
        const Real lo = p.lower[i] - q[i], hi = q[i] - p.upper[i];
        if (lo <= 0 && hi <= 0)
            continue;
        Row &r = rows[count++];
#pragma unroll
        for (int k = 0; k < 9; ++k)
            r.j[k] = k == i ? (lo > 0 ? 1 : -1) : 0;
        r.init(v, lo > 0 ? lo : hi, Real(.03), p.joint_inv[i], 1);
    }
    for (int e = 0; e < 16; ++e) {
        const Real depth = Real(.046) - cz[e];
        if (depth <= 0)
            continue;
        const int b = e < 4 ? 0 : e / 2 - 1;
// MuJoCo evaluates the contact Jacobian halfway through the overlap.
#pragma unroll
        for (int edge = -1; edge <= 1; ++edge) {
            const Real tangent = Real(.4) * edge;
            Row &r = rows[count++];
            r.j[0] = tangent;
            r.j[1] = 1;
#pragma unroll
            for (int a = 0; a < 7; ++a) {
                const bool path = a == 0 || (a <= b && (b < 4 || a >= 4));
                r.j[2 + a] = path ? x[a] - cx[e] + tangent * (-depth * Real(.5) - z[a]) : 0;
            }
            // diagApprox = (1+mu^2) * translational inverse weight.
            r.init(v, depth, Real(.01), Real(.3712) * p.body_inv[b], edge == 0 ? 2 : 1);
        }
    }
    return count;
}

DEVICE Real penalty(const Row *rows, int n, const Real *a) {
    Real sum = 0;
    for (int r = 0; r < n; ++r) {
        const Real d = rows[r].residual(a);
        if (d < 0)
            sum += rows[r].weight * d * d;
    }
    return sum * Real(.5);
}

DEVICE void newton(const Parameters &p, const Real M[9][9], Real *force, const Row *rows, int n, Real *a) {
    Real H[9][9], smooth[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        smooth[i] = force[i];
#pragma unroll
        for (int j = 0; j <= i; ++j)
            H[i][j] = M[i][j];
    }
    solve(H, smooth);
    Real gauss = 0;
#pragma unroll
    for (int i = 0; i < 9; ++i)
        gauss += (dot9(M[i], a) - force[i]) * (a[i] - smooth[i]);
    if (!n || gauss * Real(.5) + penalty(rows, n, a) > penalty(rows, n, smooth)) {
#pragma unroll
        for (int i = 0; i < 9; ++i)
            a[i] = smooth[i];
    }
    if (!n)
        return;

    for (int it = 0; it < 100; ++it) {
        Real step[9], base[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            step[i] = base[i] = force[i] - dot9(M[i], a);
#pragma unroll
            for (int j = 0; j <= i; ++j)
                H[i][j] = M[i][j];
        }
        for (int r = 0; r < n; ++r) {
            const Row &row = rows[r];
            const Real d = row.residual(a);
            if (d >= 0)
                continue;
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const Real w = row.weight * row.j[i];
                step[i] -= w * d;
#pragma unroll
                for (int j = 0; j <= i; ++j)
                    H[i][j] += w * row.j[j];
            }
        }
        if (it && dot9(step, step) < p.tolerance * p.tolerance)
            break;
        solve(H, step);
        // Along a ray each active edge contributes a quadratic up to its
        // breakpoint. Safeguard Newton's root by bracketing the derivative.
        Real curvature = 0, slope = -dot9(base, step);
#pragma unroll
        for (int i = 0; i < 9; ++i)
            curvature += step[i] * dot9(M[i], step);
        if (!(curvature > 0))
            break;
        Real alpha = 1, left = 0, right = Real(1e20), improvement = 0;
        for (int ls = 0; ls < 50; ++ls) {
            Real g = slope + alpha * curvature, h = curvature;
            bool unchanged = true;
            improvement = -alpha * (slope + Real(.5) * alpha * curvature);
            for (int r = 0; r < n; ++r) {
                const Row &row = rows[r];
                const Real d = row.residual(a), jv = dot9(row.j, step), y = d + alpha * jv;
                unchanged = unchanged && ((d < 0) == (y < 0));
                if (d < 0 && y < 0)
                    improvement -= Real(.5) * row.weight * (alpha * jv) * (2 * d + alpha * jv);
                else if (d < 0)
                    improvement += Real(.5) * row.weight * d * d;
                else if (y < 0)
                    improvement -= Real(.5) * row.weight * y * y;
                if (y < 0) {
                    g += row.weight * jv * y;
                    h += row.weight * jv * jv;
                }
            }
            // A full Newton step solves the quadratic exactly if no edge switches.
            // Do not chase roundoff below FP32 resolution.
            if (ls == 0 && unchanged) {
                improvement = 0;
                break;
            }
            if (g * g <= Real(.0001) * p.tolerance * p.tolerance * dot9(step, step) || ls == 49)
                break;
            if (g > 0)
                right = alpha;
            else
                left = alpha;
            Real next = alpha - g / h;
            if (next == alpha ||
                (sizeof(Real) == 4 && next >= alpha * Real(.9999995) && next <= alpha * Real(1.0000005)))
                break;
            alpha = (next > left && next < right) ? next : (left + right) * Real(.5);
        }
#pragma unroll
        for (int i = 0; i < 9; ++i)
            a[i] += alpha * step[i];
        if (improvement < p.tolerance)
            break;
    }
    // Euler integrates the constraint forces, while warmstart retains the
    // undamped acceleration. They differ at finite solver tolerance.
    for (int r = 0; r < n; ++r) {
        const Row &row = rows[r];
        const Real d = row.residual(a);
        if (d < 0) {
#pragma unroll
            for (int i = 0; i < 9; ++i)
                force[i] -= row.weight * d * row.j[i];
        }
    }
}

DEVICE void transition(const Parameters &p, const Real *state, const Real *action, Real *out) {
    Real q[9], v[9], a[9], u[6];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        q[i] = state[i];
        v[i] = state[i + 9];
        a[i] = state[i + 18];
    }
#pragma unroll
    for (int i = 0; i < 6; ++i)
        u[i] = action[i];
    Real root = q[0];
    q[0] = 0;
#pragma unroll 1
    for (int tick = 0; tick < 5; ++tick) {
        Real M[9][9], force[9], x[7], z[7], cx[16], cz[16];
        dynamics(p.m, q, v, u, M, force, x, z, cx, cz);
#ifdef HC_LDS
        __shared__ Row pool[HC_LDS][6 + 16 * 3];
        Row *rows = pool[threadIdx.x];
#else
        Row rows[6 + 16 * 3];
#endif
        const int n = constraints(p, q, v, x, z, cx, cz, rows);
        newton(p, M, force, rows, n, a);
#pragma unroll
        for (int i = 0; i < 9; ++i)
            M[i][i] += Real(.01) * p.m.damping[i];
        solve(M, force);
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            v[i] += Real(.01) * force[i];
            q[i] += Real(.01) * v[i];
        }
    }
    q[0] += root;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        out[i] = q[i];
        out[i + 9] = v[i];
        out[i + 18] = a[i];
    }
}

#ifndef HC_VECTOR
extern "C" __global__ void hc_step(int batch, const Parameters *params, const Real *state, const Real *action,
                                   Real *out) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch)
        transition(*params, state + 27 * idx, action + 6 * idx, out + 27 * idx);
}
#else
// Counter-based SplitMix64. Give each lane a disjoint 2^32 draw interval.
// Use open uniforms for Box-Muller, independent of rollout scheduling.
DEVICE double uniform(unsigned long long &counter) {
    unsigned long long x = (++counter) * 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return (double((x ^ (x >> 31)) >> 12) + .5) / 4503599627370496.;
}
DEVICE void reset_state(Real *s, unsigned long long &counter) {
    for (int i = 0; i < 9; ++i) {
        s[i] = Real(.2 * uniform(counter) - .1);
        const double radius = sqrt(-2. * log(uniform(counter)));
        s[i + 9] = Real(.1 * radius * cos(6.283185307179586 * uniform(counter)));
        s[i + 18] = 0;
    }
}

extern "C" __global__ void hc_vector(int batch, const Parameters *params, Real *states, const float *actions,
                                     int *ages, unsigned long long *rng, float *obs, float *reward,
                                     bool *truncated, float *terminal) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch)
        return;
    Real *s = states + 27 * i;
    int age = ages[i];
    if (age >= 0) {
        Real u[6], cost = 0;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const Real raw = actions[6 * i + k];
            u[k] = raw > 1 ? 1 : (raw < -1 ? -1 : raw);
            cost += raw * raw;
        }
        const Real prev = s[0];
        transition(*params, s, u, s);
        reward[i] = float((s[0] - prev) * Real(20) - Real(.1) * cost);
        ++age;
    } else
        reward[i] = 0;
    truncated[i] = age == 1000;
    if (age == 1000 || age < 0) {
        if (age == 1000) {
#pragma unroll
            for (int k = 0; k < 17; ++k)
                terminal[i * 17 + k] = float(s[k + 1]);
        }
        reset_state(s, rng[i]);
        age = 0;
    }
    ages[i] = age;
#pragma unroll
    for (int k = 0; k < 17; ++k)
        obs[i * 17 + k] = float(s[k + 1]);
}
#endif
