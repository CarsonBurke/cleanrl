// HalfCheetah-v4 planar CRBA and inverse dynamics at zero joint acceleration.
// The including translation unit provides Real, DEVICE and the scalar math functions.
#pragma once

struct Model {
    // Bodies 1..7 in MJCF order. Inertia is the COM moment about body +Y.
    Real mass[7], inertia[7], jx[7], jz[7], comx[7], comz[7];
    // Capsule centers at each end, in body coordinates. Two ends per geom 1..8.
    Real ex[16], ez[16];
    Real armature[9], stiffness[9], damping[9], gear[6];
};

// Each leg is a 3-link chain attached to the torso.
DEVICE int hc_parent(int b) { return b == 4 ? 0 : b - 1; }

// q, v use root X, root Z, torso pitch, then the six leg angles.
// u contains six clipped actuator controls. M includes armature. force includes
// explicit damping, so the Euler solve needs M + dt * diag(damping).
DEVICE void dynamics(const Model &m, const Real *q, const Real *v, const Real *u, Real M[9][9], Real *force,
                     Real *x, Real *z, Real *cx, Real *cz) {
    Real angle[7], omega[7], c[7], s[7], ax[7], az[7];
    Real mass[7], hx[7], hz[7], inertia[7], fx[7], fz[7], tau[7];
    // Positive pitch rotates +X toward -Z. Keep horizontal translations
    // separate until the end to avoid subtracting distant world coordinates.
    x[0] = m.jx[0];
    z[0] = m.jz[0] + q[1];
    angle[0] = q[2];
    omega[0] = v[2];
    ax[0] = 0;
    az[0] = Real(9.81);
#pragma unroll
    for (int b = 0; b < 7; ++b) {
        if (b) {
            const int p = hc_parent(b);
            const Real dx = c[p] * m.jx[b] + s[p] * m.jz[b];
            const Real dz = c[p] * m.jz[b] - s[p] * m.jx[b];
            x[b] = x[p] + dx;
            z[b] = z[p] + dz;
            angle[b] = angle[p] + q[b + 2];
            omega[b] = omega[p] + v[b + 2];
            const Real w2 = omega[p] * omega[p];
            ax[b] = ax[p] - w2 * dx;
            az[b] = az[p] - w2 * dz;
        }
        c[b] = sizeof(Real) == sizeof(float) ? cosf(angle[b]) : cos(angle[b]);
        s[b] = sizeof(Real) == sizeof(float) ? sinf(angle[b]) : sin(angle[b]);
        const Real rx = c[b] * m.comx[b] + s[b] * m.comz[b];
        const Real rz = c[b] * m.comz[b] - s[b] * m.comx[b];
        mass[b] = m.mass[b];
        hx[b] = mass[b] * rx;
        hz[b] = mass[b] * rz;
        inertia[b] = m.inertia[b] + hx[b] * rx + hz[b] * rz;
        const Real w2 = omega[b] * omega[b];
        fx[b] = mass[b] * (ax[b] - w2 * rx);
        fz[b] = mass[b] * (az[b] - w2 * rz);
        tau[b] = rz * fx[b] - rx * fz[b];
    }

// Shift subtree first moments, inertia and wrench to the parent hinge.
// Angular columns couple only along a single path to the torso.
#pragma unroll
    for (int b = 6; b >= 0; --b) {
        const int j = b + 2;
        M[j][0] = M[0][j] = hz[b];
        M[j][1] = M[1][j] = -hx[b];
        M[j][j] = inertia[b] + m.armature[j];
#pragma unroll
        for (int a = 0; a < b; ++a) {
            const bool ancestor = a == 0 || b < 4 || a >= 4;
            const Real coupling = inertia[b] + (x[b] - x[a]) * hx[b] + (z[b] - z[a]) * hz[b];
            M[j][a + 2] = M[a + 2][j] = ancestor ? coupling : Real(0);
        }
        force[j] = -tau[b];
        if (b) {
            force[j] += m.gear[b - 1] * u[b - 1] - m.stiffness[j] * q[j] - m.damping[j] * v[j];
            const int p = hc_parent(b);
            const Real dx = x[b] - x[p], dz = z[b] - z[p];
            inertia[p] += inertia[b] + Real(2) * (dx * hx[b] + dz * hz[b]) + mass[b] * (dx * dx + dz * dz);
            hx[p] += hx[b] + mass[b] * dx;
            hz[p] += hz[b] + mass[b] * dz;
            mass[p] += mass[b];
            tau[p] += tau[b] + dz * fx[b] - dx * fz[b];
            fx[p] += fx[b];
            fz[p] += fz[b];
        }
    }
    M[0][0] = M[1][1] = mass[0];
    M[0][1] = M[1][0] = 0;
    force[0] = -fx[0];
    force[1] = -fz[0];

#pragma unroll
    for (int b = 0; b < 7; ++b)
        x[b] += q[0];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int b = i < 4 ? 0 : i / 2 - 1;
        cx[i] = x[b] + c[b] * m.ex[i] + s[b] * m.ez[i];
        cz[i] = z[b] + c[b] * m.ez[i] - s[b] * m.ex[i];
    }
}
