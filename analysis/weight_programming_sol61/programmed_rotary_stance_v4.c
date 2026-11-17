/* Generated fixed recurrent rotary-stance v4 graph; no fast-math. */
#include <math.h>
static const float w_incidence[49] = {
    0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f,
    0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f,
    0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f,
    0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f,
    0x1.0000000000000p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f,
    0x1.0000000000000p+0f
};
static const float w_position_weights[140] = {
    -0x1.0000000000000p-1f, 0x1.47ae140000000p-3f, -0x1.1eb8520000000p-2f, 0x1.c327f00000000p-5f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    -0x1.0000000000000p-2f, -0x1.1eb8520000000p-3f, -0x1.8031860000000p-3f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.0000000000000p-2f,
    -0x1.1eb8520000000p-3f, -0x1.8031860000000p-3f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p-1f, -0x1.47ae140000000p-3f, 0x1.1eb8520000000p-2f,
    -0x1.c327f00000000p-5f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.0000000000000p-1f, 0x1.47ae140000000p-3f, -0x1.1eb8520000000p-2f, 0x1.42e9740000000p-8f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.0000000000000p-2f, -0x1.1eb8520000000p-3f, -0x1.a3cb0e0000000p-8f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.0000000000000p-2f, -0x1.1eb8520000000p-3f, -0x1.a3cb0e0000000p-8f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x1.0000000000000p-1f, -0x1.47ae140000000p-3f, 0x1.1eb8520000000p-2f, -0x1.42e9740000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x1.0000000000000p-1f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.1eb8520000000p-3f, 0x1.0a3d700000000p-3f, 0x1.5a36dc0000000p-4f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.eb851e0000000p-3f, -0x1.70a3d80000000p-3f, -0x1.05ae1c0000000p-3f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, -0x1.eb851e0000000p-3f, -0x1.70a3d80000000p-3f, -0x1.05ae1c0000000p-3f, -0x1.0000000000000p-1f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, 0x1.1eb8520000000p-3f, -0x1.0a3d700000000p-3f, -0x1.5a36dc0000000p-4f, 0x1.0000000000000p-1f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    -0x1.1eb8520000000p-3f, 0x1.0a3d700000000p-3f, 0x1.66cfb60000000p-8f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.eb851e0000000p-3f,
    -0x1.70a3d80000000p-3f, -0x1.90a3600000000p-7f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.eb851e0000000p-3f, -0x1.70a3d80000000p-3f,
    -0x1.90a3600000000p-7f, -0x1.0000000000000p-1f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-3f, -0x1.0a3d700000000p-3f, -0x1.66cfb60000000p-8f,
    0x1.5fac5e0000000p-5f, 0x1.557e480000000p-5f, -0x1.35837e0000000p-5f, 0x1.33a9a80000000p-9f, -0x1.cb78c80000000p-6f, 0x1.c3d4060000000p-7f, 0x1.74a67a0000000p-9f, 0x1.738db00000000p-7f,
    -0x1.fddff80000000p-5f, -0x1.35837e0000000p-6f, -0x1.f1635a0000000p-8f, -0x1.89d53e0000000p-5f, -0x1.38cddc0000000p-6f, -0x1.21d6d20000000p-8f, 0x1.738db00000000p-7f, -0x1.fddff80000000p-5f,
    -0x1.35837e0000000p-6f, -0x1.f1635a0000000p-8f, -0x1.89d53e0000000p-5f, -0x1.38cddc0000000p-6f, -0x1.21d6d20000000p-8f, -0x1.5fac5e0000000p-5f, -0x1.557e480000000p-5f, 0x1.35837e0000000p-5f,
    -0x1.33a9a80000000p-9f, 0x1.cb78c80000000p-6f, -0x1.c3d4060000000p-7f, -0x1.74a67a0000000p-9f
};
static const float w_jacobian_weights[980] = {
    0x0.0p+0f, -0x1.0000000000000p-2f, -0x1.1eb8520000000p-3f, -0x1.8031860000000p-3f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p-1f,
    -0x1.47ae140000000p-3f, 0x1.1eb8520000000p-2f, -0x1.c327f00000000p-5f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, -0x1.0000000000000p-2f,
    -0x1.1eb8520000000p-3f, -0x1.8031860000000p-3f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f, -0x1.47ae140000000p-3f, 0x1.1eb8520000000p-2f,
    -0x1.c327f00000000p-5f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.1eb8520000000p-3f, -0x1.8031860000000p-3f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-2f, -0x1.c327f00000000p-5f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.8031860000000p-3f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.c327f00000000p-5f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, 0x1.0000000000000p-1f, -0x1.47ae140000000p-3f, 0x1.1eb8520000000p-2f, -0x1.c327f00000000p-5f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, 0x1.0000000000000p-2f, 0x1.1eb8520000000p-3f, 0x1.8031860000000p-3f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x1.47ae140000000p-3f, 0x1.1eb8520000000p-2f, -0x1.c327f00000000p-5f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x1.0000000000000p-2f, 0x1.1eb8520000000p-3f, 0x1.8031860000000p-3f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x1.1eb8520000000p-2f, -0x1.c327f00000000p-5f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-3f,
    0x1.8031860000000p-3f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.c327f00000000p-5f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.8031860000000p-3f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, -0x1.0000000000000p-2f, -0x1.1eb8520000000p-3f, -0x1.a3cb0e0000000p-8f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p-1f, -0x1.47ae140000000p-3f, 0x1.1eb8520000000p-2f, -0x1.42e9740000000p-8f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, -0x1.0000000000000p-2f, -0x1.1eb8520000000p-3f, -0x1.a3cb0e0000000p-8f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, -0x0.0p+0f, -0x1.47ae140000000p-3f, 0x1.1eb8520000000p-2f, -0x1.42e9740000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, -0x1.1eb8520000000p-3f, -0x1.a3cb0e0000000p-8f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, 0x1.1eb8520000000p-2f, -0x1.42e9740000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, -0x1.a3cb0e0000000p-8f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x1.42e9740000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.0000000000000p-1f, -0x1.47ae140000000p-3f,
    0x1.1eb8520000000p-2f, -0x1.42e9740000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.0000000000000p-2f, 0x1.1eb8520000000p-3f,
    0x1.a3cb0e0000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.47ae140000000p-3f, 0x1.1eb8520000000p-2f, -0x1.42e9740000000p-8f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.0000000000000p-2f, 0x1.1eb8520000000p-3f, 0x1.a3cb0e0000000p-8f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-2f, -0x1.42e9740000000p-8f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-3f, 0x1.a3cb0e0000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.42e9740000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, 0x1.a3cb0e0000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.eb851e0000000p-3f, -0x1.70a3d80000000p-3f, -0x1.05ae1c0000000p-3f, -0x1.0000000000000p-1f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-3f, -0x1.0a3d700000000p-3f, -0x1.5a36dc0000000p-4f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.eb851e0000000p-3f, -0x1.70a3d80000000p-3f, -0x1.05ae1c0000000p-3f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-3f, -0x1.0a3d700000000p-3f, -0x1.5a36dc0000000p-4f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.70a3d80000000p-3f, -0x1.05ae1c0000000p-3f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x1.0a3d700000000p-3f, -0x1.5a36dc0000000p-4f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, -0x1.05ae1c0000000p-3f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x1.5a36dc0000000p-4f, -0x1.0000000000000p-1f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-3f, -0x1.0a3d700000000p-3f,
    -0x1.5a36dc0000000p-4f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.eb851e0000000p-3f, 0x1.70a3d80000000p-3f, 0x1.05ae1c0000000p-3f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-3f, -0x1.0a3d700000000p-3f,
    -0x1.5a36dc0000000p-4f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.eb851e0000000p-3f, 0x1.70a3d80000000p-3f, 0x1.05ae1c0000000p-3f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.0a3d700000000p-3f, -0x1.5a36dc0000000p-4f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.70a3d80000000p-3f, 0x1.05ae1c0000000p-3f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.5a36dc0000000p-4f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.05ae1c0000000p-3f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    -0x1.eb851e0000000p-3f, -0x1.70a3d80000000p-3f, -0x1.90a3600000000p-7f, -0x1.0000000000000p-1f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-3f,
    -0x1.0a3d700000000p-3f, -0x1.66cfb60000000p-8f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    -0x1.eb851e0000000p-3f, -0x1.70a3d80000000p-3f, -0x1.90a3600000000p-7f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-3f,
    -0x1.0a3d700000000p-3f, -0x1.66cfb60000000p-8f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.70a3d80000000p-3f,
    -0x1.90a3600000000p-7f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.0a3d700000000p-3f, -0x1.66cfb60000000p-8f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.90a3600000000p-7f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.66cfb60000000p-8f, -0x1.0000000000000p-1f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-3f, -0x1.0a3d700000000p-3f, -0x1.66cfb60000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, 0x1.eb851e0000000p-3f, 0x1.70a3d80000000p-3f, 0x1.90a3600000000p-7f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, 0x1.1eb8520000000p-3f, -0x1.0a3d700000000p-3f, -0x1.66cfb60000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, 0x1.eb851e0000000p-3f, 0x1.70a3d80000000p-3f, 0x1.90a3600000000p-7f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x1.0a3d700000000p-3f, -0x1.66cfb60000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x1.70a3d80000000p-3f, 0x1.90a3600000000p-7f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x1.66cfb60000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.90a3600000000p-7f,
    0x1.738db00000000p-7f, -0x1.fddff80000000p-5f, -0x1.35837e0000000p-6f, -0x1.f1635a0000000p-8f, -0x1.89d53e0000000p-5f, -0x1.38cddc0000000p-6f, -0x1.21d6d20000000p-8f, -0x1.5fac5e0000000p-5f,
    -0x1.557e480000000p-5f, 0x1.35837e0000000p-5f, -0x1.33a9a80000000p-9f, 0x1.cb78c80000000p-6f, -0x1.c3d4060000000p-7f, -0x1.74a67a0000000p-9f, 0x0.0p+0f, -0x1.fddff80000000p-5f,
    -0x1.35837e0000000p-6f, -0x1.f1635a0000000p-8f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f, -0x1.557e480000000p-5f, 0x1.35837e0000000p-5f,
    -0x1.33a9a80000000p-9f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.35837e0000000p-6f, -0x1.f1635a0000000p-8f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.35837e0000000p-5f, -0x1.33a9a80000000p-9f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.f1635a0000000p-8f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.33a9a80000000p-9f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.89d53e0000000p-5f, -0x1.38cddc0000000p-6f, -0x1.21d6d20000000p-8f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.cb78c80000000p-6f, -0x1.c3d4060000000p-7f, -0x1.74a67a0000000p-9f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.38cddc0000000p-6f, -0x1.21d6d20000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x1.c3d4060000000p-7f, -0x1.74a67a0000000p-9f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, -0x1.21d6d20000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x1.74a67a0000000p-9f, -0x1.5fac5e0000000p-5f, -0x1.557e480000000p-5f, 0x1.35837e0000000p-5f, -0x1.33a9a80000000p-9f, 0x1.cb78c80000000p-6f, -0x1.c3d4060000000p-7f,
    -0x1.74a67a0000000p-9f, -0x1.738db00000000p-7f, 0x1.fddff80000000p-5f, 0x1.35837e0000000p-6f, 0x1.f1635a0000000p-8f, 0x1.89d53e0000000p-5f, 0x1.38cddc0000000p-6f, 0x1.21d6d20000000p-8f,
    -0x0.0p+0f, -0x1.557e480000000p-5f, 0x1.35837e0000000p-5f, -0x1.33a9a80000000p-9f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x1.fddff80000000p-5f, 0x1.35837e0000000p-6f, 0x1.f1635a0000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    0x1.35837e0000000p-5f, -0x1.33a9a80000000p-9f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.35837e0000000p-6f,
    0x1.f1635a0000000p-8f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.33a9a80000000p-9f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.f1635a0000000p-8f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.cb78c80000000p-6f, -0x1.c3d4060000000p-7f,
    -0x1.74a67a0000000p-9f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.89d53e0000000p-5f, 0x1.38cddc0000000p-6f, 0x1.21d6d20000000p-8f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.c3d4060000000p-7f, -0x1.74a67a0000000p-9f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.38cddc0000000p-6f, 0x1.21d6d20000000p-8f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, -0x1.74a67a0000000p-9f, -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f,
    -0x0.0p+0f, -0x0.0p+0f, -0x0.0p+0f, 0x1.21d6d20000000p-8f
};
static const float w_point_origins[10] = {
    0x0.0p+0f, 0x1.6666660000000p-1f, 0x0.0p+0f, 0x1.6666660000000p-1f, 0x0.0p+0f, 0x1.6666660000000p-1f, 0x0.0p+0f, 0x1.6666660000000p-1f,
    0x0.0p+0f, 0x1.6666660000000p-1f
};
static const float w_foot_incidence[14] = {
    0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f
};
static const float w_radii[2] = {
    0x1.78d4fe0000000p-5f, 0x1.78d4fe0000000p-5f
};
static const float w_frequencies[126] = {
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f,
    0x0.0p+0f, -0x1.0000000000000p+0f, -0x1.0000000000000p+0f, -0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.0000000000000p+0f,
    -0x1.0000000000000p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f,
    0x0.0p+0f, -0x1.0000000000000p+0f, -0x1.0000000000000p+0f, -0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, -0x1.0000000000000p+0f,
    -0x1.0000000000000p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, -0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f,
    0x1.0000000000000p+0f, -0x1.0000000000000p+0f, -0x1.0000000000000p+0f, -0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, -0x1.0000000000000p+0f,
    -0x1.0000000000000p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, -0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f
};
static const float w_momentum_readout[301] = {
    0x1.c725ca0000000p+1f, 0x1.7d63640000000p-2f, 0x1.40144c0000000p-3f, 0x1.129e160000000p-6f, 0x1.d1675a0000000p-3f, 0x1.17114a0000000p-4f, 0x1.2faca40000000p-7f, 0x1.de08980000000p-6f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.de08980000000p-6f, 0x1.de08980000000p-6f, 0x1.de08980000000p-7f, -0x1.9e8e0a0000000p-10f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, -0x1.9e8e0a0000000p-10f, -0x1.9e8e0a0000000p-10f, -0x1.9e8e0a0000000p-11f, 0x1.e664b40000000p-5f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x1.e664b40000000p-5f, 0x1.e664b40000000p-6f, 0x0.0p+0f, 0x1.12536c0000000p-3f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    0x1.12536c0000000p-3f, 0x1.12536c0000000p-4f, 0x0.0p+0f, 0x1.e6bd1e0000000p-7f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.e6bd1e0000000p-7f,
    0x1.e6bd1e0000000p-8f, 0x1.e6bd1e0000000p-8f, 0x1.dd77b00000000p-6f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.dd77b00000000p-6f, 0x1.dd77b00000000p-7f,
    0x1.dd77b00000000p-7f, -0x1.5fe3da0000000p-2f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.5fe3da0000000p-3f, 0x0.0p+0f, 0x0.0p+0f,
    -0x1.3f935c0000000p-1f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.3f935c0000000p-2f, 0x0.0p+0f, 0x0.0p+0f, 0x1.75d1e20000000p-3f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.75d1e20000000p-4f, 0x1.75d1e20000000p-4f, 0x0.0p+0f, -0x1.eb71440000000p-3f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, -0x1.eb71440000000p-4f, -0x1.eb71440000000p-4f, 0x0.0p+0f, 0x1.35937a0000000p-5f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, 0x1.35937a0000000p-6f, 0x1.35937a0000000p-6f, 0x1.35937a0000000p-6f, -0x1.c8467a0000000p-5f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    -0x1.c8467a0000000p-6f, -0x1.c8467a0000000p-6f, -0x1.c8467a0000000p-6f, 0x1.41af060000000p-7f, 0x1.41af060000000p-7f, 0x1.41af060000000p-7f, 0x1.41af060000000p-8f, 0x0.0p+0f,
    0x0.0p+0f, 0x0.0p+0f, 0x1.e6df640000000p-5f, 0x1.e6df640000000p-5f, 0x1.e6df640000000p-5f, 0x1.e6df640000000p-6f, 0x0.0p+0f, 0x0.0p+0f,
    0x0.0p+0f, -0x1.a782b00000000p-6f, -0x1.a782b00000000p-6f, -0x1.a782b00000000p-7f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f,
    -0x1.0b7be00000000p-2f, -0x1.0b7be00000000p-2f, -0x1.0b7be00000000p-3f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.8690580000000p-5f,
    0x1.8690580000000p-5f, 0x1.8690580000000p-6f, 0x1.8690580000000p-6f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.a381180000000p-7f, -0x1.a381180000000p-7f,
    -0x1.a381180000000p-8f, -0x1.a381180000000p-8f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.694c160000000p-7f, -0x1.694c160000000p-8f, 0x0.0p+0f,
    0x0.0p+0f, -0x1.694c160000000p-8f, -0x1.694c160000000p-8f, -0x1.694c160000000p-8f, -0x1.b2d4da0000000p-13f, -0x1.b2d4da0000000p-14f, 0x0.0p+0f, 0x0.0p+0f,
    -0x1.b2d4da0000000p-14f, -0x1.b2d4da0000000p-14f, -0x1.b2d4da0000000p-14f, -0x1.94699e0000000p-5f, -0x1.94699e0000000p-6f, 0x0.0p+0f, 0x0.0p+0f, -0x1.94699e0000000p-6f,
    -0x1.94699e0000000p-6f, 0x0.0p+0f, 0x1.c997c00000000p-10f, 0x1.c997c00000000p-11f, 0x0.0p+0f, 0x0.0p+0f, 0x1.c997c00000000p-11f, 0x1.c997c00000000p-11f,
    0x0.0p+0f, -0x1.a2323c0000000p-5f, -0x1.a2323c0000000p-6f, 0x0.0p+0f, 0x0.0p+0f, -0x1.a2323c0000000p-6f, 0x0.0p+0f, 0x0.0p+0f,
    -0x1.ae07320000000p-4f, -0x1.ae07320000000p-5f, 0x0.0p+0f, 0x0.0p+0f, -0x1.ae07320000000p-5f, 0x0.0p+0f, 0x0.0p+0f, -0x1.3a58100000000p-1f,
    -0x1.3a58100000000p-2f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.eb38ae0000000p-1f, 0x1.eb38ae0000000p-2f,
    0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.5e6d2a0000000p-11f, 0x1.5e6d2a0000000p-12f, 0x1.5e6d2a0000000p-12f,
    0x0.0p+0f, 0x1.5e6d2a0000000p-12f, 0x1.5e6d2a0000000p-12f, 0x1.5e6d2a0000000p-12f, 0x1.952e380000000p-8f, 0x1.952e380000000p-9f, 0x1.952e380000000p-9f, 0x0.0p+0f,
    0x1.952e380000000p-9f, 0x1.952e380000000p-9f, 0x1.952e380000000p-9f, 0x1.26263a0000000p-8f, 0x1.26263a0000000p-9f, 0x1.26263a0000000p-9f, 0x0.0p+0f, 0x1.26263a0000000p-9f,
    0x1.26263a0000000p-9f, 0x0.0p+0f, 0x1.c26a8a0000000p-6f, 0x1.c26a8a0000000p-7f, 0x1.c26a8a0000000p-7f, 0x0.0p+0f, 0x1.c26a8a0000000p-7f, 0x1.c26a8a0000000p-7f,
    0x0.0p+0f, -0x1.c35be40000000p-5f, -0x1.c35be40000000p-6f, -0x1.c35be40000000p-6f, 0x0.0p+0f, -0x1.c35be40000000p-6f, 0x0.0p+0f, 0x0.0p+0f,
    0x1.271e8c0000000p-5f, 0x1.271e8c0000000p-6f, 0x1.271e8c0000000p-6f, 0x0.0p+0f, 0x1.271e8c0000000p-6f, 0x0.0p+0f, 0x0.0p+0f, 0x1.2925ce0000000p-1f,
    0x1.2925ce0000000p-2f, 0x1.2925ce0000000p-2f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.19cb1c0000000p-2f, 0x1.19cb1c0000000p-3f,
    0x1.19cb1c0000000p-3f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, -0x1.275b040000000p-10f, -0x1.275b040000000p-11f, -0x1.275b040000000p-11f,
    -0x1.275b040000000p-11f, -0x1.275b040000000p-11f, -0x1.275b040000000p-11f, -0x1.275b040000000p-11f, 0x1.48bcbc0000000p-12f, 0x1.48bcbc0000000p-13f, 0x1.48bcbc0000000p-13f, 0x1.48bcbc0000000p-13f,
    0x1.48bcbc0000000p-13f, 0x1.48bcbc0000000p-13f, 0x1.48bcbc0000000p-13f, -0x1.4548c20000000p-8f, -0x1.4548c20000000p-9f, -0x1.4548c20000000p-9f, -0x1.4548c20000000p-9f, -0x1.4548c20000000p-9f,
    -0x1.4548c20000000p-9f, 0x0.0p+0f, 0x1.b731d00000000p-10f, 0x1.b731d00000000p-11f, 0x1.b731d00000000p-11f, 0x1.b731d00000000p-11f, 0x1.b731d00000000p-11f, 0x1.b731d00000000p-11f,
    0x0.0p+0f, -0x1.125f6a0000000p-7f, -0x1.125f6a0000000p-8f, -0x1.125f6a0000000p-8f, -0x1.125f6a0000000p-8f, -0x1.125f6a0000000p-8f, 0x0.0p+0f, 0x0.0p+0f,
    -0x1.2ad1a60000000p-7f, -0x1.2ad1a60000000p-8f, -0x1.2ad1a60000000p-8f, -0x1.2ad1a60000000p-8f, -0x1.2ad1a60000000p-8f, 0x0.0p+0f, 0x0.0p+0f, -0x1.10942a0000000p-5f,
    -0x1.10942a0000000p-6f, -0x1.10942a0000000p-6f, -0x1.10942a0000000p-6f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.dba2340000000p-4f, 0x1.dba2340000000p-5f,
    0x1.dba2340000000p-5f, 0x1.dba2340000000p-5f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f
};
static const float w_inverse_gear[6] = {
    0x1.1111120000000p-7f, 0x1.6c16c20000000p-7f, 0x1.1111120000000p-6f, 0x1.1111120000000p-7f, 0x1.1111120000000p-6f, 0x1.1111120000000p-5f
};
static const float w_motor_A[6] = {
    -0x1.36068a0000000p-8f, 0x1.0841220000000p-9f, -0x1.612edc0000000p-10f, 0x1.fc09080000000p-9f, -0x1.6edefa0000000p-13f, 0x1.86dcf20000000p-12f
};
static const float w_motor_B[6] = {
    0x1.9bea3a0000000p+0f, 0x1.502ff40000000p-4f, 0x1.0b10a80000000p-9f, -0x1.3792dc0000000p+0f, 0x1.783adc0000000p-4f, 0x1.a4f3780000000p-2f
};
static const float w_swing_acceleration_mass[2] = {
    0x1.77ad2a0000000p+8f, 0x1.3931a20000000p+8f
};
static const float w_constants[9] = {
    0x1.c000000000000p+3f, 0x1.39eb860000000p+3f, 0x1.64f78e0000000p+4f, 0x1.afb15e0000000p+6f, 0x1.3333340000000p-2f, 0x1.3333340000000p-3f, 0x1.7c6c420000000p-1f, 0x1.99999a0000000p-2f,
    0x1.99999a0000000p-5f
};
static const float w_air_gain[72] = {
    0x1.f48e5c0000000p-2f, 0x1.fd21880000000p-2f, 0x1.790f300000000p-7f, -0x1.42698a0000000p-4f, -0x1.f5d0780000000p-6f, -0x1.10ec7c0000000p-7f, -0x1.46c5180000000p-6f, -0x1.c2d3340000000p-7f,
    -0x1.b2603c0000000p-10f, -0x1.e85ff40000000p-10f, -0x1.2ce2660000000p-9f, -0x1.38a3900000000p-12f, 0x1.8a25f80000000p-2f, 0x1.185c4c0000000p-1f, 0x1.aeb5300000000p-6f, -0x1.23eb340000000p-4f,
    0x1.450efc0000000p-10f, -0x1.d7a3ea0000000p-9f, 0x1.6839920000000p-14f, -0x1.a247d40000000p-8f, 0x1.4628ea0000000p-12f, 0x1.8445540000000p-8f, 0x1.a09a2e0000000p-10f, 0x1.f1de2e0000000p-12f,
    0x1.25942c0000000p-3f, 0x1.8c82240000000p-3f, 0x1.8b14680000000p-3f, 0x1.480d380000000p-8f, -0x1.46c0f60000000p-8f, -0x1.6e5b1a0000000p-11f, -0x1.035c5a0000000p-7f, -0x1.7160fc0000000p-8f,
    -0x1.13b4420000000p-7f, -0x1.00de100000000p-10f, -0x1.6637740000000p-11f, -0x1.f95a4c0000000p-14f, 0x1.0a7e820000000p-3f, -0x1.d5bdec0000000p-4f, 0x1.67e98c0000000p-6f, 0x1.92c2b20000000p-2f,
    0x1.7177dc0000000p-3f, 0x1.4c47f00000000p-5f, 0x1.c6be8e0000000p-7f, 0x1.810e7a0000000p-7f, 0x1.7f884c0000000p-11f, -0x1.0bc1580000000p-7f, 0x1.9a30ec0000000p-10f, -0x1.84ed5c0000000p-11f,
    0x1.e4d5ee0000000p-5f, -0x1.0ca7f40000000p-4f, 0x1.f7cd240000000p-8f, 0x1.f3e2f20000000p-2f, 0x1.106b6a0000000p-1f, 0x1.5f65a40000000p-4f, 0x1.c942a20000000p-8f, 0x1.50918c0000000p-8f,
    0x1.b2639a0000000p-12f, -0x1.f4417c0000000p-7f, -0x1.8978b60000000p-7f, -0x1.3a86080000000p-9f, 0x1.071cdc0000000p-4f, -0x1.896b400000000p-6f, 0x1.e736c00000000p-8f, 0x1.7a803e0000000p-3f,
    0x1.7bef7c0000000p-3f, 0x1.ae246a0000000p-2f, 0x1.fae9a80000000p-9f, 0x1.aa9d7c0000000p-9f, 0x1.801b320000000p-13f, -0x1.e126b60000000p-8f, -0x1.4f2dfc0000000p-9f, -0x1.a7b7060000000p-6f
};
static const float w_air_shape[6] = {
    0x1.9bea3a0000000p-1f, 0x1.502ff40000000p-5f, 0x1.0b10a80000000p-10f, -0x1.9f6e7a0000000p-1f, 0x1.783adc0000000p-5f, 0x1.a4f3780000000p-3f
};
static const float w_hidden_permutation[9] = {
    0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f,
    0x0.0p+0f
};
static const float w_pressure_readout[3] = {
    0x1.8000000000000p+1f, 0x0.0p+0f, 0x0.0p+0f
};
static const float w_hidden_reset[3] = {
    0x1.0000000000000p+0f, 0x0.0p+0f, 0x0.0p+0f
};
const char *rotary_stance_weights_sha256(void) { return "f02e90d418cb85104de940a5b661ecca8f552b8670ed0da99cf985153fe241cd"; }

static float dot(const float *a, const float *b, int count) {
    float result = 0.0f;
    for (int i = 0; i < count; ++i) result += a[i] * b[i];
    return result;
}

void rotary_stance_reset(float *hidden) {
    for (int i = 0; i < 3; ++i) hidden[i] = w_hidden_reset[i];
}

/* Hidden neurons are PRIVATE CALLER BUFFERS, never global mutable C state.
   Pressure reads the old hidden state; the fixed permutation advances once.
   No environment query, elapsed-time input, model or planner is in this graph. */
void rotary_stance_action(const float *raw, float *output, float *hidden, float *diagnostic) {
    for (int i = 0; i < 15; ++i) diagnostic[i] = 0.0f;
    float pressure = dot(w_pressure_readout, hidden, 3), next_hidden[3];
    diagnostic[0] = pressure;
    for (int i = 0; i < 3; ++i) {
        diagnostic[1+i] = hidden[i];
        next_hidden[i] = dot(w_hidden_permutation+3*i, hidden, 3);
    }
    for (int i = 0; i < 3; ++i) {
        hidden[i] = next_hidden[i]; diagnostic[4+i] = next_hidden[i];
    }
    if (pressure <= 0.0f) {
        float delta[12];
        for (int j = 0; j < 6; ++j) {
            delta[j] = raw[j+2]-w_air_shape[j]; delta[j+6] = raw[j+11];
        }
        for (int j = 0; j < 6; ++j) {
            float air = w_motor_A[j]*(raw[10]*raw[10]) + w_motor_B[j];
            float command = air + dot(w_air_gain+12*j, delta, 12);
            output[j] = fminf(fmaxf(command, -1.0f), 1.0f);
        }
        return;
    }
    float fk_feature[14], position[10], jacobian[70], velocity[10];
    for (int l = 0; l < 7; ++l) {
        float angle = dot(w_incidence + 7*l, raw + 1, 7);
        fk_feature[l] = cosf(angle);
        fk_feature[l+7] = sinf(angle);
    }
    for (int row = 0; row < 10; ++row) {
        position[row] = dot(w_position_weights + 14*row, fk_feature, 14) + w_point_origins[row];
        if (row % 2) position[row] += raw[0];
    }
    for (int row = 0; row < 70; ++row)
        jacobian[row] = dot(w_jacobian_weights + 14*row, fk_feature, 14);
    for (int row = 0; row < 10; ++row)
        velocity[row] = dot(jacobian + 7*row, raw + 10, 7) + raw[8 + row%2];
    int select[2] = {position[1] <= position[3] ? 0 : 1,
                     position[5] <= position[7] ? 2 : 3};
    float foot[4], material_j[28], foot_v[4], relative[4];
    for (int f = 0; f < 2; ++f) {
        for (int a = 0; a < 2; ++a) {
            foot[2*f+a] = position[2*select[f]+a] - (a == 1 ? w_radii[f] : 0.0f);
            relative[2*f+a] = foot[2*f+a] - position[8+a];
            for (int j = 0; j < 7; ++j) {
                material_j[(2*f+a)*7+j] = jacobian[(2*select[f]+a)*7+j];
                if (a == 0) material_j[(2*f+a)*7+j] -= w_radii[f] * w_foot_incidence[7*f+j];
            }
            foot_v[2*f+a] = dot(material_j + (2*f+a)*7, raw + 10, 7) + raw[8+a];
        }
    }
    float h_feature[43], connection[7];
    h_feature[0] = 1.0f;
    for (int k = 0; k < 21; ++k) {
        float angle = dot(w_frequencies + 6*k, raw + 2, 6);
        h_feature[2*k+1] = cosf(angle);
        h_feature[2*k+2] = sinf(angle);
    }
    for (int j = 0; j < 7; ++j) {
        connection[j] = 0.0f;
        for (int k = 0; k < 43; ++k) connection[j] += h_feature[k] * w_momentum_readout[7*k+j];
    }
    float momentum = dot(connection, raw + 10, 7);
    float mass = w_constants[0], gravity = w_constants[1], target_v = w_constants[2];
    float target_h = w_constants[3], period = w_constants[4], swing_time = w_constants[5];
    float target_z = w_constants[6], mu = w_constants[7], lookahead = w_constants[8];
    float normal = mass * fmaxf(0.0f, gravity + 2.0f *
        (target_z - position[9] - velocity[9] * swing_time) / (swing_time * swing_time))*pressure;
    float horizontal = fminf(fmaxf(mass * (target_v - velocity[8]) / period*pressure, -mu*normal), mu*normal);
    float rho = normal > 0.0f ? horizontal / normal : 0.0f;
    float target_tau = (target_h - momentum) / period*pressure;
    float lever[2] = {rho*relative[1] - relative[0], rho*relative[3] - relative[2]};
    float denominator = lever[0] - lever[1];
    float rear = (normal > 0.0f && fabsf(denominator) > 1.0e-6f)
        ? (target_tau / normal - lever[1]) / denominator : 0.5f;
    rear = fminf(fmaxf(rear, 0.0f), 1.0f);
    float fraction[2] = {rear, 1.0f-rear}, normal_i[2], virtual_force[4];
    float target_x = -rho * target_z - target_tau / fmaxf(normal, mass*gravity);
    for (int f = 0; f < 2; ++f) {
        float band = w_radii[f] + fmaxf(0.0f, -velocity[2*select[f]+1]) * lookahead;
        float beta = fminf(fmaxf((band-foot[2*f+1]) / band, 0.0f), 1.0f);
        float eligible = fraction[f] > 0.0f ? 1.0f : 0.0f;
        normal_i[f] = normal * fraction[f] * beta;
        diagnostic[7+f] = fraction[f]; diagnostic[9+f] = beta;
        float swing_height = (1.0f-eligible) * 2.0f * w_radii[f];
        float swing_x = w_swing_acceleration_mass[f] *
            (target_x - relative[2*f] - (foot_v[2*f]-velocity[8]) * swing_time);
        float swing_z = w_swing_acceleration_mass[f] *
            (swing_height - foot[2*f+1] - foot_v[2*f+1] * swing_time);
        float swing_weight = 1.0f-beta*eligible;
        virtual_force[2*f] = -rho*normal_i[f] + swing_weight*swing_x;
        virtual_force[2*f+1] = -normal_i[f] + swing_weight*swing_z;
    }
    float ground_torque = lever[0]*normal_i[0] + lever[1]*normal_i[1];
    diagnostic[11] = normal; diagnostic[12] = target_tau;
    diagnostic[13] = horizontal; diagnostic[14] = ground_torque;
    for (int j = 0; j < 6; ++j) {
        float torque = 0.0f;
        for (int f = 0; f < 2; ++f)
            for (int a = 0; a < 2; ++a)
                torque += (material_j[(2*f+a)*7+j+1] - jacobian[(8+a)*7+j+1]) * virtual_force[2*f+a];
        torque += connection[j+1] / connection[0] * ground_torque;
        float air = w_motor_A[j] * (raw[10]*raw[10]) + w_motor_B[j];
        float command = torque * w_inverse_gear[j] + air;
        output[j] = fminf(fmaxf(command, -1.0f), 1.0f);
    }
}
