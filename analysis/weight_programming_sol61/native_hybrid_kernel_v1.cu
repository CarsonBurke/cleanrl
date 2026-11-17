// One warp per animal: fused hybrid dispatch and steering, unchanged source NN.
// Unbuilt research implementation. Require action/state/native replay parity.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

struct HybridBuffers {
    const float* input;
    const float* source;
    const float* scale;
    int64_t* age;
    const int64_t* entry_length;
    const float* entry_path;
    const float* entry_tape;
    const float* entry_gain;
    const float* program_path;
    const float* program_tape;
    const float* program_gain;
    const float* program_opcode;
    const float* program_transition;
    const float* program_gradient;
    const float* gait_path;
    const float* gait_tape;
    const float* gait_gain;
    const float* gait_matrix;
    const float* gait_gradient;
    float* output;
};

namespace {
constexpr unsigned kWarpMask = 0xffffffffu;
constexpr float kPi = 0x1.921fb6p+1f;
constexpr float kTwoPi = 0x1.921fb6p+2f;

// These are arithmetic replay schedules, not controller hyperparameters.
// 0: separate rounded multiply/add; 1: serial FMA;
// 2: even/odd FMA accumulators; 3: first/second-half FMA accumulators.
template<int Width>
__device__ __forceinline__ float matvec(
        const float* matrix, float component, int lane, int order) {
    float a = 0.0f;
    float b = 0.0f;
    if (order <= 1) {
        #pragma unroll
        for (int k = 0; k < Width; ++k) {
            const float value = __shfl_sync(kWarpMask, component, k);
            const float weight = lane < 6 ? matrix[lane * Width + k] : 0.0f;
            a = order == 0 ? __fadd_rn(a, __fmul_rn(weight, value))
                           : __fmaf_rn(weight, value, a);
        }
        return a;
    }
    if (order == 2) {
        #pragma unroll
        for (int k = 0; k < Width; ++k) {
            const float value = __shfl_sync(kWarpMask, component, k);
            const float weight = lane < 6 ? matrix[lane * Width + k] : 0.0f;
            if ((k & 1) == 0) a = __fmaf_rn(weight, value, a);
            else b = __fmaf_rn(weight, value, b);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < Width; ++k) {
            const float value = __shfl_sync(kWarpMask, component, k);
            const float weight = lane < 6 ? matrix[lane * Width + k] : 0.0f;
            if (k < (Width + 1) / 2) a = __fmaf_rn(weight, value, a);
            else b = __fmaf_rn(weight, value, b);
        }
    }
    return __fadd_rn(a, b);
}

__device__ __forceinline__ float clamp(float value, float lower, float upper) {
    // Comparisons retain a NaN value, unlike CUDA fminf/fmaxf's NaN selection.
    if (isnan(lower) || isnan(upper)) return nanf("");
    return value < lower ? lower : (value > upper ? upper : value);
}

__device__ __forceinline__ int positive_mod(int64_t value, int divisor) {
    const int result = static_cast<int>(value % divisor);
    return result < 0 ? result + divisor : result;
}

__device__ __forceinline__ float error_component(
        const float* raw, const float* desired, const float* scale, int lane) {
    if (lane >= 17) return 0.0f;
    float difference = __fsub_rn(raw[lane], desired[lane]);
    if (lane == 1) {
        float value = fmodf(__fadd_rn(difference, kPi), kTwoPi);
        if (value < 0.0f) value = __fadd_rn(value, kTwoPi);
        difference = __fsub_rn(value, kPi);
    }
    return __fdiv_rn(difference, scale[lane]);
}

__global__ void steer(HybridBuffers p, int rows, int program_length,
                      int entry_capacity, int gait_period, int terminal_phase,
                      int feedback_order, int projection_order) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    if (row >= rows) return;
    const int64_t age = p.age[row];
    const int64_t entry_length = p.entry_length[row];
    const int64_t offset = age - entry_length;
    const int phase = positive_mod(offset - program_length + terminal_phase, gait_period);
    const float* raw = p.input + static_cast<int64_t>(row) * 34 + 17;
    float* output = p.output + static_cast<int64_t>(row) * 9;

    // The reference reports final-gait RMS even while waiting or in a bridge.
    const float final_error = error_component(raw, p.gait_path + phase * 17, p.scale, lane);
    float squared = __fmul_rn(final_error, final_error);
    #pragma unroll
    for (int shift = 16; shift; shift >>= 1)
        squared = __fadd_rn(squared, __shfl_down_sync(kWarpMask, squared, shift));
    if (lane == 0) {
        output[6] = age >= 0 && offset >= program_length ? 1.0f : 0.0f;
        output[7] = age == 0 ? 1.0f : 0.0f;
        output[8] = __fsqrt_rn(__fdiv_rn(squared, 17.0f));
    }

    // This branch is uniform across the warp, and source stride is exactly9.
    if (age < 0) {
        if (lane < 6) output[lane] = p.source[static_cast<int64_t>(row) * 9 + lane];
        return;  // Waiting ages remain unchanged, exactly as in Program.forward.
    }

    const float* path;
    const float* tape;
    const float* gain;
    const float* transition = nullptr;
    const float* gradient = nullptr;
    bool projected = false;
    bool final = false;
    if (age < entry_length) {
        const int tick = static_cast<int>(age < entry_capacity ? age : entry_capacity - 1);
        const int64_t index = static_cast<int64_t>(row) * entry_capacity + tick;
        path = p.entry_path + index * 17;
        tape = p.entry_tape + index * 6;
        gain = p.entry_gain + index * 6 * 17;
    } else if (offset < program_length) {
        const int tick = static_cast<int>(offset < 0 ? 0 : offset);
        path = p.program_path + tick * 17;
        tape = p.program_tape + tick * 6;
        gain = p.program_gain + tick * 6 * 17;
        projected = p.program_opcode[tick] != 0.0f;
        if (projected) {
            transition = p.program_transition + tick * 6 * 6;
            gradient = p.program_gradient + tick * 6 * 17;
        }
    } else {
        final = projected = true;
        path = p.gait_path + phase * 17;
        tape = p.gait_tape + phase * 6;
        gain = p.gait_gain + phase * 6 * 17;
        transition = p.gait_matrix + phase * 6 * 6;
        gradient = p.gait_gradient + phase * 6 * 17;
    }
    const float error = final ? final_error : error_component(raw, path, p.scale, lane);
    // Every lane participates in every shuffle, including the inactive motors.
    float delta = matvec<17>(gain, error, lane, feedback_order);
    const float base = lane < 6 ? tape[lane] : 0.0f;
    float action;
    if (!projected) {
        action = clamp(__fadd_rn(base, delta), -1.0f, 1.0f);
    } else {
        const float lower = fmaxf(__fsub_rn(-1.0f, base), -0.45f);
        const float upper = fminf(__fsub_rn(1.0f, base), 0.45f);
        delta = lane < 6 ? clamp(-delta, lower, upper) : 0.0f;
        const float grad = matvec<17>(gradient, error, lane, feedback_order);
        #pragma unroll
        for (int iteration = 0; iteration < 5; ++iteration) {
            const float change = matvec<6>(transition, delta, lane, projection_order);
            delta = lane < 6 ? clamp(__fsub_rn(change, grad), lower, upper) : 0.0f;
        }
        action = __fadd_rn(base, delta);
    }
    if (lane < 6) output[lane] = action;
    if (lane == 0) p.age[row] = age + 1;
}
}  // namespace

extern "C" int launch_hybrid(
        const HybridBuffers* buffers, int rows, int program_length,
        int entry_capacity, int gait_period, int terminal_phase,
        int feedback_order, int projection_order, void* stream) {
    if (!buffers || rows <= 0 || program_length <= 0 || entry_capacity <= 0 ||
        gait_period <= 0 || terminal_phase < 0 || terminal_phase >= gait_period ||
        feedback_order < 0 || feedback_order > 3 || projection_order < 0 || projection_order > 3)
        return static_cast<int>(cudaErrorInvalidValue);
    steer<<<rows, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        *buffers, rows, program_length, entry_capacity, gait_period, terminal_phase,
        feedback_order, projection_order);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" const char* hybrid_error(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
