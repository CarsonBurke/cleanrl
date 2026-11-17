#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unordered_map>

struct Dispatch {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~Dispatch() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
};

__global__ void choose(cudaGraphConditionalHandle condition, const float *input, const float *source,
                       const float *path, const float *scale, const int64_t *phase,
                       int64_t *cooldown, float *output, int64_t *dispatches, int rows, float radius5) {
    __shared__ unsigned int work;
    if (threadIdx.x == 0) work = 0;
    __syncthreads();
    for (int row = threadIdx.x; row < rows; row += blockDim.x) {
        bool possible = phase[row] >= 0;
        const float *raw = input + row * 34 + 17;
        if (!possible && cooldown[row] == 0 && raw[8] >= 9.5f) {
            float d0 = 0.f, d5 = 0.f;
            for (int j = 0; j < 17; ++j) {
                float e0 = (raw[j] - path[j]) / scale[j];
                float e5 = (raw[j] - path[5 * 17 + j]) / scale[j];
                d0 += e0 * e0;
                d5 += e5 * e5;
            }
            // Ignore nearest-phase and effort constraints. Expand the radii
            // slightly to make the test conservative under reassociation.
            possible = d0 < 17.f * (0.15f * 0.15f + 1e-5f)
                    || d5 < 17.f * (radius5 * radius5 + 1e-5f);
        }
        if (possible) atomicOr(&work, 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaGraphSetConditional(condition, work);
        *dispatches += work;
    }
    if (work == 0) {
        for (int row = threadIdx.x; row < rows; row += blockDim.x) {
            for (int j = 0; j < 6; ++j) output[row * 9 + j] = source[row * 6 + j];
            for (int j = 6; j < 9; ++j) output[row * 9 + j] = 0.f;
            cooldown[row] = cooldown[row] > 0 ? cooldown[row] - 1 : 0;
        }
    }
}

// Copy the captured body into the conditional graph directly. This avoids
// nesting a cloned PyTorch child graph inside the conditional node.
static cudaError_t copy_body(cudaGraph_t destination, cudaGraph_t source) {
    size_t count = 0;
    auto status = cudaGraphGetNodes(source, nullptr, &count);
    if (status != cudaSuccess) return status;
    std::vector<cudaGraphNode_t> nodes(count);
    status = cudaGraphGetNodes(source, nodes.data(), &count);
    if (status != cudaSuccess) return status;
    std::unordered_map<cudaGraphNode_t, cudaGraphNode_t> copied;
    while (copied.size() < nodes.size()) {
        auto before = copied.size();
        for (auto node : nodes) {
            if (copied.count(node)) continue;
            size_t n = 0;
            status = cudaGraphNodeGetDependencies(node, nullptr, nullptr, &n);
            if (status != cudaSuccess) return status;
            std::vector<cudaGraphNode_t> deps(n);
            status = cudaGraphNodeGetDependencies(node, deps.data(), nullptr, &n);
            if (status != cudaSuccess) return status;
            bool ready = true;
            for (auto &dep : deps) {
                auto found = copied.find(dep);
                if (found == copied.end()) { ready = false; break; }
                dep = found->second;
            }
            if (!ready) continue;
            cudaGraphNodeType kind;
            status = cudaGraphNodeGetType(node, &kind);
            if (status != cudaSuccess) return status;
            cudaGraphNode_t out;
            if (kind == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams p{};
                status = cudaGraphKernelNodeGetParams(node, &p);
                if (status == cudaSuccess)
                    status = cudaGraphAddKernelNode(&out, destination, deps.data(), n, &p);
            } else if (kind == cudaGraphNodeTypeMemcpy) {
                cudaMemcpy3DParms p{};
                status = cudaGraphMemcpyNodeGetParams(node, &p);
                if (status == cudaSuccess)
                    status = cudaGraphAddMemcpyNode(&out, destination, deps.data(), n, &p);
            } else if (kind == cudaGraphNodeTypeEmpty) {
                status = cudaGraphAddEmptyNode(&out, destination, deps.data(), n);
            } else {
                return cudaErrorNotSupported;
            }
            if (status != cudaSuccess) return status;
            copied.emplace(node, out);
        }
        if (before == copied.size()) return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

extern "C" int build_dispatch(void **result, cudaGraph_t source_graph, cudaGraph_t tracking_graph,
                              const float *input, const float *source, const float *path,
                              const float *scale, const int64_t *phase, int64_t *cooldown,
                              float *output, int64_t *dispatches, int rows, float radius5) {
    *result = nullptr;
    auto dispatch = new Dispatch();
    cudaGraphNode_t prefix, predicate, branch;
    cudaGraphConditionalHandle handle{};
    cudaKernelNodeParams kernel{};
    cudaGraphNodeParams condition{};
    void *args[] = {&handle, &input, &source, &path, &scale, &phase, &cooldown, &output, &dispatches, &rows, &radius5};
    auto trace = [](const char *message) {
        if (std::getenv("CLEANRL_ORBIT_GRAPH_TRACE")) std::fprintf(stderr, "%s\n", message);
    };
    trace("conditional:create");
    auto status = cudaGraphCreate(&dispatch->graph, 0);
    trace("conditional:handle");
    if (status == cudaSuccess)
        status = cudaGraphConditionalHandleCreate(&handle, dispatch->graph, 0, cudaGraphCondAssignDefault);
    trace("conditional:prefix");
    if (status == cudaSuccess)
        status = cudaGraphAddChildGraphNode(&prefix, dispatch->graph, nullptr, 0, source_graph);
    kernel.func = reinterpret_cast<void *>(choose);
    kernel.gridDim = dim3(1);
    kernel.blockDim = dim3(128);
    kernel.kernelParams = args;
    trace("conditional:kernel");
    if (status == cudaSuccess)
        status = cudaGraphAddKernelNode(&predicate, dispatch->graph, &prefix, 1, &kernel);
    condition.type = cudaGraphNodeTypeConditional;
    condition.conditional.handle = handle;
    condition.conditional.type = cudaGraphCondTypeIf;
    condition.conditional.size = 1;
    trace("conditional:conditional node");
    if (status == cudaSuccess)
        status = cudaGraphAddNode(&branch, dispatch->graph, &predicate, nullptr, 1, &condition);
    trace("conditional:body");
    if (status == cudaSuccess)
        status = copy_body(condition.conditional.phGraph_out[0], tracking_graph);
    trace("conditional:instantiate");
    if (status == cudaSuccess) {
        cudaGraphInstantiateParams params{};
        status = cudaGraphInstantiateWithParams(&dispatch->exec, dispatch->graph, &params);
        if (status != cudaSuccess && std::getenv("CLEANRL_ORBIT_GRAPH_TRACE"))
            std::fprintf(stderr, "conditional instantiate status=%d result=%d\n", status, params.result_out);
    }
    if (status != cudaSuccess) {
        delete dispatch;
        return status;
    }
    *result = dispatch;
    return cudaSuccess;
}

extern "C" int launch_dispatch(void *handle, cudaStream_t stream) {
    return cudaGraphLaunch(static_cast<Dispatch *>(handle)->exec, stream);
}

extern "C" void destroy_dispatch(void *handle) {
    delete static_cast<Dispatch *>(handle);
}

extern "C" const char *dispatch_error(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
