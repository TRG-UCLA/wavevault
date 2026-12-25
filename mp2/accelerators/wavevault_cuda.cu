// SPDX-License-Identifier: GPL-3.0-only
// Adapted from the Hercules GPU WaveVault postprocessor for MP2, 2026-12-25.
/* Included by synthesis.cu. */
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <new>

namespace {
constexpr int threads = 256;
int blocks(int n) { return 1 + (n - 1)/threads; }

void check(cudaError_t status) {
    if (status != cudaSuccess) throw status;
}

template<class T>
struct Buffer {
    T* ptr = nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (ptr) cudaFree(ptr); }

    void allocate(size_t n, const void* src = nullptr) {
        if (ptr) {
            check(cudaFree(ptr));
            ptr = nullptr;
        }
        if (!n) return;
        check(cudaMalloc(&ptr, n*sizeof(T)));
        if (src) check(cudaMemcpy(ptr, src, n*sizeof(T), cudaMemcpyHostToDevice));
    }
    void clear(size_t n) {
        allocate(n);
        check(cudaMemset(ptr, 0, n*sizeof(T)));
    }
};

struct Matrix {
    const int* row;
    const int* col;
    const double* weight;
};

struct DeviceMatrix {
    Buffer<int> row, col;
    Buffer<double> weight;
    void upload(int rows, Matrix src) {
        row.allocate(size_t(rows)+1, src.row);
        col.allocate(src.row[rows], src.col);
        weight.allocate(src.row[rows], src.weight);
    }
    Matrix view() const { return {row.ptr, col.ptr, weight.ptr}; }
};

// One thread owns the ordered sum for one output component. Pretranspose
// groups of 32 rows so a warp fetches adjacent entries at each iteration.
// The CSR row lengths exclude all padding, including in the final group.
__global__ void transpose_rows(int n, const int* row, const int* offsets,
                               const uint32_t* src, uint32_t* dst) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t pos = offsets[i/32] + (i & 31);
    for (int j=row[i]; j<row[i+1]; ++j, pos+=32) dst[pos] = src[j];
}

__device__ double product(double a, double x, double sum, bool fused) {
    return fused ? __fma_rn(a, x, sum) : __dadd_rn(sum, __dmul_rn(a, x));
}

__device__ double interpolate(Matrix m, int i, int d, const double* state, bool fused) {
    double u = 0;
    for (int j=m.row[i]; j<m.row[i+1]; ++j)
        u = product(m.weight[j], state[3*m.col[j]+d], u, fused);
    return u;
}

__global__ void sample_points(int n, Matrix m, const double* state, bool fused,
                              double* result) {
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k < n) result[k] = interpolate(m, k/3, k%3, state, fused);
}

// WV2 uses a separate time history for each (corner, spectrum) pair.
// Three components share the same profile and interpolation weights.
__global__ void filter_corners(int n, Matrix m, const int* profile, const double* coeff,
                               int count, bool fused, const double* state,
                               double* previous, double* memory, double* filtered) {
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= n) return;
    double u = interpolate(m, k/3, k%3, state, false);
    const double* p = coeff + size_t(profile[k/3])*(1+4*count);
    double old = previous[k], sum = 0;
    for (int l=0; l<count; ++l) {
        const double* v = p + 1 + 4*l;
        double& h = memory[size_t(l)*n+k];
        h = (v[0]*u + v[1]*old) + v[2]*h;
        sum = product(v[3], h, sum, fused);
    }
    previous[k] = u;
    filtered[k] = u + p[0]*(u-old) - sum;
}

__global__ void advance(int n, const int* row, const uint32_t* entry, const double* value,
                        int bits, const int* offsets, bool fused, const double* x,
                        const double* mass, const double* current, double* previous,
                        int* invalid) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    double sum = 0;
    if (bits) {
        uint32_t mask = (1u << bits) - 1;
        size_t pos = offsets ? offsets[i/32] + (i & 31) : row[i];
        int stride = offsets ? 32 : 1;
        // Issue independent entry and coefficient loads ahead of the
        // serial dot product. Preserve its original accumulation order.
        #pragma unroll 4
        for (int j=row[i]; j<row[i+1]; ++j, pos+=stride) {
            uint32_t word = entry[pos];
            sum = product(value[word & mask], x[word >> bits], sum, fused);
        }
    } else {
        for (int j=row[i]; j<row[i+1]; ++j)
            sum = product(value[j], x[entry[j]], sum, fused);
    }
    double next = (2*current[i] - previous[i]) - sum/mass[i/3];
    if (!isfinite(next)) atomicExch(invalid, 1);
    previous[i] = next;
}

struct Query {
    cudaStream_t stream = nullptr;
    DeviceMatrix sample, constraint;
    Buffer<int> row, offsets, profile, invalid;
    Buffer<uint32_t> entry;
    Buffer<double> value, coeff, previous, memory, filtered, mass;
    Buffer<double> state[2], output;
    int nw, rows, points, corners, count, bits, capacity, steps, remaining;
    bool dot_fma, memory_fma, sample_fma;
    int active = 0;

    ~Query() { if (stream) cudaStreamDestroy(stream); }

    void step(const double* wall, double* result) {
        double* u = state[active].ptr;
        double* old = state[1-active].ptr;
        check(cudaMemcpyAsync(u, wall, size_t(nw)*sizeof(double), cudaMemcpyDeviceToDevice, stream));
        sample_points<<<blocks(points),threads,0,stream>>>(points, sample.view(), u, sample_fma, result);
        if (--remaining == 0) return;
        if (corners)
            filter_corners<<<blocks(corners),threads,0,stream>>>(
                corners, constraint.view(), profile.ptr, coeff.ptr, count, memory_fma,
                u, previous.ptr, memory.ptr, filtered.ptr);
        advance<<<blocks(rows),threads,0,stream>>>(
            rows, row.ptr, entry.ptr, value.ptr, bits, offsets.ptr, dot_fma,
            corners ? filtered.ptr : u, mass.ptr, u+nw, old+nw, invalid.ptr);
        active = 1-active;
    }
};
} // namespace

// C ABI for MP2. Only the opaque handle survives setup.
// All CSR dimensions and indices are checked by the reader before transfer.
extern "C" const char* wavevault_cuda_open_v1(
        void** handle, int nw, int rows, int points, int steps, int capacity,
        int corners, int count, int bits, int values, int profiles,
        int dot_fma, int memory_fma, int sample_fma,
        const int* row, const uint32_t* entry, const double* value,
        const int* profile, const double* coeff, const int* offset,
        const int* anchor, const double* weight, const double* mass,
        const int* sample_row, const int* sample_col, const double* sample_weight,
        const int* slices) {
    try {
        std::unique_ptr<Query> q(new Query);
        q->nw = nw;
        q->rows = rows;
        q->points = points;
        q->steps = q->remaining = steps;
        q->capacity = capacity;
        q->corners = corners;
        q->count = count;
        q->bits = bits;
        q->dot_fma = dot_fma;
        q->memory_fma = memory_fma;
        q->sample_fma = sample_fma;
        q->row.allocate(size_t(rows)+1, row);
        q->value.allocate(values, value);
        if (slices) {
            int groups = 1+(rows-1)/32;
            q->offsets.allocate(groups+1, slices);
            q->entry.allocate(slices[groups]);
            Buffer<uint32_t> source;
            source.allocate(row[rows], entry);
            transpose_rows<<<blocks(rows),threads>>>(rows, q->row.ptr, q->offsets.ptr,
                                                    source.ptr, q->entry.ptr);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(nullptr));
        } else {
            q->entry.allocate(row[rows], entry);
        }
        if (corners) {
            q->constraint.upload(corners/3, {offset, anchor, weight});
            q->profile.allocate(corners/3, profile);
            q->coeff.allocate(size_t(profiles)*(1+4*count), coeff);
            q->previous.clear(corners);
            q->memory.clear(size_t(corners)*count);
            q->filtered.allocate(corners);
        }
        q->sample.upload(points/3, {sample_row, sample_col, sample_weight});
        q->mass.allocate(rows/3, mass);
        q->invalid.clear(1);
        for (auto& state : q->state) state.clear(size_t(nw)+rows);
        q->output.allocate(size_t(capacity)*points);
        check(cudaStreamSynchronize(nullptr));
        check(cudaStreamCreateWithFlags(&q->stream, cudaStreamNonBlocking));
        *handle = q.release();
        return nullptr;
    } catch (cudaError_t e) { return cudaGetErrorString(e); }
      catch (const std::bad_alloc&) { return "WaveVault CUDA setup allocation failed"; }
}

extern "C" void wavevault_cuda_close_v1(void* handle) {
    delete static_cast<Query*>(handle);
}
