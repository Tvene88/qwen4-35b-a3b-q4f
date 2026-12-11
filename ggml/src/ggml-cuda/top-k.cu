#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
// It also runs with determinism::not_guaranteed: which of several equal keys at the cut it keeps can change from run
// to run. The radix path below is deterministic, so DeviceTopK is used only when GGML_CUDA_TOP_K_NONDETERMINISTIC is
// defined at build time.
#    if defined(GGML_CUDA_TOP_K_NONDETERMINISTIC) && \
        (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

struct top_k_radix_state {
    uint32_t prefix;      // the ordered key of the k-th largest value once every digit is selected
    uint32_t prefix_mask;
    int rank;             // how many keys equal to prefix are kept
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = row_block * BLOCK_SIZE + tid;
         col < ncols;
         col += blocks_per_row * BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

// The gather is deterministic: block b of a row owns the contiguous columns [b*per, (b+1)*per), and every pick goes to
// the slot its column order gives, never to the slot an atomic hands out. The keys above the threshold come first, in
// column order. Of the keys equal to it, the lowest columns fill the remaining `rank` slots. So the output depends on
// the input alone: which of several exactly equal keys at the cut is kept used to depend on the warp schedule.
static __device__ __forceinline__ void top_k_radix_block_cols(int ncols, int blocks_per_row, int row_block, int & c0, int & c1) {
    const int per = (ncols + blocks_per_row - 1) / blocks_per_row;
    c0 = min(row_block * per, ncols);
    c1 = min(c0 + per, ncols);
}

// count, per block of a row, the keys above and equal to the threshold
template<int BLOCK_SIZE>
static __global__ void top_k_radix_count(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int2 * __restrict__ block_counts,
        int ncols,
        int blocks_per_row) {
    static_assert(BLOCK_SIZE % WARP_SIZE == 0, "BLOCK_SIZE must be a multiple of WARP_SIZE");
    constexpr int NWARPS = BLOCK_SIZE / WARP_SIZE;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const uint32_t prefix = states[row].prefix;
    __shared__ int s_gt[NWARPS];
    __shared__ int s_eq[NWARPS];

    int c0, c1;
    top_k_radix_block_cols(ncols, blocks_per_row, row_block, c0, c1);

    int n_gt = 0;
    int n_eq = 0;
    for (int col = c0 + tid; col < c1; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        n_gt += key > prefix;
        n_eq += key == prefix;
    }
    n_gt = warp_reduce_sum(n_gt);
    n_eq = warp_reduce_sum(n_eq);
    if (tid % WARP_SIZE == 0) {
        s_gt[tid / WARP_SIZE] = n_gt;
        s_eq[tid / WARP_SIZE] = n_eq;
    }
    __syncthreads();

    if (tid == 0) {
        int2 total = make_int2(0, 0);
        for (int w = 0; w < NWARPS; ++w) {
            total.x += s_gt[w];
            total.y += s_eq[w];
        }
        block_counts[(size_t) row * blocks_per_row + row_block] = total;
    }
}

template<int BLOCK_SIZE>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const top_k_radix_state * __restrict__ states,
        const int2 * __restrict__ block_counts,
        int ncols,
        int k,
        int blocks_per_row) {
    static_assert(BLOCK_SIZE % WARP_SIZE == 0, "BLOCK_SIZE must be a multiple of WARP_SIZE");
    static_assert(BLOCK_SIZE < (1 << 16), "the two counts of a tile are packed into 16 bits each");
    constexpr int NWARPS = BLOCK_SIZE / WARP_SIZE;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    const top_k_radix_state state = states[row];
    __shared__ int s_warp[NWARPS];

    // the picks of the blocks before this one in the row (at most 64 blocks)
    int base_gt = 0;
    int base_eq = 0;
    for (int b = 0; b < row_block; ++b) {
        const int2 c = block_counts[(size_t) row * blocks_per_row + b];
        base_gt += c.x;
        base_eq += c.y;
    }
    if (base_eq >= state.rank && base_gt >= k - state.rank) {
        return; // the earlier blocks fill every slot: this block has no key above the threshold and no tie that fits
    }

    int c0, c1;
    top_k_radix_block_cols(ncols, blocks_per_row, row_block, c0, c1);

    // walk the columns in tiles of BLOCK_SIZE, an exclusive scan over the tile gives each pick its slot
    for (int tile = c0; tile < c1; tile += BLOCK_SIZE) {
        const int col = tile + tid;
        uint32_t key = 0;
        if (col < c1) {
            key = top_k_float_to_ordered(row_src[col]);
        }
        const bool gt = col < c1 && key > state.prefix;
        const bool eq = col < c1 && key == state.prefix;

        // gt in the low 16 bits, eq in the high 16 bits
        const int flags = (int) gt | ((int) eq << 16);
        const int incl = warp_prefix_inclusive_sum<int>(flags);
        if (lane == WARP_SIZE - 1) {
            s_warp[warp] = incl;
        }
        __syncthreads();

        int before = 0;
        int total = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            const int v = s_warp[w];
            before += w < warp ? v : 0;
            total  += v;
        }
        const int excl = before + incl - flags;

        if (gt) {
            row_dst[base_gt + (excl & 0xFFFF)] = col;
        } else if (eq) {
            const int pos = base_eq + (excl >> 16);
            if (pos < state.rank) {
                row_dst[k - state.rank + pos] = col;
            }
        }
        base_gt += total & 0xFFFF;
        base_eq += total >> 16;
        __syncthreads(); // s_warp is written again by the next tile
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    ggml_cuda_pool_alloc<int2> counts_alloc(pool, (size_t) chunk_nrows * blocks_per_row);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();
    int2 * counts = counts_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_count<BLOCK_SIZE>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(src, states, counts, ncols, blocks_per_row);
        top_k_radix_gather<BLOCK_SIZE>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, states, counts, ncols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// which path top_k_dispatch() took
enum top_k_path {
    TOP_K_PATH_BITONIC,
    TOP_K_PATH_RADIX,
    TOP_K_PATH_OTHER,
};

static top_k_path top_k_dispatch(ggml_cuda_pool & pool, const float * src0_d, int * dst_d,
                                 const int64_t ncols, const int64_t nrows, const int64_t k, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return TOP_K_PATH_BITONIC;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return TOP_K_PATH_RADIX;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
    return TOP_K_PATH_OTHER;
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
        return TOP_K_PATH_OTHER;
    }
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    return TOP_K_PATH_RADIX;
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    return TOP_K_PATH_RADIX;
#endif                            // CUB_TOP_K_AVAILABLE
}

// env: LLAMA_KPOOL_VERIFY (the self-check switch of the llama side), check every top_k:
//  - a second run of the same path must give the same indices in the same order (run-to-run determinism),
//  - the radix path must keep every key above the k-th largest and, of the keys equal to it, the lowest columns.
// The second rule fails whenever exactly equal keys straddle the cut and the gather picks them in any other order,
// which is how the atomic placement of the old gather made the indexer selection vary between runs.
static bool top_k_verify_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_KPOOL_VERIFY");
        const bool on = env != nullptr && atoi(env) != 0;
        if (on) {
            GGML_LOG_INFO("%s: LLAMA_KPOOL_VERIFY: every top_k is run twice and checked for its tie rule\n", __func__);
        }
        return on;
    }();
    return enabled;
}

struct top_k_verify_result {
    int bad;   // 0: passed, 1: the runs differ, 2: an index out of range, 3: the selection breaks the tie rule
    int row;
    int i;
    int a;
    int b;
};

template<int BLOCK_SIZE>
static __global__ void top_k_verify_kernel(
        const float * __restrict__ src,
        const int * __restrict__ dst,
        const int * __restrict__ dst2,
        int ncols,
        int k,
        int check_ties,
        int trap,
        top_k_verify_result * __restrict__ res) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int * row_dst  = dst  + (size_t) row * k;
    const int * row_dst2 = dst2 + (size_t) row * k;

    __shared__ unsigned int s_min_key;
    __shared__ int s_sel_gt;
    __shared__ int s_sel_eq;
    __shared__ int s_max_eq_col;
    __shared__ int s_row_gt;
    __shared__ int s_row_eq;
    __shared__ int s_fail;
    if (tid == 0) {
        s_min_key = 0xFFFFFFFFu;
        s_sel_gt = s_sel_eq = s_row_gt = s_row_eq = 0;
        s_max_eq_col = -1;
        s_fail = 0;
    }
    __syncthreads();

    auto fail = [&](int kind, int i, int a, int b) {
        if (atomicCAS(&res->bad, 0, kind) == 0) {
            res->row = row;
            res->i = i;
            res->a = a;
            res->b = b;
        }
        if (trap) {
            printf("LLAMA_KPOOL_VERIFY: top_k check %d failed at row %d, element %d: %d vs %d\n", kind, row, i, a, b);
            __trap();
        }
        s_fail = 1;
    };

    for (int i = tid; i < k; i += BLOCK_SIZE) {
        if (row_dst[i] != row_dst2[i]) {
            fail(1, i, row_dst[i], row_dst2[i]);
        } else if (row_dst[i] < 0 || row_dst[i] >= ncols) {
            fail(2, i, row_dst[i], ncols);
        }
    }
    __syncthreads();
    if (s_fail || !check_ties) {
        return;
    }

    // the k-th largest key is the smallest selected one
    {
        uint32_t min_key = 0xFFFFFFFFu;
        for (int i = tid; i < k; i += BLOCK_SIZE) {
            min_key = min(min_key, top_k_float_to_ordered(row_src[row_dst[i]]));
        }
        atomicMin(&s_min_key, min_key);
    }
    __syncthreads();
    const uint32_t kth = s_min_key;

    {
        int n_gt = 0;
        int n_eq = 0;
        int max_col = -1;
        for (int i = tid; i < k; i += BLOCK_SIZE) {
            const int col = row_dst[i];
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if (key > kth) {
                n_gt++;
            } else {
                n_eq++;
                max_col = max(max_col, col);
            }
        }
        atomicAdd(&s_sel_gt, n_gt);
        atomicAdd(&s_sel_eq, n_eq);
        atomicMax(&s_max_eq_col, max_col);
    }
    __syncthreads();
    const int max_eq_col = s_max_eq_col;

    {
        int n_gt = 0;
        int n_eq = 0;
        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            n_gt += key > kth;
            n_eq += key == kth && col <= max_eq_col;
        }
        atomicAdd(&s_row_gt, n_gt);
        atomicAdd(&s_row_eq, n_eq);
    }
    __syncthreads();

    // with no index twice (the counts below would then disagree too): every key above kth is selected, and the
    // selected ties are exactly the ties at or below the highest selected one, so the lowest columns
    if (tid == 0 && (s_row_gt != s_sel_gt || s_row_eq != s_sel_eq)) {
        fail(3, -1, s_row_gt != s_sel_gt ? s_sel_gt : s_sel_eq, s_row_gt != s_sel_gt ? s_row_gt : s_row_eq);
    }
}

static void top_k_verify(ggml_cuda_pool & pool, const float * src0_d, const int * dst_d, top_k_path path,
                         const int64_t ncols, const int64_t nrows, const int64_t k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;

    if (nrows == 0 || k == 0) {
        return;
    }

    ggml_cuda_pool_alloc<int> dst2_alloc(pool, (size_t) nrows * k);
    const top_k_path path2 = top_k_dispatch(pool, src0_d, dst2_alloc.get(), ncols, nrows, k, stream);
    GGML_ASSERT(path2 == path);

    // inside a CUDA graph capture the result cannot be read back: the kernel traps instead
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    const bool trap = capture != cudaStreamCaptureStatusNone;

    ggml_cuda_pool_alloc<top_k_verify_result> res_alloc(pool, 1);
    CUDA_CHECK(cudaMemsetAsync(res_alloc.get(), 0, sizeof(top_k_verify_result), stream));

    // grid.x is limited to 2^31 - 1 rows, far above any top_k here
    top_k_verify_kernel<BLOCK_SIZE><<<(unsigned int) nrows, BLOCK_SIZE, 0, stream>>>(
        src0_d, dst_d, dst2_alloc.get(), (int) ncols, (int) k, path == TOP_K_PATH_RADIX, trap, res_alloc.get());
    CUDA_CHECK(cudaGetLastError());

    if (!trap) {
        top_k_verify_result res;
        CUDA_CHECK(cudaMemcpyAsync(&res, res_alloc.get(), sizeof(res), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (res.bad != 0) {
            static const char * what[] = { "", "a second run gave other indices", "an index is out of range",
                                           "the selection breaks the tie rule (keys above the k-th, then the lowest tied columns)" };
            GGML_ABORT("LLAMA_KPOOL_VERIFY: top_k (ncols = %lld, nrows = %lld, k = %lld, path %d): %s: "
                       "row %d, element %d, %d vs %d\n",
                       (long long) ncols, (long long) nrows, (long long) k, (int) path, what[res.bad], res.row, res.i, res.a, res.b);
        }
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const top_k_path path = top_k_dispatch(pool, src0_d, dst_d, ncols, nrows, k, stream);

    if (top_k_verify_enabled()) {
        top_k_verify(pool, src0_d, dst_d, path, ncols, nrows, k, stream);
    }
}
